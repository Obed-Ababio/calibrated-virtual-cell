"""Exact CellGemma-E4B Continuous Gene-Prior Extractor & Official Rollout Baseline.

Built directly against the verified `google/cellgemma-e4b` specification and tokenizer:
  - Prompt contract: exact DeepMind PREAMBLE + `Drug name:` / `Drug SMILES:` / `Concentration:`
    + `Source:` (top-1000 control genes) + `Mean Global prediction:` + `Target: `
  - Turn wrapper: `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` (`add_special_tokens=False`)
  - Exact two-step token structure verified from `tokenizer.json`:
      Position 0 after `<|turn>model\n`: `'+'` (id=236862) vs `'-'` (id=236772)
      Position 1 after sign token: dedicated single-token HGNC gene ID (e.g. `'GPNMB'` -> 279833)
  - Supports RTX 3080 Ti (12 GB VRAM) via 4-bit NF4 quantization (`--load_mode 4bit`, ~6 GB VRAM)
    or exact bfloat16 CPU/GPU layer offloading (`--load_mode bf16_offload`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


@dataclass
class CellGemmaConfig:
    model_id: str = "google/cellgemma-e4b"
    load_mode: str = "4bit"  # "4bit" (best for 12GB 3080 Ti), "bf16_offload", or "bf16"
    max_gpu_mem_gib: str = "10.2GiB"
    top_k_genes: int = 1000


def top_genes_sentence(expr_vec: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format top-k expressed genes (> 0), highest first, matching CellGemma training."""
    order = np.argsort(expr_vec)[::-1]
    ranked = [genes[i].upper() for i in order if expr_vec[i] > 0]
    return " ".join(ranked[:k])


def build_drug_perturbation_text(drug_name: str, smiles: str, concentration_um: float) -> str:
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration_um:g} uM"
    )


def build_cellgemma_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    mean_global_baseline_expr: np.ndarray,
    top_k: int = 1000,
) -> str:
    body = (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes_sentence(ctrl_expr, genes, k=top_k)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(mean_global_baseline_expr, genes, k=top_k)}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"


class OfficialExpressionDecoder:
    """NumPy/PyTorch port of DeepMind's official 12-feature rank MLP ExpressionDecoder."""

    def __init__(self, input_dim: int = 12, hidden_dims: Sequence[int] = (32, 32, 32)):
        import torch
        from torch import nn

        self.max_exp_arg = 88.0

        class _DecoderModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bn0 = nn.BatchNorm1d(input_dim + 1)
                layers: List[nn.Module] = [self.bn0]
                d = input_dim + 1
                for h in hidden_dims:
                    layers += [nn.Linear(d, h), nn.ReLU()]
                    d = h
                self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

            def forward(self, features: "torch.Tensor", ctrl_expr: "torch.Tensor") -> "torch.Tensor":
                eps = 1e-6
                ctrl = ctrl_expr.view(-1, 1)
                x = self.mlp(torch.cat([features, ctrl], dim=1))
                ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
                exp_term = (x / ctrl_safe).clamp(max=88.0)
                neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
                return torch.where(x > 0, x, neg_delta) + eps

        self.module = _DecoderModule()

    def load_pretrained(self, safetensors_path: str | Path) -> "OfficialExpressionDecoder":
        import safetensors.torch

        state = safetensors.torch.load_file(str(safetensors_path))
        self.module.load_state_dict(state)
        self.module.eval()
        return self

    def reconstruct_from_text(
        self,
        generated_text: str,
        genes: Sequence[str],
        ctrl_expr: np.ndarray,
        baseline_expr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert `+GENE -GENE ...` text output into (predicted_expr, predicted_lfc)."""
        import torch

        gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
        tokens = generated_text.split()
        up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
        down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]

        residual_vec = np.zeros_like(baseline_expr, dtype=np.float32)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline_expr[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = self.module(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()

        pred_expr = baseline_expr + residual_vec
        return pred_expr, pred_expr - ctrl_expr


class CellGemmaPriorExtractor:
    """Extracts deterministic continuous 20k-gene priors and optional rollouts on 12GB+ GPUs."""

    def __init__(self, config: Optional[CellGemmaConfig] = None):
        self.cfg = config or CellGemmaConfig()
        self.model = None
        self.tokenizer = None
        self.plus_id: int = 236862
        self.minus_id: int = 236772
        self.eot_id: int = 106

    def load(self) -> "CellGemmaPriorExtractor":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id)
        # Left-padding is required for accurate batched causal LM generation
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0
        vocab = self.tokenizer.get_vocab()
        self.plus_id = vocab["+"]
        self.minus_id = vocab["-"]
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")

        if self.cfg.load_mode == "4bit":
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                max_memory={0: self.cfg.max_gpu_mem_gib, "cpu": "28GiB"},
            ).eval()
        elif self.cfg.load_mode == "bf16_offload":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_memory={0: self.cfg.max_gpu_mem_gib, "cpu": "28GiB"},
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                use_kernels=False,
            ).eval()

        return self

    def map_gene_token_ids(self, genes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (gene_token_ids, valid_mask) for uppercase HGNC symbols in CellGemma's vocab."""
        assert self.tokenizer is not None
        vocab = self.tokenizer.get_vocab()
        ids = np.full(len(genes), 0, dtype=np.int64)
        valid = np.zeros(len(genes), dtype=bool)
        for i, g in enumerate(genes):
            gu = g.upper()
            if gu in vocab:
                ids[i] = vocab[gu]
                valid[i] = True
        return ids, valid

    def extract_single_prompt_prior(
        self,
        wrapped_prompt: str,
        gene_token_ids: np.ndarray,
        valid_gene_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic 2-step KV-cached directional gene score across all genes.

        Computes:
          1. P('+' | prompt) and P('-' | prompt) at the turn start
          2. log P(GENE | prompt, '+') and log P(GENE | prompt, '-') via 1 cached token step
        Returns:
          signed_log_prob_diff: (G,) continuous directional residual score
          signed_prob_diff    : (G,) expected first-rank probability difference P(+g) - P(-g)
        """
        import torch

        assert self.model is not None and self.tokenizer is not None
        input_device = self.model.get_input_embeddings().weight.device
        enc = self.tokenizer(
            wrapped_prompt, return_tensors="pt", add_special_tokens=False
        ).to(input_device)

        with torch.no_grad():
            prefill = self.model(**enc, use_cache=True)
            sign_logits = prefill.logits[0, -1].float()
            sign_pair = torch.softmax(
                torch.stack([sign_logits[self.plus_id], sign_logits[self.minus_id]]), dim=0
            )
            p_plus = float(sign_pair[0].item())
            p_minus = float(sign_pair[1].item())

            # Evaluate '+' and '-' continuations using cached prompt KV states
            past_kv = prefill.past_key_values
            plus_tok = torch.tensor([[self.plus_id]], device=input_device)
            minus_tok = torch.tensor([[self.minus_id]], device=input_device)

            out_plus = self.model(input_ids=plus_tok, past_key_values=past_kv, use_cache=False)
            # Re-run prefill only if past_kv mutated in-place by DynamicCache
            if hasattr(past_kv, "get_seq_length") and past_kv.get_seq_length() > enc["input_ids"].shape[1]:
                prefill2 = self.model(**enc, use_cache=True)
                out_minus = self.model(
                    input_ids=minus_tok, past_key_values=prefill2.past_key_values, use_cache=False
                )
            else:
                out_minus = self.model(input_ids=minus_tok, past_key_values=past_kv, use_cache=False)

            lp_plus = torch.log_softmax(out_plus.logits[0, -1].float(), dim=-1).cpu().numpy()
            lp_minus = torch.log_softmax(out_minus.logits[0, -1].float(), dim=-1).cpu().numpy()
            prob_plus = np.exp(lp_plus)
            prob_minus = np.exp(lp_minus)

        g_lp_up = lp_plus[gene_token_ids]
        g_lp_dn = lp_minus[gene_token_ids]
        # True Bayes log-odds ratio: log(p_+/p_-) + (log P(g|+) - log P(g|-))
        # Avoids weighting negative log-probs asymmetrically by p_+ vs p_-, which leaks unigram freq!
        log_sign_odds = float(np.log(max(p_plus, 1e-8) / max(p_minus, 1e-8)))
        signed_log_diff = (log_sign_odds + (g_lp_up - g_lp_dn)) * valid_gene_mask
        signed_prob_diff = (p_plus * prob_plus[gene_token_ids] - p_minus * prob_minus[gene_token_ids]) * valid_gene_mask
        return signed_log_diff.astype(np.float32), signed_prob_diff.astype(np.float32)

    def generate_official_rollouts_batched(
        self,
        wrapped_prompts: Sequence[str],
        num_rollouts: int = 3,
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
    ) -> List[List[str]]:
        """Batched left-padded autoregressive generation matching CellGemma's T=0.7 eval setup.

        Returns a list of length `len(wrapped_prompts)`, where each element is a list of
        `num_rollouts` generated `+GENE -GENE ...` strings.
        """
        import torch

        assert self.model is not None and self.tokenizer is not None
        input_device = self.model.get_input_embeddings().weight.device
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(
            list(wrapped_prompts),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(input_device)

        prompt_padded_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=num_rollouts,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=[self.tokenizer.eos_token_id, self.eot_id],
            )

        grouped: List[List[str]] = []
        for i in range(len(wrapped_prompts)):
            rollouts_i: List[str] = []
            for r in range(num_rollouts):
                row_idx = i * num_rollouts + r
                gen_tokens = outputs[row_idx, prompt_padded_len:]
                txt = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                rollouts_i.append(txt)
            grouped.append(rollouts_i)
        return grouped

    def generate_official_rollout(
        self,
        wrapped_prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
    ) -> str:
        return self.generate_official_rollouts_batched(
            [wrapped_prompt],
            num_rollouts=1,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )[0][0]
