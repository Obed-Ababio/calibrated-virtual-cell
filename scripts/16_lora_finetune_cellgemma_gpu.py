"""LoRA Fine-Tuning of google/cellgemma-e4b on OP3 Anchor Prompts (RTX A6000 48 GB).

Addresses PUBLICATION_PLAN.md section 2.1 ("you only tested frozen models"): updates CellGemma's
core attention + MLP projections with LoRA on the k anchor prompts of each OP3 compound CV fold,
then re-generates official T=0.7 rollouts for the fold's held-out test prompts across all 6 PBMC
lineages, decodes them with the SAME `OfficialExpressionDecoder` path as
`scripts/03_extract_cellgemma_priors_gpu.py` (tahoe + parse decoders) and writes `.npz` files that
`scripts/04_evaluate_calm_cell.py --priors results/op3_cellgemma_lora_priors_k{k}.npz` can score
as a zero-shot-style prior per k (methods `CellGemma_ZeroShot_TahoeDecoder`,
`CellGemma_ZeroShot_ParseDecoder`, `CellGemma_Retrained_RankDecoder`, `CellGemma_ZeroShot_Logit`).

Anchor draws are IDENTICAL to `04_evaluate_calm_cell.py` (design "random"):
    per cell type: cal_pool = [d for d in fold["calibration_pool"] if d in that lineage]
                   fold_seed = int(fold_name.split("_")[-1]) + 100 * k
                   anchors   = select_anchors_random(len(cal_pool), k=k, seed=fold_seed)
so the LoRA model sees exactly the k drugs (per lineage) that the k-anchor chemical baselines see.

Training target per anchor prompt: the TRUE OP3 residual ranked gene list in CellGemma's own
output format. CellGemma predicts the residual from the `Mean Global prediction:` baseline, so
    residual_g = (ctrl_expr_g + lfc_g) - mean_baseline_expr_g      (3,000 OP3 eval genes)
and the target text is `+GENE ... -GENE ...` restricted to single-token HGNC symbols, with
`--target_format up_then_down` (default; up genes by descending residual, then down genes by
ascending residual) or `--target_format interleaved` (what the pretrained model natively emits:
+rank1 -rank1 +rank2 -rank2 ...). Loss is applied ONLY to the model turn (prompt tokens = -100).

Outputs (per fold / k / seed):
    results/op3_cellgemma_lora_k{k}_fold{f}[_seed{s}].npz
        sample_keys, cell_types, compounds, rollout_lfc (tahoe), parse_rollout_lfc,
        signed_log_diff, signed_prob_diff (2-step KV-cached logit prior of the LoRA model),
        done_mask, has_rollouts, genes, valid_gene_mask, train_loss_curve, config_json
    results/op3_cellgemma_lora_k{k}_fold{f}[_seed{s}].rollouts.jsonl.gz
    results/lora_adapters/k{k}_fold{f}_seed{s}/            (PEFT adapter + train_state.json)
Merged across folds (what 04 consumes):
    results/op3_cellgemma_lora_priors_k{k}[_seed{s}].npz  (+ .rollouts.jsonl.gz)
    results/summary_op3_cellgemma_lora_k{k}[_seed{s}].json

Version assumptions (documented, verify on the GPU box):
    torch        >= 2.4   (bf16 autocast, SDPA)          tested locally with 2.15.0 (CPU dry run)
    transformers >= 4.57  (Gemma4ForCausalLM support)     tested locally with 5.26.0 (CPU dry run)
    peft         >= 0.13  (LoraConfig/get_peft_model)     tested locally with 0.22.0 (CPU dry run)
    accelerate   >= 1.0
  The real model is loaded through `CellGemmaPriorExtractor(load_mode="bf16")`, i.e. full bf16
  weights with `device_map="auto"` (~16 GB). LoRA r=16/alpha=32/dropout=0.05 on
  q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj (names verified from
  model.safetensors.index.json; k_proj/v_proj exist only on the 24 non-KV-shared layers).
  Gradient checkpointing + micro_batch=1 + grad_accum=8 keep a ~2.3k-token prompt well inside 48 GB.

Usage (GPU box):
    python scripts/16_lora_finetune_cellgemma_gpu.py --seed 0            # all folds, k in {8,16,32,64}
    python scripts/16_lora_finetune_cellgemma_gpu.py --seed 1 --k_values 64 --folds fold_0,fold_1
    python scripts/16_lora_finetune_cellgemma_gpu.py --merge_only --seed 0
    for s in 0 1 2; do python scripts/04_evaluate_calm_cell.py \
        --priors results/op3_cellgemma_lora_priors_k64$([ $s = 0 ] || echo _seed$s).npz \
        --output_prefix results/summary_op3_lora_k64_seed$s; done
Local smoke test (CPU, no weights, < 2 min):
    python scripts/16_lora_finetune_cellgemma_gpu.py --dry_run
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.active_selection.anchor_selector import select_anchors_random
from src.models.cellgemma_extractor import (
    CellGemmaConfig,
    CellGemmaPriorExtractor,
    OfficialExpressionDecoder,
)

LOG = logging.getLogger("lora16")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EOT_TOKEN = "<turn|>"


# ----------------------------------------------------------------------------------------------
# Benchmark loading & anchor replication
# ----------------------------------------------------------------------------------------------
class OP3Bench:
    def __init__(self, bench_dir: Path):
        self.bench_dir = bench_dir
        npz = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
        self.genes: List[str] = json.loads((bench_dir / "genes.json").read_text())
        self.splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())
        self.sample_keys = [str(s) for s in npz["sample_keys"]]
        self.cell_types = [str(s) for s in npz["sample_cell_types"]]
        self.compounds = [str(s) for s in npz["sample_compounds"]]
        self.lfc = npz["lfc_matrix"].astype(np.float32)
        cts = [str(c) for c in npz["cell_types"]]
        self.ct_to_ctrl = {c: npz["ctrl_expr"][i].astype(np.float32) for i, c in enumerate(cts)}
        self.ct_to_base = {c: npz["mean_baseline_expr"][i].astype(np.float32) for i, c in enumerate(cts)}
        self.key_to_idx = {k: i for i, k in enumerate(self.sample_keys)}
        self.prompts: Dict[str, Dict] = {}
        with gzip.open(bench_dir / "prompts_op3.jsonl.gz", "rt", encoding="utf-8") as gz:
            for line in gz:
                if line.strip():
                    rec = json.loads(line)
                    self.prompts[rec["sample_key"]] = rec
        missing = [k for k in self.sample_keys if k not in self.prompts]
        if missing:
            raise RuntimeError(f"{len(missing)} benchmark samples have no prompt in prompts_op3.jsonl.gz, e.g. {missing[:3]}")

    def residual_target(self, idx: int) -> np.ndarray:
        """True residual from the Mean-Global baseline (what CellGemma is trained to emit)."""
        ct = self.cell_types[idx]
        return (self.ct_to_ctrl[ct] + self.lfc[idx]) - self.ct_to_base[ct]

    def fold_anchor_and_test_indices(self, fold_name: str, k: int) -> Tuple[List[int], List[int], Dict[str, Dict]]:
        """Replicates the per-cell-type anchor draw of scripts/04_evaluate_calm_cell.py exactly."""
        fold_spec = self.splits["cv_folds"][fold_name]
        anchors: List[int] = []
        tests: List[int] = []
        per_ct: Dict[str, Dict] = {}
        for ct in sorted(set(self.cell_types)):
            ct_indices = [i for i, c in enumerate(self.cell_types) if c == ct]
            if len(ct_indices) < 20:
                continue
            ct_drug_to_sample = {self.compounds[i]: i for i in ct_indices}
            cal_pool = [d for d in fold_spec["calibration_pool"] if d in ct_drug_to_sample]
            test_drugs = [d for d in fold_spec["test_compounds"] if d in ct_drug_to_sample]
            if len(test_drugs) < 5 or len(cal_pool) < 8 or k > len(cal_pool):
                continue
            fold_seed = int(fold_name.split("_")[-1]) + 100 * k
            loc = select_anchors_random(len(cal_pool), k=k, seed=fold_seed)
            anc_drugs = [cal_pool[i] for i in loc]
            anchors.extend(ct_drug_to_sample[d] for d in anc_drugs)
            tests.extend(ct_drug_to_sample[d] for d in test_drugs)
            per_ct[ct] = {"n_cal_pool": len(cal_pool), "anchor_drugs": anc_drugs, "test_drugs": test_drugs}
        return anchors, tests, per_ct


# ----------------------------------------------------------------------------------------------
# Target text construction (CellGemma native output grammar)
# ----------------------------------------------------------------------------------------------
def build_target_text(
    residual: np.ndarray,
    genes: Sequence[str],
    valid_token_mask: np.ndarray,
    n_target_genes: int,
    target_format: str,
) -> str:
    res = np.where(valid_token_mask, residual, 0.0).astype(np.float64)
    half = max(1, n_target_genes // 2)
    pos_idx = np.where(res > 0)[0]
    neg_idx = np.where(res < 0)[0]
    up = pos_idx[np.argsort(-res[pos_idx])][:half]
    down = neg_idx[np.argsort(res[neg_idx])][:half]
    up_toks = [f"+{genes[i].upper()}" for i in up]
    dn_toks = [f"-{genes[i].upper()}" for i in down]
    if target_format == "up_then_down":
        toks = up_toks + dn_toks
    elif target_format == "interleaved":
        toks = []
        for a, b in zip(up_toks, dn_toks):
            toks.extend([a, b])
        longer = up_toks if len(up_toks) > len(dn_toks) else dn_toks
        toks.extend(longer[min(len(up_toks), len(dn_toks)):])
    else:
        raise ValueError(f"Unknown target_format {target_format}")
    return " ".join(toks)


def tokenize_example(
    tokenizer,
    wrapped_prompt: str,
    target_text: str,
    max_seq_len: int,
    truncate_prompt_for_dry_run: bool = False,
) -> Optional[Dict[str, List[int]]]:
    """Prompt ids (loss-masked) + target ids + <turn|>; loss only on the model turn."""
    p_ids = tokenizer(wrapped_prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target_text + EOT_TOKEN, add_special_tokens=False)["input_ids"]
    if truncate_prompt_for_dry_run and len(p_ids) > max_seq_len // 2:
        p_ids = p_ids[-(max_seq_len // 2):]  # smoke-test only: keeps the `Target: ...model\n` tail
    if len(p_ids) >= max_seq_len - 2:
        LOG.warning("Prompt alone has %d tokens >= max_seq_len=%d; skipping example.", len(p_ids), max_seq_len)
        return None
    room = max_seq_len - len(p_ids)
    if len(t_ids) > room:
        t_ids = t_ids[: room - 1] + t_ids[-1:]  # keep the closing <turn|>
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return {"input_ids": ids, "labels": labels}


def collate(batch: List[Dict[str, List[int]]], pad_id: int):
    import torch

    max_len = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attn[i, :n] = 1
    return {"input_ids": ids, "attention_mask": attn, "labels": labels}


# ----------------------------------------------------------------------------------------------
# Model handling
# ----------------------------------------------------------------------------------------------
def load_tokenizer(tokenizer_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    return tok


def load_base_model(args, tokenizer):
    """Real bf16 CellGemma via the shared extractor, or a tiny random Llama for --dry_run."""
    import torch

    if args.dry_run:
        from transformers import LlamaConfig, LlamaForCausalLM

        vocab = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
        cfg = LlamaConfig(
            vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=8192,
            pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id, tie_word_embeddings=True,
        )
        torch.manual_seed(args.seed)
        model = LlamaForCausalLM(cfg).to(torch.float32)
        LOG.info("DRY RUN: built tiny random LlamaForCausalLM (%d params) with the CellGemma tokenizer.",
                 sum(p.numel() for p in model.parameters()))
        return model
    ext = CellGemmaPriorExtractor(CellGemmaConfig(model_id=args.model_id, load_mode=args.load_mode)).load()
    return ext.model


def make_extractor(model, tokenizer) -> CellGemmaPriorExtractor:
    """Wrap an (optionally PEFT-wrapped) model in the shared extractor so generation/decoding is
    byte-identical to scripts/03_extract_cellgemma_priors_gpu.py."""
    ext = CellGemmaPriorExtractor(CellGemmaConfig())
    ext.model = model
    ext.tokenizer = tokenizer
    vocab = tokenizer.get_vocab()
    ext.plus_id = vocab["+"]
    ext.minus_id = vocab["-"]
    ext.eot_id = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    tokenizer.padding_side = "left"
    return ext


def wrap_lora(model, args):
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lcfg)
    n_tr = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in peft_model.parameters())
    LOG.info("LoRA wrapped: %d trainable / %d total params (%.3f%%)", n_tr, n_all, 100.0 * n_tr / max(n_all, 1))
    return peft_model


def _target_only_loss(model, batch):
    """Cross-entropy over the model turn only, materializing logits for just the last T positions.

    Full-sequence logits (4.4k tokens x 262k vocab x fp32 = 4.7 GiB per copy) are what OOM'd on a 48 GB A40.
    `logits_to_keep=T` keeps the final T positions; position i predicts token i+1, so logits[:, :-1] align
    with labels[:, L-T+1:]. T covers every labelled token of every row (rows are right-padded with -100).
    Falls back to the full-sequence HF loss if the model does not accept `logits_to_keep`.
    """
    import torch
    import torch.nn.functional as F

    labels = batch["labels"]
    L = labels.shape[1]
    has_lbl = labels != -100
    first = torch.where(has_lbl.any(dim=1), has_lbl.float().argmax(dim=1), torch.full_like(labels[:, 0], L - 1))
    T = int(L - first.min().item()) + 1
    T = max(2, min(T, L))
    try:
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=T)
    except TypeError:
        out = model(**batch)
        return out.loss
    logits = out.logits[:, :-1, :].float()
    tgt = labels[:, L - T + 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def train_lora(peft_model, tokenizer, examples: List[Dict], args, adapter_dir: Path) -> List[float]:
    """Plain PyTorch loop: AdamW on LoRA params, cosine schedule w/ warmup, grad accumulation,
    loss on model turn only. Resumes from the last completed epoch adapter if present."""
    import torch

    device = next(peft_model.parameters()).device
    state_path = adapter_dir / "train_state.json"
    start_epoch = 0
    loss_curve: List[float] = []
    if state_path.exists():
        st = json.loads(state_path.read_text())
        if st.get("completed"):
            LOG.info("Adapter already fully trained at %s; loading it.", adapter_dir)
            from peft import set_peft_model_state_dict
            import safetensors.torch as st_torch

            set_peft_model_state_dict(peft_model, st_torch.load_file(adapter_dir / "adapter_model.safetensors"))
            return st["loss_curve"]
        start_epoch = int(st.get("epochs_done", 0))
        loss_curve = list(st.get("loss_curve", []))
        if start_epoch > 0:
            from peft import set_peft_model_state_dict
            import safetensors.torch as st_torch

            set_peft_model_state_dict(peft_model, st_torch.load_file(adapter_dir / "adapter_model.safetensors"))
            LOG.info("Resuming LoRA training from epoch %d (fresh optimizer state).", start_epoch)

    if hasattr(peft_model, "gradient_checkpointing_enable") and not args.dry_run:
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.enable_input_require_grads()
    peft_model.config.use_cache = False
    peft_model.train()

    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(examples) / (args.micro_batch * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    global_step = start_epoch * steps_per_epoch
    rng = random.Random(args.seed + 17)
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        micro_batches = [order[i : i + args.micro_batch] for i in range(0, len(order), args.micro_batch)]
        opt.zero_grad(set_to_none=True)
        accum = 0
        running = []
        for mb_i, mb in enumerate(micro_batches):
            batch = collate([examples[i] for i in mb], tokenizer.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            full_loss = _target_only_loss(peft_model, batch)
            loss = full_loss / args.grad_accum
            loss.backward()
            running.append(float(full_loss.detach().float().cpu()))
            accum += 1
            if accum == args.grad_accum or mb_i == len(micro_batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                for g in opt.param_groups:
                    g["lr"] = lr_at(global_step)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                accum = 0
                if global_step % args.log_every == 0 or args.dry_run:
                    LOG.info("  epoch %d step %d/%d loss=%.4f lr=%.2e elapsed=%.1fm",
                             epoch, global_step, total_steps, float(np.mean(running[-args.grad_accum:])),
                             lr_at(global_step - 1), (time.time() - t0) / 60)
                if args.dry_run and global_step >= args.dry_run_steps:
                    break
                if args.max_train_steps and global_step >= args.max_train_steps:
                    LOG.info("  --max_train_steps=%d reached; stopping training early (smoke mode)", args.max_train_steps)
                    break
        loss_curve.append(float(np.mean(running)) if running else float("nan"))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
        state_path.write_text(json.dumps({"epochs_done": epoch + 1, "loss_curve": loss_curve, "completed": False}))
        LOG.info("Epoch %d done: mean loss %.4f; adapter checkpoint saved to %s", epoch, loss_curve[-1], adapter_dir)
        if args.dry_run or (args.max_train_steps and global_step >= args.max_train_steps):
            break
    state_path.write_text(json.dumps({"epochs_done": args.epochs, "loss_curve": loss_curve, "completed": True}))
    peft_model.eval()
    peft_model.config.use_cache = True
    if hasattr(peft_model, "gradient_checkpointing_disable") and not args.dry_run:
        peft_model.gradient_checkpointing_disable()
    return loss_curve


# ----------------------------------------------------------------------------------------------
# Rollout generation + decoding (same code path as script 03)
# ----------------------------------------------------------------------------------------------
def load_decoders(args) -> Tuple[OfficialExpressionDecoder, OfficialExpressionDecoder]:
    local = Path(args.local_meta_dir) / "decoders"
    paths = {}
    for name in ("tahoe", "parse"):
        lp = local / name / "model.safetensors"
        if lp.exists():
            paths[name] = lp
        else:
            from huggingface_hub import hf_hub_download

            paths[name] = Path(hf_hub_download(args.model_id, f"decoders/{name}/model.safetensors"))
    tahoe = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(paths["tahoe"])
    parse = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(paths["parse"])
    LOG.info("Loaded decoders: tahoe=%s parse=%s", paths["tahoe"], paths["parse"])
    return tahoe, parse


def generate_fold_outputs(
    ext: CellGemmaPriorExtractor,
    bench: OP3Bench,
    test_idx: List[int],
    gene_token_ids: np.ndarray,
    valid_mask: np.ndarray,
    decoders: Tuple[OfficialExpressionDecoder, OfficialExpressionDecoder],
    out_npz: Path,
    args,
) -> Dict:
    """Checkpointed generation for one (fold, k): rollouts -> tahoe/parse LFC + logit prior."""
    import torch

    tahoe_dec, parse_dec = decoders
    n_items, n_genes = len(test_idx), len(bench.genes)
    ckpt_path = out_npz.with_suffix(".partial.npz")
    rollouts_path = out_npz.with_name(out_npz.name.replace(".npz", ".rollouts.jsonl.gz"))
    keys = np.array([bench.sample_keys[i] for i in test_idx], dtype=object)

    tahoe_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    parse_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    log_diff = np.zeros((n_items, n_genes), dtype=np.float16)
    prob_diff = np.zeros((n_items, n_genes), dtype=np.float16)
    done = np.zeros(n_items, dtype=bool)
    saved_rollouts: Dict[str, List[str]] = {}
    if ckpt_path.exists():
        ck = np.load(ckpt_path, allow_pickle=True)
        if list(ck["sample_keys"]) == list(keys):
            tahoe_mat[:] = ck["rollout_lfc"]
            parse_mat[:] = ck["parse_rollout_lfc"]
            log_diff[:] = ck["signed_log_diff"]
            prob_diff[:] = ck["signed_prob_diff"]
            done[:] = ck["done_mask"]
            LOG.info("Resuming generation: %d/%d prompts already done.", int(done.sum()), n_items)
    if rollouts_path.exists():
        with gzip.open(rollouts_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if line.strip():
                    o = json.loads(line)
                    saved_rollouts[o["sample_key"]] = o["rollouts"]

    pending = [j for j in range(n_items) if not done[j]]
    t0 = time.time()
    processed = 0
    for b in range(0, len(pending), args.gen_batch_size):
        js = pending[b : b + args.gen_batch_size]
        if not args.skip_logit_prior:
            for j in js:
                ld, pd_ = ext.extract_single_prompt_prior(
                    bench.prompts[bench.sample_keys[test_idx[j]]]["wrapped_prompt"], gene_token_ids, valid_mask
                )
                log_diff[j] = ld.astype(np.float16)
                prob_diff[j] = pd_.astype(np.float16)
        prompts = [bench.prompts[bench.sample_keys[test_idx[j]]]["wrapped_prompt"] for j in js]
        rollouts = ext.generate_official_rollouts_batched(
            prompts, num_rollouts=args.num_rollouts, temperature=args.temperature, max_new_tokens=args.max_new_tokens
        )
        for j, texts in zip(js, rollouts):
            ct = bench.cell_types[test_idx[j]]
            ctrl, base = bench.ct_to_ctrl[ct], bench.ct_to_base[ct]
            saved_rollouts[str(keys[j])] = texts
            tahoe_mat[j] = np.mean([tahoe_dec.reconstruct_from_text(t, bench.genes, ctrl, base)[1] for t in texts], axis=0).astype(np.float16)
            parse_mat[j] = np.mean([parse_dec.reconstruct_from_text(t, bench.genes, ctrl, base)[1] for t in texts], axis=0).astype(np.float16)
            done[j] = True
        processed += len(js)
        rate = processed / max(time.time() - t0, 1e-3)
        LOG.info("  gen [%d/%d] %.2f prompts/s | ETA %.1f min", int(done.sum()), n_items, rate, (n_items - int(done.sum())) / max(rate, 1e-6) / 60)
        if processed % args.checkpoint_every < args.gen_batch_size or int(done.sum()) == n_items:
            np.savez_compressed(ckpt_path, sample_keys=keys, rollout_lfc=tahoe_mat, parse_rollout_lfc=parse_mat,
                                signed_log_diff=log_diff, signed_prob_diff=prob_diff, done_mask=done)
            with gzip.open(rollouts_path, "wt", encoding="utf-8") as gz:
                for k_str, r_list in saved_rollouts.items():
                    gz.write(json.dumps({"sample_key": k_str, "rollouts": r_list}) + "\n")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_tok = [len(t.split()) for r in saved_rollouts.values() for t in r]
    stats = {"n_test_prompts": n_items, "mean_rollout_tokens": float(np.mean(n_tok)) if n_tok else 0.0,
             "frac_empty_rollouts": float(np.mean([n == 0 for n in n_tok])) if n_tok else 1.0}
    return {"sample_keys": keys, "rollout_lfc": tahoe_mat, "parse_rollout_lfc": parse_mat,
            "signed_log_diff": log_diff, "signed_prob_diff": prob_diff, "done_mask": done,
            "ckpt_path": ckpt_path, "rollouts_path": rollouts_path, "stats": stats}


# ----------------------------------------------------------------------------------------------
# Merge across folds into a 04-compatible prior file
# ----------------------------------------------------------------------------------------------
def merge_folds(bench: OP3Bench, args, k: int, out_dir: Path, suffix: str) -> Optional[Path]:
    n, g = len(bench.sample_keys), len(bench.genes)
    tahoe = np.zeros((n, g), dtype=np.float16)
    parse = np.zeros((n, g), dtype=np.float16)
    ld = np.zeros((n, g), dtype=np.float16)
    pdm = np.zeros((n, g), dtype=np.float16)
    done = np.zeros(n, dtype=bool)
    rollouts: Dict[str, List[str]] = {}
    fold_summaries = {}
    valid_mask = None
    for f_path in sorted(out_dir.glob(f"op3_cellgemma_lora_k{k}_fold*{suffix}.npz")):
        if ".partial" in f_path.name:
            continue
        z = np.load(f_path, allow_pickle=True)
        keys = [str(s) for s in z["sample_keys"]]
        idx = np.array([bench.key_to_idx[s] for s in keys])
        fdone = z["done_mask"].astype(bool)
        tahoe[idx[fdone]] = z["rollout_lfc"][fdone]
        parse[idx[fdone]] = z["parse_rollout_lfc"][fdone]
        ld[idx[fdone]] = z["signed_log_diff"][fdone]
        pdm[idx[fdone]] = z["signed_prob_diff"][fdone]
        done[idx[fdone]] = True
        valid_mask = z["valid_gene_mask"]
        fold_summaries[f_path.stem] = json.loads(str(z["summary_json"][0]))
        rp = f_path.with_name(f_path.name.replace(".npz", ".rollouts.jsonl.gz"))
        if rp.exists():
            with gzip.open(rp, "rt", encoding="utf-8") as gz:
                for line in gz:
                    if line.strip():
                        o = json.loads(line)
                        rollouts[o["sample_key"]] = o["rollouts"]
    if not fold_summaries:
        LOG.warning("No fold files found for k=%d (suffix '%s'); nothing to merge.", k, suffix)
        return None
    merged = out_dir / f"op3_cellgemma_lora_priors_k{k}{suffix}.npz"
    np.savez_compressed(
        merged,
        sample_keys=np.array(bench.sample_keys, dtype=object),
        genes=np.array(bench.genes, dtype=object),
        valid_gene_mask=valid_mask,
        signed_log_diff=ld, signed_prob_diff=pdm,
        rollout_lfc=tahoe, parse_rollout_lfc=parse,
        done_mask=done,
        has_rollouts=np.array([True]),
        load_mode=np.array([args.load_mode], dtype=object),
        num_rollouts=np.array([args.num_rollouts]),
        lora_k_anchors=np.array([k]),
        seed=np.array([args.seed]),
    )
    with gzip.open(merged.with_name(merged.name.replace(".npz", ".rollouts.jsonl.gz")), "wt", encoding="utf-8") as gz:
        for k_str, r_list in rollouts.items():
            gz.write(json.dumps({"sample_key": k_str, "rollouts": r_list}) + "\n")
    summary = {
        "k_anchors": k, "seed": args.seed, "n_folds_merged": len(fold_summaries),
        "n_samples_covered": int(done.sum()), "n_samples_total": n,
        "folds": fold_summaries,
        "config": {a: getattr(args, a) for a in vars(args)},
        "how_to_score": f"python scripts/04_evaluate_calm_cell.py --priors {merged} --output_prefix results/summary_op3_lora_k{k}{suffix}",
    }
    (out_dir / f"summary_op3_cellgemma_lora_k{k}{suffix}.json").write_text(json.dumps(summary, indent=2, default=str))
    LOG.info("Merged %d folds -> %s (%d/%d samples covered)", len(fold_summaries), merged, int(done.sum()), n)
    return merged


# ----------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tune CellGemma-E4B on OP3 anchors per CV fold.")
    p.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--model_id", default="google/cellgemma-e4b")
    p.add_argument("--tokenizer_path", default=None, help="Defaults to --model_id (or data/cellgemma_meta if present).")
    p.add_argument("--local_meta_dir", default="data/cellgemma_meta", help="Local copy of HF repo files (decoders/, tokenizer).")
    p.add_argument("--load_mode", choices=["bf16", "bf16_offload", "4bit"], default="bf16")
    p.add_argument("--k_values", default="8,16,32,64")
    p.add_argument("--folds", default="all", help="Comma list, e.g. fold_0,fold_1 (default: all 5).")
    p.add_argument("--seed", type=int, default=0, help="Run 0,1,2 for the 3-seed variance estimate.")
    # LoRA / optimisation
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--micro_batch", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=6144, help="Real CellGemma OP3 prompts are ~4,130-4,190 tokens; 4096 drops every example.")
    p.add_argument("--log_every", type=int, default=5)
    # targets
    p.add_argument("--n_target_genes", type=int, default=150, help="Balanced top-|residual| up/down genes per target.")
    p.add_argument("--target_format", choices=["up_then_down", "interleaved"], default="up_then_down")
    # generation
    p.add_argument("--num_rollouts", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--gen_batch_size", type=int, default=8)
    p.add_argument("--checkpoint_every", type=int, default=32)
    p.add_argument("--skip_logit_prior", action="store_true", help="Skip the 2-step KV-cached logit prior (saves ~15%% time).")
    p.add_argument("--merge_only", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="CPU smoke test: tiny random model, 1 fold, k=8, 2 anchors, 1 step.")
    p.add_argument("--dry_run_steps", type=int, default=1)
    p.add_argument("--smoke", action="store_true",
                   help="Real-model GPU smoke test: 8 anchors, 2 optimizer steps, 2 test prompts, outputs under <output_dir>/smoke/.")
    p.add_argument("--max_examples", type=int, default=0)
    p.add_argument("--max_train_steps", type=int, default=0)
    p.add_argument("--max_test_prompts", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.max_examples, args.max_train_steps, args.max_test_prompts, args.epochs = 8, 2, 2, 1
        args.output_dir = str(Path(args.output_dir) / "smoke")
        LOG.info("SMOKE MODE: real model, %d anchors, %d steps, %d test prompts -> %s",
                 args.max_examples, args.max_train_steps, args.max_test_prompts, args.output_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import torch

    if args.dry_run:
        if args.output_dir == "results":
            args.output_dir = tempfile.mkdtemp(prefix="lora16_dry_")
        args.k_values, args.folds, args.epochs = "8", "fold_0", 1
        args.max_seq_len, args.max_new_tokens, args.num_rollouts = 256, 8, 2
        args.gen_batch_size, args.grad_accum, args.checkpoint_every = 2, 1, 2
        LOG.info("DRY RUN on CPU -> outputs in %s", args.output_dir)
    elif not torch.cuda.is_available():
        LOG.warning("No CUDA GPU detected; the real 8B bf16 model will not fit/finish on CPU. Use --dry_run locally.")
    else:
        LOG.info("GPU: %s (%.1f GiB)", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30)

    if args.tokenizer_path is None:
        args.tokenizer_path = args.local_meta_dir if (Path(args.local_meta_dir) / "tokenizer.json").exists() else args.model_id

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    bench = OP3Bench(Path(args.benchmark_dir))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.seed == 0 else f"_seed{args.seed}"
    k_values = [int(x) for x in args.k_values.split(",")]
    folds = sorted(bench.splits["cv_folds"].keys()) if args.folds == "all" else args.folds.split(",")

    if args.merge_only:
        for k in k_values:
            merge_folds(bench, args, k, out_dir, suffix)
        return

    tokenizer = load_tokenizer(args.tokenizer_path)
    ext_probe = make_extractor(None, tokenizer)
    gene_token_ids, valid_mask = ext_probe.map_gene_token_ids(bench.genes)
    LOG.info("Mapped %d/%d OP3 eval genes to single-token vocabulary IDs.", int(valid_mask.sum()), len(bench.genes))
    decoders = load_decoders(args)
    base_model = load_base_model(args, tokenizer)

    for k in k_values:
        for fold_name in folds:
            f_idx = int(fold_name.split("_")[-1])
            tag = f"k{k}_fold{f_idx}{suffix}"
            out_npz = out_dir / f"op3_cellgemma_lora_{tag}.npz"
            if out_npz.exists():
                LOG.info("[%s] already complete -> %s (skip)", tag, out_npz)
                continue
            anchors, tests, per_ct = bench.fold_anchor_and_test_indices(fold_name, k)
            if args.dry_run:
                anchors, tests = anchors[:2], tests[:2]
            if args.max_examples:
                anchors = anchors[: args.max_examples]
            if args.max_test_prompts:
                tests = tests[: args.max_test_prompts]
            LOG.info("[%s] %d anchor prompts (%d lineages), %d test prompts", tag, len(anchors), len(per_ct), len(tests))

            examples = []
            target_lens = []
            for i in anchors:
                tgt = build_target_text(bench.residual_target(i), bench.genes, valid_mask, args.n_target_genes, args.target_format)
                ex = tokenize_example(tokenizer, bench.prompts[bench.sample_keys[i]]["wrapped_prompt"], tgt,
                                      args.max_seq_len, truncate_prompt_for_dry_run=args.dry_run)
                if ex is not None:
                    examples.append(ex)
                    target_lens.append(int(np.sum(np.array(ex["labels"]) != -100)))
            if not examples:
                raise RuntimeError(f"[{tag}] 0 training examples survived tokenization: every prompt exceeded "
                                   f"--max_seq_len={args.max_seq_len}. Raise --max_seq_len (prompts are ~4.2k tokens).")
            LOG.info("[%s] %d training examples; mean seq len %.0f; mean target tokens %.0f; example target: %s",
                     tag, len(examples), np.mean([len(e["input_ids"]) for e in examples]), np.mean(target_lens),
                     build_target_text(bench.residual_target(anchors[0]), bench.genes, valid_mask, 8, args.target_format))

            torch.manual_seed(args.seed * 1000 + f_idx * 10 + k)
            peft_model = wrap_lora(base_model, args)
            adapter_dir = out_dir / "lora_adapters" / f"k{k}_fold{f_idx}_seed{args.seed}"
            t_train = time.time()
            loss_curve = train_lora(peft_model, tokenizer, examples, args, adapter_dir)
            train_min = (time.time() - t_train) / 60
            LOG.info("[%s] training done in %.1f min; loss curve %s", tag, train_min, [round(x, 4) for x in loss_curve])

            ext = make_extractor(peft_model, tokenizer)
            res = generate_fold_outputs(ext, bench, tests, gene_token_ids, valid_mask, decoders, out_npz, args)
            summary = {
                "fold": fold_name, "k_anchors": k, "seed": args.seed, "n_anchor_prompts": len(anchors),
                "n_train_examples": len(examples), "per_cell_type": per_ct, "train_minutes": round(train_min, 2),
                "loss_curve": loss_curve, "generation_stats": res["stats"], "target_format": args.target_format,
            }
            np.savez_compressed(
                out_npz,
                sample_keys=res["sample_keys"],
                cell_types=np.array([bench.cell_types[i] for i in tests], dtype=object),
                compounds=np.array([bench.compounds[i] for i in tests], dtype=object),
                genes=np.array(bench.genes, dtype=object),
                valid_gene_mask=valid_mask,
                rollout_lfc=res["rollout_lfc"], parse_rollout_lfc=res["parse_rollout_lfc"],
                signed_log_diff=res["signed_log_diff"], signed_prob_diff=res["signed_prob_diff"],
                done_mask=res["done_mask"], has_rollouts=np.array([True]),
                num_rollouts=np.array([args.num_rollouts]), lora_k_anchors=np.array([k]),
                summary_json=np.array([json.dumps(summary, default=str)], dtype=object),
            )
            if res["ckpt_path"].exists():
                res["ckpt_path"].unlink()
            LOG.info("[%s] saved %s", tag, out_npz)

            # Detach LoRA so the next (fold, k) starts from the pristine pretrained weights.
            base_model = peft_model.unload()
            del peft_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        merge_folds(bench, args, k, out_dir, suffix)
    LOG.info("ALL DONE.")


if __name__ == "__main__":
    main()
