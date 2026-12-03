"""GPU Extraction Script for google/cellgemma-e4b (Tuned for 12 GB RTX 3080 Ti).

Reads pre-built CellGemma prompts from `benchmarks/op3_pbmc/prompts_op3.jsonl.gz`,
loads `google/cellgemma-e4b` in 4-bit NF4 (~6 GB VRAM, fits comfortably in 12 GB 3080 Ti)
or bfloat16 CPU/GPU offload, and extracts:
  1. Deterministic 2-step KV-cached continuous directional priors across all genes
  2. Optional official stochastic generation (`temperature=0.7`) for DeepMind decoder baseline

Saves compact `results/op3_cellgemma_priors.npz` with checkpoint resume support.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    CellGemmaConfig,
    CellGemmaPriorExtractor,
    OfficialExpressionDecoder,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CellGemma priors on RTX 3080 Ti.")
    parser.add_argument(
        "--benchmark_dir",
        default="benchmarks/op3_pbmc",
        help="Directory containing prompts_op3.jsonl.gz and genes.json",
    )
    parser.add_argument(
        "--output_npz",
        default="results/op3_cellgemma_priors.npz",
        help="Output .npz path for continuous gene-token priors",
    )
    parser.add_argument(
        "--load_mode",
        choices=["4bit", "bf16_offload", "bf16"],
        default="4bit",
        help="4bit recommended for 12 GB RTX 3080 Ti (~6 GB VRAM); bf16_offload uses CPU spillover",
    )
    parser.add_argument(
        "--also_run_official_rollouts",
        action="store_true",
        help="Also run slow autoregressive T=0.7 generation + pretrained Tahoe ExpressionDecoder",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Max tokens when --also_run_official_rollouts is set",
    )
    parser.add_argument("--checkpoint_every", type=int, default=25)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA GPU not detected! Extraction on CPU will be very slow.")
    else:
        dev_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Detected GPU: {dev_name} ({vram_gb:.1f} GiB VRAM) | load_mode={args.load_mode}")

    bench_dir = Path(args.benchmark_dir)
    genes = json.loads((bench_dir / "genes.json").read_text())
    prompts_records = []
    with gzip.open(bench_dir / "prompts_op3.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts_records.append(json.loads(line))

    n_items = len(prompts_records)
    n_genes = len(genes)
    print(f"Loaded {n_items} perturbation prompts across {n_genes} human protein-coding genes.")

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".partial.npz")

    log_diff_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    prob_diff_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    rollout_lfc_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    done_mask = np.zeros(n_items, dtype=bool)

    if ckpt_path.exists():
        ckpt = np.load(ckpt_path)
        log_diff_mat[:] = ckpt["signed_log_diff"]
        prob_diff_mat[:] = ckpt["signed_prob_diff"]
        if "rollout_lfc" in ckpt:
            rollout_lfc_mat[:] = ckpt["rollout_lfc"]
        done_mask[:] = ckpt["done_mask"]
        print(f"Resuming from checkpoint: {int(done_mask.sum())}/{n_items} already completed.")

    extractor = CellGemmaPriorExtractor(CellGemmaConfig(load_mode=args.load_mode)).load()
    gene_token_ids, valid_mask = extractor.map_gene_token_ids(genes)
    print(
        f"Mapped {int(valid_mask.sum())}/{n_genes} benchmark genes "
        f"({100.0 * valid_mask.mean():.1f}%) to single-token CellGemma vocabulary IDs."
    )

    tahoe_decoder = None
    if args.also_run_official_rollouts:
        from huggingface_hub import hf_hub_download

        dec_weights = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/model.safetensors")
        tahoe_decoder = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(dec_weights)
        ctrl_npz = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
        celltype_to_ctrl = {
            str(ct): ctrl_npz["ctrl_expr"][i] for i, ct in enumerate(ctrl_npz["cell_types"])
        }
        celltype_to_base = {
            str(ct): ctrl_npz["mean_baseline_expr"][i] for i, ct in enumerate(ctrl_npz["cell_types"])
        }

    t0 = time.time()
    for idx, rec in enumerate(prompts_records):
        if done_mask[idx]:
            continue

        ld, pd = extractor.extract_single_prompt_prior(
            wrapped_prompt=rec["wrapped_prompt"],
            gene_token_ids=gene_token_ids,
            valid_gene_mask=valid_mask,
        )
        log_diff_mat[idx] = ld.astype(np.float16)
        prob_diff_mat[idx] = pd.astype(np.float16)

        if args.also_run_official_rollouts and tahoe_decoder is not None:
            txt = extractor.generate_official_rollout(
                rec["wrapped_prompt"], max_new_tokens=args.max_new_tokens
            )
            ct = rec["cell_type"]
            _, pred_lfc = tahoe_decoder.reconstruct_from_text(
                txt, genes, celltype_to_ctrl[ct], celltype_to_base[ct]
            )
            rollout_lfc_mat[idx] = pred_lfc.astype(np.float16)

        done_mask[idx] = True
        done_count = int(done_mask.sum())

        if done_count % 10 == 0 or done_count == n_items:
            elapsed = time.time() - t0
            rate = done_count / max(elapsed, 1e-3)
            eta_min = (n_items - done_count) / max(rate, 1e-6) / 60.0
            print(f"  [{done_count}/{n_items}] {rate:.2f} prompts/s | ETA: {eta_min:.1f} min")

        if done_count % args.checkpoint_every == 0:
            np.savez_compressed(
                ckpt_path,
                signed_log_diff=log_diff_mat,
                signed_prob_diff=prob_diff_mat,
                rollout_lfc=rollout_lfc_mat,
                done_mask=done_mask,
            )

    sample_keys = np.array([rec["sample_key"] for rec in prompts_records], dtype=object)
    np.savez_compressed(
        out_path,
        sample_keys=sample_keys,
        genes=np.array(genes, dtype=object),
        valid_gene_mask=valid_mask,
        signed_log_diff=log_diff_mat,
        signed_prob_diff=prob_diff_mat,
        rollout_lfc=rollout_lfc_mat,
        has_rollouts=np.array([bool(args.also_run_official_rollouts)]),
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\nSaved CellGemma priors to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB).")
    print("Next step: python scripts/04_evaluate_calm_cell.py --priors results/op3_cellgemma_priors.npz")


if __name__ == "__main__":
    main()
