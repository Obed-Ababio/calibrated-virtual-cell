"""GPU Extraction Script for google/cellgemma-e4b (Supports 12 GB 3080 Ti & 48/80 GB Cloud GPUs).

Extracts:
  1. Deterministic 2-step KV-cached continuous directional priors across all genes
  2. Optional batched official T=0.7 multi-rollouts (`--also_run_official_rollouts --batch_size 8
     --num_rollouts 3`), saving:
       - Reconstructed LFCs from both `decoders/tahoe` and `decoders/parse`
       - Full generated `+GENE -GENE` text transcripts (`*.rollouts.jsonl.gz`) for downstream
         custom ExpressionDecoder retraining on CPU without re-running the GPU.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    CellGemmaConfig,
    CellGemmaPriorExtractor,
    OfficialExpressionDecoder,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CellGemma priors & official rollouts.")
    parser.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    parser.add_argument("--output_npz", default="results/op3_cellgemma_priors.npz")
    parser.add_argument(
        "--load_mode",
        choices=["4bit", "bf16_offload", "bf16"],
        default="bf16",
        help="Use 'bf16' on 24-80 GB cloud GPUs (L40S/A100/H100); '4bit' on 12 GB 3080 Ti",
    )
    parser.add_argument("--also_run_official_rollouts", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8, help="Prompt batch size for rollouts")
    parser.add_argument("--num_rollouts", type=int, default=3, help="T=0.7 rollouts averaged per prompt")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--checkpoint_every", type=int, default=32)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA GPU not detected! Extraction on CPU will be very slow.")
    else:
        dev_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(
            f"Detected GPU: {dev_name} ({vram_gb:.1f} GiB VRAM) | "
            f"load_mode={args.load_mode} | rollouts={args.also_run_official_rollouts} "
            f"(batch={args.batch_size} x {args.num_rollouts})"
        )

    bench_dir = Path(args.benchmark_dir)
    genes = json.loads((bench_dir / "genes.json").read_text())
    prompts_records = []
    with gzip.open(bench_dir / "prompts_op3.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts_records.append(json.loads(line))

    n_items = len(prompts_records)
    n_genes = len(genes)
    sample_keys = np.array([rec["sample_key"] for rec in prompts_records], dtype=object)
    print(f"Loaded {n_items} perturbation prompts across {n_genes} human protein-coding genes.")

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".partial.npz")
    rollouts_jsonl_path = out_path.with_suffix(".rollouts.jsonl.gz")

    log_diff_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    prob_diff_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    tahoe_rollout_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    parse_rollout_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    done_mask = np.zeros(n_items, dtype=bool)
    saved_rollouts: Dict[str, List[str]] = {}

    if ckpt_path.exists():
        ckpt = np.load(ckpt_path, allow_pickle=True)
        log_diff_mat[:] = ckpt["signed_log_diff"]
        prob_diff_mat[:] = ckpt["signed_prob_diff"]
        if "rollout_lfc" in ckpt:
            tahoe_rollout_mat[:] = ckpt["rollout_lfc"]
        if "parse_rollout_lfc" in ckpt:
            parse_rollout_mat[:] = ckpt["parse_rollout_lfc"]
        done_mask[:] = ckpt["done_mask"]
        print(f"Resuming from checkpoint: {int(done_mask.sum())}/{n_items} already completed.")

    if rollouts_jsonl_path.exists():
        with gzip.open(rollouts_jsonl_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if line.strip():
                    obj = json.loads(line)
                    saved_rollouts[obj["sample_key"]] = obj["rollouts"]

    extractor = CellGemmaPriorExtractor(CellGemmaConfig(load_mode=args.load_mode)).load()
    gene_token_ids, valid_mask = extractor.map_gene_token_ids(genes)
    print(
        f"Mapped {int(valid_mask.sum())}/{n_genes} benchmark genes "
        f"({100.0 * valid_mask.mean():.1f}%) to single-token CellGemma vocabulary IDs."
    )

    tahoe_decoder = None
    parse_decoder = None
    celltype_to_ctrl = {}
    celltype_to_base = {}
    if args.also_run_official_rollouts:
        from huggingface_hub import hf_hub_download

        tahoe_w = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/model.safetensors")
        parse_w = hf_hub_download("google/cellgemma-e4b", "decoders/parse/model.safetensors")
        tahoe_decoder = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(tahoe_w)
        parse_decoder = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(parse_w)

        ctrl_npz = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
        celltype_to_ctrl = {
            str(ct): ctrl_npz["ctrl_expr"][i].astype(np.float32)
            for i, ct in enumerate(ctrl_npz["cell_types"])
        }
        celltype_to_base = {
            str(ct): ctrl_npz["mean_baseline_expr"][i].astype(np.float32)
            for i, ct in enumerate(ctrl_npz["cell_types"])
        }

    pending_indices = [i for i in range(n_items) if not done_mask[i]]
    t0 = time.time()
    processed_since_start = 0

    step = max(1, args.batch_size if args.also_run_official_rollouts else 1)
    for b_start in range(0, len(pending_indices), step):
        batch_idxs = pending_indices[b_start : b_start + step]

        # 1. Exact 2-step KV-cached directional probabilities
        for idx in batch_idxs:
            ld, pd = extractor.extract_single_prompt_prior(
                wrapped_prompt=prompts_records[idx]["wrapped_prompt"],
                gene_token_ids=gene_token_ids,
                valid_gene_mask=valid_mask,
            )
            log_diff_mat[idx] = ld.astype(np.float16)
            prob_diff_mat[idx] = pd.astype(np.float16)

        # 2. Optional batched multi-rollout generation + dual pretrained decoder reconstruction
        if args.also_run_official_rollouts and tahoe_decoder is not None and parse_decoder is not None:
            b_prompts = [prompts_records[idx]["wrapped_prompt"] for idx in batch_idxs]
            b_rollouts = extractor.generate_official_rollouts_batched(
                b_prompts,
                num_rollouts=args.num_rollouts,
                temperature=0.7,
                max_new_tokens=args.max_new_tokens,
            )
            for idx, r_texts in zip(batch_idxs, b_rollouts):
                ct = prompts_records[idx]["cell_type"]
                key = prompts_records[idx]["sample_key"]
                saved_rollouts[key] = r_texts

                t_lfcs = [
                    tahoe_decoder.reconstruct_from_text(
                        txt, genes, celltype_to_ctrl[ct], celltype_to_base[ct]
                    )[1]
                    for txt in r_texts
                ]
                p_lfcs = [
                    parse_decoder.reconstruct_from_text(
                        txt, genes, celltype_to_ctrl[ct], celltype_to_base[ct]
                    )[1]
                    for txt in r_texts
                ]
                tahoe_rollout_mat[idx] = np.mean(t_lfcs, axis=0).astype(np.float16)
                parse_rollout_mat[idx] = np.mean(p_lfcs, axis=0).astype(np.float16)

        for idx in batch_idxs:
            done_mask[idx] = True
        processed_since_start += len(batch_idxs)
        done_count = int(done_mask.sum())

        elapsed = time.time() - t0
        rate = processed_since_start / max(elapsed, 1e-3)
        eta_min = (n_items - done_count) / max(rate, 1e-6) / 60.0
        print(f"  [{done_count}/{n_items}] {rate:.2f} prompts/s | ETA: {eta_min:.1f} min")

        if processed_since_start % args.checkpoint_every < step or done_count == n_items:
            np.savez_compressed(
                ckpt_path,
                sample_keys=sample_keys,
                signed_log_diff=log_diff_mat,
                signed_prob_diff=prob_diff_mat,
                rollout_lfc=tahoe_rollout_mat,
                parse_rollout_lfc=parse_rollout_mat,
                done_mask=done_mask,
                has_rollouts=np.array([bool(args.also_run_official_rollouts)]),
            )
            if args.also_run_official_rollouts:
                with gzip.open(rollouts_jsonl_path, "wt", encoding="utf-8") as gz:
                    for k_str, r_list in saved_rollouts.items():
                        gz.write(json.dumps({"sample_key": k_str, "rollouts": r_list}) + "\n")

    np.savez_compressed(
        out_path,
        sample_keys=sample_keys,
        genes=np.array(genes, dtype=object),
        valid_gene_mask=valid_mask,
        signed_log_diff=log_diff_mat,
        signed_prob_diff=prob_diff_mat,
        rollout_lfc=tahoe_rollout_mat,
        parse_rollout_lfc=parse_rollout_mat,
        has_rollouts=np.array([bool(args.also_run_official_rollouts)]),
        load_mode=np.array([args.load_mode], dtype=object),
        num_rollouts=np.array([args.num_rollouts if args.also_run_official_rollouts else 0]),
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\nSaved CellGemma outputs to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB).")
    if args.also_run_official_rollouts and rollouts_jsonl_path.exists():
        print(
            f"Saved raw rollout transcripts to {rollouts_jsonl_path} "
            f"({rollouts_jsonl_path.stat().st_size / (1024*1024):.2f} MB)."
        )


if __name__ == "__main__":
    main()
