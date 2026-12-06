"""Fast Batched bfloat16 GPU Runner for CellGemma Prompt & Preprocessing Ablations.

Runs all 5 prompt/preprocessing variants across the top-quartile active primary human
`Myeloid cells` and `T cells CD4+` conditions (`prompts_ablation_active.jsonl.gz`):
  - Full unquantized `bfloat16` precision
  - Exact 2-step KV-cached `signed_prob_diff` priors
  - Batched `3x T=0.7` official rollouts (`max_new_tokens=768`, capturing up to ~380 residual DEGs)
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

from src.models.cellgemma_extractor import CellGemmaConfig, CellGemmaPriorExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts_jsonl", default="benchmarks/op3_pbmc/prompts_ablation_active.jsonl.gz")
    parser.add_argument("--genes_json", default="benchmarks/op3_pbmc/genes.json")
    parser.add_argument("--output_prefix", default="results/op3_prompt_ablations_bf16")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_rollouts", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    args = parser.parse_args()

    import torch

    assert torch.cuda.is_available(), "CUDA GPU required!"
    print(f"GPU: {torch.cuda.get_device_name(0)} | batch={args.batch_size} x {args.num_rollouts} | max_new_tokens={args.max_new_tokens}")

    genes = json.loads(Path(args.genes_json).read_text())
    records = []
    with gzip.open(args.prompts_jsonl, "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                records.append(json.loads(line))

    n_items = len(records)
    n_genes = len(genes)
    ablation_ids = np.array([r["ablation_id"] for r in records], dtype=object)
    variants = np.array([r["variant"] for r in records], dtype=object)
    sample_keys = np.array([r["sample_key"] for r in records], dtype=object)

    out_npz = Path(f"{args.output_prefix}.npz")
    out_jsonl = Path(f"{args.output_prefix}.rollouts.jsonl.gz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    prob_diff_mat = np.zeros((n_items, n_genes), dtype=np.float16)
    saved_rollouts: Dict[str, List[str]] = {}

    extractor = CellGemmaPriorExtractor(CellGemmaConfig(load_mode="bf16")).load()
    gene_token_ids, valid_mask = extractor.map_gene_token_ids(genes)

    t0 = time.time()
    for b_start in range(0, n_items, args.batch_size):
        b_idxs = list(range(b_start, min(n_items, b_start + args.batch_size)))
        for idx in b_idxs:
            _, pd_vec = extractor.extract_single_prompt_prior(
                wrapped_prompt=records[idx]["wrapped_prompt"],
                gene_token_ids=gene_token_ids,
                valid_gene_mask=valid_mask,
            )
            prob_diff_mat[idx] = pd_vec.astype(np.float16)

        b_prompts = [records[idx]["wrapped_prompt"] for idx in b_idxs]
        b_rollouts = extractor.generate_official_rollouts_batched(
            b_prompts,
            num_rollouts=args.num_rollouts,
            temperature=0.7,
            max_new_tokens=args.max_new_tokens,
        )
        for idx, r_txts in zip(b_idxs, b_rollouts):
            saved_rollouts[records[idx]["ablation_id"]] = r_txts

        done = b_idxs[-1] + 1
        elapsed = time.time() - t0
        rate = done / max(elapsed, 1e-3)
        eta_min = (n_items - done) / max(rate, 1e-6) / 60.0
        print(f"  [{done}/{n_items}] {rate:.2f} prompts/s | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m", flush=True)

    np.savez_compressed(
        out_npz,
        ablation_ids=ablation_ids,
        variants=variants,
        sample_keys=sample_keys,
        genes=np.array(genes, dtype=object),
        signed_prob_diff=prob_diff_mat,
    )
    with gzip.open(out_jsonl, "wt", encoding="utf-8") as gz:
        for r in records:
            aid = r["ablation_id"]
            gz.write(
                json.dumps({
                    "ablation_id": aid,
                    "variant": r["variant"],
                    "sample_key": r["sample_key"],
                    "cell_type": r["cell_type"],
                    "compound": r["compound"],
                    "rollouts": saved_rollouts[aid],
                })
                + "\n"
            )
    print(f"ALL ABLATION PROMPTS DONE in {(time.time()-t0)/60:.2f} min! Saved {out_npz} and {out_jsonl}.", flush=True)


if __name__ == "__main__":
    main()
