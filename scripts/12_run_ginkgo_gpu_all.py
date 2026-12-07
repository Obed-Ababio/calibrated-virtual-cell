"""All-in-One GPU Runner for GDPx2 (4 primary non-blood tissues) & GDPx1 (A549 cancer positive control).

Runs on a single 48 GB GPU (~10 minutes total):
  1. google/cellgemma-e4b (unquantized bfloat16, batch_size=8, 2x T=0.7 rollouts, max_new_tokens=512)
     across all 472 prompts (328 GDPx2 primary + 144 GDPx1 A549).
  2. arcinstitute/STATE (SE-600M + ST-SE-Tahoe) on GPU across gdpx2_state_in.h5ad & gdpx1_state_in.h5ad.

Saves all compact outputs into results/ginkgo_gpu_outputs/ for instant scp retrieval.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time

import anndata as ad
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.cellgemma_extractor import CellGemmaConfig, CellGemmaPriorExtractor


def run_cellgemma_gdpx(out_dir: Path) -> None:
    print("\n================ [GPU 1/2] CELLGEMMA-E4B bfloat16 ON GDPx2 + GDPx1 ================", flush=True)
    t0 = time.time()
    records = []
    with gzip.open("benchmarks/gdpx_prompts_all.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                records.append(json.loads(line))

    extractor = CellGemmaPriorExtractor(CellGemmaConfig(load_mode="bf16")).load()
    saved_rollouts = {}
    bs = 16
    n_items = len(records)
    for b_start in range(0, n_items, bs):
        b_idxs = list(range(b_start, min(n_items, b_start + bs)))
        b_prompts = [records[i]["wrapped_prompt"] for i in b_idxs]
        b_rollouts = extractor.generate_official_rollouts_batched(
            b_prompts,
            num_rollouts=2,
            temperature=0.7,
            max_new_tokens=384,
        )
        for i, r_txts in zip(b_idxs, b_rollouts):
            saved_rollouts[records[i]["prompt_id"]] = r_txts
        done = b_idxs[-1] + 1
        if done % 32 == 0 or done == n_items:
            el = time.time() - t0
            print(f"  [{done}/{n_items}] {done/max(el,1e-3):.2f} prompts/s | elapsed={el/60:.1f}m", flush=True)

    out_jsonl = out_dir / "gdpx_cellgemma_bf16.rollouts.jsonl.gz"
    with gzip.open(out_jsonl, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps({
                "prompt_id": r["prompt_id"],
                "dataset": r["dataset"],
                "sample_key": r["sample_key"],
                "cell_type": r["cell_type"],
                "compound": r["compound"],
                "rollouts": saved_rollouts[r["prompt_id"]],
            }) + "\n")
    print(f"Saved CellGemma rollouts to {out_jsonl} in {(time.time()-t0)/60:.1f}m", flush=True)

    # Free VRAM before Arc STATE
    del extractor
    torch.cuda.empty_cache()


def run_state_one(tag: str, in_h5: Path, out_dir: Path, se_dir: Path, se_ckpt: Path, se_cfg: Path, st_dir: Path, st_ckpt: Path) -> None:
    print(f"\n--- Running Arc STATE on {tag} ({in_h5}) ---", flush=True)
    se_out = out_dir / f"{tag}_real_se.h5ad"
    subprocess.run(
        ["state", "emb", "transform", "--model-folder", str(se_dir), "--checkpoint", str(se_ckpt), "--config", str(se_cfg), "--input", str(in_h5), "--output", str(se_out)],
        check=True,
    )
    ad_se = ad.read_h5ad(se_out)
    vd = pickle.load(open(st_dir / "var_dims.pkl", "rb"))
    tahoe_map = {}
    for pk in vd["pert_names"]:
        if isinstance(pk, str) and pk.startswith("[("):
            m = re.search(r"\('([^']+)',\s*([0-9.]+),\s*'uM'\)", pk)
            if m:
                tahoe_map.setdefault(m.group(1).lower().strip(), []).append(pk)

    dmso_mask = ad_se.obs["is_dmso"].to_numpy()
    ad_dmso = ad_se[dmso_mask].copy()
    ov_drugs = sorted(ad_se.obs.loc[~dmso_mask, "compound"].astype(str).unique().tolist())
    ctrl_pk = "[('DMSO_TF', 0.0, 'uM')]"

    parts = []
    for pk in [ctrl_pk] + [pk for d in ov_drugs for pk in tahoe_map.get(d.lower().strip(), [])]:
        p = ad_dmso.copy()
        p.obs["drugname_drugconc"] = pk
        p.obs["sample"] = "smp_1495"
        parts.append(p)
    inf_in = out_dir / f"{tag}_infer_in.h5ad"
    inf_out = out_dir / f"{tag}_state_zeroshot.h5ad"
    ad.concat(parts, ignore_index=True).write_h5ad(inf_in)
    subprocess.run(
        [
            "state", "tx", "infer",
            "--model-dir", str(st_dir),
            "--checkpoint", str(st_ckpt),
            "--adata", str(inf_in),
            "--pert-col", "drugname_drugconc",
            "--celltype-col", "cell_type",
            "--batch-col", "sample",
            "--control-pert", ctrl_pk,
            "--embed-key", "X_state",
            "--output", str(inf_out),
        ],
        check=True,
    )
    # Remove large intermediate infer_in, keep compact obsm-only copies
    inf_in.unlink(missing_ok=True)
    # Strip raw X matrices from se_out and inf_out so scp is < 10 MB!
    for p_h5 in [se_out, inf_out]:
        a = ad.read_h5ad(p_h5)
        compact = ad.AnnData(X=np.zeros((a.n_obs, 1), dtype=np.float32), obs=a.obs.copy())
        for k in ("X_state", "X_hvg"):
            if k in a.obsm:
                compact.obsm[k] = np.asarray(a.obsm[k], dtype=np.float32)
        compact.write_h5ad(p_h5)
        print(f"  Compacted {p_h5} -> {p_h5.stat().st_size/1e6:.2f} MB", flush=True)


def run_state_gdpx(out_dir: Path) -> None:
    print("\n================ [GPU 2/2] ARC STATE (SE-600M + ST-SE-Tahoe) ON GDPx2 + GDPx1 ================", flush=True)
    from huggingface_hub import snapshot_download
    se_dir = Path(snapshot_download("arcinstitute/SE-600M", allow_patterns=["se600m_epoch16.ckpt", "config.yaml", "protein_embeddings.pt"]))
    st_root = Path(snapshot_download("arcinstitute/ST-SE-Tahoe", allow_patterns=["zeroshot/state_generalization_zeroshot_X_state/**"]))
    st_dir = st_root / "zeroshot" / "state_generalization_zeroshot_X_state"
    se_ckpt = se_dir / "se600m_epoch16.ckpt"
    se_cfg = se_dir / "config.yaml"
    st_ckpt = st_dir / "checkpoints" / "final.ckpt"

    run_state_one("gdpx2", Path("data/state_cache/ginkgo/gdpx2_state_in.h5ad"), out_dir, se_dir, se_ckpt, se_cfg, st_dir, st_ckpt)
    run_state_one("gdpx1", Path("data/state_cache/ginkgo/gdpx1_state_in.h5ad"), out_dir, se_dir, se_ckpt, se_cfg, st_dir, st_ckpt)


def main() -> None:
    out_dir = Path("results/ginkgo_gpu_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cellgemma_gdpx(out_dir)
    run_state_gdpx(out_dir)
    (out_dir / "DONE.txt").write_text("ALL_DONE\n")
    print("\n=== ALL GPU JOBS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
