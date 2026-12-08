"""Build the Cellarity GSE306429 benchmark bundles (DeMeo et al., Science 2025): 104 compounds x 10 cell types,
10x 3' scRNA-seq pseudobulks, 2 replicate wells per (cell type, compound) on different plates, DMSO controls, 24 h.

Two bundles, identical pipeline to scripts/10 (GDPx2):
  benchmarks/cellarity_primary : CD8+ T cells, CD34+ HSPCs, primary bronchial epithelial (HBEC), (pre)adipocytes (PAD)
  benchmarks/cellarity_lines   : A375, A549, HA1E, HEK293T, HepG2, PC3  (same assay, same lab, same compounds -> the
                                  cross-tissue vs cross-assay confound is broken within one experiment)
Per (cell type, compound) we keep the compound's modal dose, average the replicate wells (plate-matched DMSO baseline),
compute the 1->1 replicate noise ceiling (K=2) and Spearman-Brown oracle, select 3,000 genes by RMS LFC, and write
5 compound-disjoint folds (seed 42). Input: the public GEO pseudobulk h5ad (GSE306429_combined_pseudobulk.h5ad).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from typing import Dict, List
import numpy as np, pandas as pd
import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit.diagnostics import estimate_donor_noise_ceiling  # noqa: E402

PRIMARY = ["CD34+", "CD8+", "HBEC", "PAD"]
LINES = ["A375", "A549", "HA1E", "HEK293T", "HepG2", "PC3"]


def normalize_log1p_10k(counts: np.ndarray) -> np.ndarray:
    lib = counts.sum(axis=1, keepdims=True); lib[lib == 0] = 1.0
    return np.log1p(counts / lib * 1e4).astype(np.float32)


def build(adata, cell_types: List[str], out_dir: Path, name: str, vocab: List[str], smiles: Dict[str, str], min_reps: int = 2) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = adata.obs.copy(); obs["is_dmso"] = obs["compound_name"].str.upper() == "DMSO"
    keep = obs["cell_id"].isin(cell_types).to_numpy()
    obs = obs[keep].reset_index(drop=True)
    counts = adata.layers["counts"][keep]; counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    genes = [str(g).upper() for g in adata.var_names]
    gidx = {g: i for i, g in enumerate(genes)}
    common = [g for g in vocab if g in gidx]
    print(f"[{name}] vocab genes matched: {len(common)} / {len(vocab)}")
    mat = counts[:, [gidx[g] for g in common]].astype(np.float32)
    log_expr = normalize_log1p_10k(mat)
    ct_dmso_mean, plate_dmso_mean = {}, {}
    for ct in cell_types:
        m = (obs["cell_id"] == ct) & obs["is_dmso"]
        ct_dmso_mean[ct] = log_expr[m.to_numpy()].mean(axis=0)
        for pl, grp in obs[m].groupby("plate", observed=True):
            plate_dmso_mean[(ct, pl)] = log_expr[grp.index.to_numpy()].mean(axis=0)
    trt = obs[~obs["is_dmso"]]
    # modal dose per compound (across all cell types) so every cell type sees the same dose
    modal_dose = trt.groupby("compound_name", observed=True)["dose_uM"].agg(lambda s: s.value_counts().idxmax()).to_dict()
    compounds = sorted(c for c in trt["compound_name"].unique() if smiles.get(c))
    keys, cts, drugs, doses, r12, mean_lfcs = [], [], [], [], [], []
    rep_t: Dict[str, List[np.ndarray]] = {ct: [] for ct in cell_types}; rep_d: Dict[str, List[str]] = {ct: [] for ct in cell_types}
    for ct in cell_types:
        for dr in compounds:
            grp = trt[(trt["cell_id"] == ct) & (trt["compound_name"] == dr) & (np.isclose(trt["dose_uM"], modal_dose[dr]))]
            if len(grp) < min_reps:
                continue
            wells = np.stack([log_expr[i] - plate_dmso_mean.get((ct, obs.loc[i, "plate"]), ct_dmso_mean[ct]) for i in grp.index], axis=0)
            mean_lfcs.append(wells.mean(axis=0)); keys.append(f"{ct}__{dr}"); cts.append(ct); drugs.append(dr); doses.append(float(modal_dose[dr]))
            r12.append(float(np.linalg.norm(wells[:1].mean(axis=0))))  # activity ranked on replicate 1 only (held-out selection)
            rep_t[ct].append(wells[:2]); rep_d[ct].append(dr)
    lfc_full = np.stack(mean_lfcs).astype(np.float32)
    top = np.sort(np.argsort(np.sqrt(np.mean(lfc_full ** 2, axis=0)))[::-1][:3000]); top_genes = [common[i] for i in top]
    ceilings = {}
    for ct in cell_types:
        if len(rep_t[ct]) < 5:
            continue
        arr = np.stack(rep_t[ct], axis=1)[:, :, top]  # (2, N, 3000)
        c = estimate_donor_noise_ceiling(arr, top_de_k=50)
        r1 = np.linalg.norm(arr[0], axis=1); act = r1 >= np.quantile(r1, 0.75)
        ca = estimate_donor_noise_ceiling(arr[:, act, :], top_de_k=50)
        ceilings[ct] = {"n_compounds": int(arr.shape[1]), "lodo_all_3k": c.r_lodo_all, "lodo_top50": c.r_lodo_top50,
                        "oracle_2rep_all": c.r_oracle_kdonor_all, "active_q4_n": int(act.sum()), "active_q4_lodo_all_3k": ca.r_lodo_all, "active_q4_lodo_top50": ca.r_lodo_top50}
        print(f"  {ct:8s} n={arr.shape[1]:3d} 1->1 ceiling all={c.r_lodo_all:.3f} top50={c.r_lodo_top50:.3f} | active Q4 top50={ca.r_lodo_top50:.3f} (n={act.sum()})")
    rng = np.random.default_rng(42); perm = rng.permutation(compounds).tolist()
    folds = {f"fold_{i}": {"calibration_pool": sorted(d for d in compounds if d not in set(perm[i::5])), "test_compounds": sorted(perm[i::5])} for i in range(5)}
    ctrl_full = np.stack([ct_dmso_mean[ct] for ct in cell_types]).astype(np.float32)
    np.savez_compressed(out_dir / f"{name}_lfc.npz", sample_keys=np.array(keys, dtype=object), sample_cell_types=np.array(cts, dtype=object),
                        sample_compounds=np.array(drugs, dtype=object), sample_doses_uM=np.array(doses, dtype=np.float32),
                        sample_r12_activity_norm=np.array(r12, dtype=np.float32), lfc_matrix=lfc_full[:, top], gene_names=np.array(top_genes, dtype=object),
                        all_gene_names=np.array(common, dtype=object), cell_types=np.array(cell_types, dtype=object), ctrl_expr=ctrl_full[:, top], ctrl_expr_all_genes=ctrl_full)
    (out_dir / "splits_and_ceiling.json").write_text(json.dumps({
        "dataset": "GEO GSE306429 (Cellarity, DeMeo et al. Science 2025) pseudobulk; 10x 3' v3.1 + hashing; 24 h",
        "subset": name, "cell_types": cell_types, "n_conditions": len(keys), "unique_compounds": compounds,
        "compound_to_smiles": {c: smiles[c] for c in compounds}, "compound_to_dose_uM": {c: float(modal_dose[c]) for c in compounds},
        "replicate_noise_ceiling": ceilings, "cv_folds": folds,
        "notes": "2 replicate wells per condition on different plates; donor identity not in public metadata (methods: two healthy donors for HBEC and CD8+). Ceiling is 1->1 replicate (K=2)."}, indent=2))
    (out_dir / "genes.json").write_text(json.dumps(top_genes))
    print(f"[{name}] saved {len(keys)} conditions, {len(compounds)} compounds -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default="data/cellarity/GSE306429_combined_pseudobulk.h5ad")
    ap.add_argument("--smiles_cache", default="data/cellarity/smiles_cache.json")
    a = ap.parse_args()
    op3 = np.load("benchmarks/op3_pbmc/op3_pseudobulk_lfc.npz", allow_pickle=True)
    if "all_gene_names" in op3:
        vocab = [str(g) for g in op3["all_gene_names"]]
    else:
        vocab = sorted(set(str(g).upper() for g in ad.read_h5ad("benchmarks/op3_pbmc/op3_dmso_baseline.h5ad").var_names))
    smiles = json.loads(Path(a.smiles_cache).read_text())
    adata = ad.read_h5ad(a.h5ad)
    build(adata, PRIMARY, Path("benchmarks/cellarity_primary"), "cellarity_primary", vocab, smiles)
    build(adata, LINES, Path("benchmarks/cellarity_lines"), "cellarity_lines", vocab, smiles)


if __name__ == "__main__":
    main()
