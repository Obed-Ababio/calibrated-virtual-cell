"""Build curated GDPx2 (4 primary human non-blood tissues) and GDPx1 (A549 cancer positive control) benchmarks.

Follows the exact same preprocessing, DMSO-only control subtraction, CellGemma vocabulary
intersection, and empirical replicate noise-ceiling protocol as OP3 (GSE279945).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit.diagnostics import estimate_donor_noise_ceiling


def fetch_smiles_pubchem(names: List[str], cache_path: Path) -> Dict[str, str]:
    cache: Dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [n for n in names if n not in cache]
    if missing:
        print(f"Fetching SMILES from PubChem for {len(missing)} compounds...")
    for idx, name in enumerate(missing):
        q = urllib.parse.quote(name.strip())
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/CanonicalSMILES,IsomericSMILES/JSON"
        smi = ""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "calibrated-virtual-cell/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                props = obj["PropertyTable"]["Properties"][0]
                smi = props.get("CanonicalSMILES") or props.get("IsomericSMILES") or props.get("ConnectivitySMILES") or props.get("SMILES") or ""
        except Exception:
            smi = ""
        cache[name] = smi
        if (idx + 1) % 25 == 0 or (idx + 1) == len(missing):
            cache_path.write_text(json.dumps(cache, indent=2))
            print(f"  [{idx+1}/{len(missing)}] fetched (non-empty so far: {sum(1 for v in cache.values() if v)}/{len(cache)})")
        time.sleep(0.18)
    cache_path.write_text(json.dumps(cache, indent=2))
    return cache


def normalize_log1p_10k(counts: np.ndarray) -> np.ndarray:
    """counts: (n_samples, n_genes) -> library-size normalized to 1e4 + log1p."""
    tot = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(counts / tot * 1e4).astype(np.float32)


def build_gdpx2(vocab_genes: List[str], smiles_cache_path: Path) -> None:
    print("\n================ BUILDING GDPx2 (4 PRIMARY NON-BLOOD TISSUES) ================")
    data_dir = Path("data/ginkgo/gdpx2")
    out_dir = Path("benchmarks/gdpx2_primary")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv", low_memory=False)
    id_col = "sample_id" if "sample_id" in meta.columns else "sequenced_id"
    meta["sequenced_id_str"] = meta[id_col].astype(str)

    # Filter to 900 nM (~0.9 uM, closest to OP3 1 uM) + DMSO negative controls
    keep_mask = (meta["sample_type"] == "Ginkgo Neg Control - DMSO") | (meta["compound_concentration"] == 900.0)
    sub_meta = meta[keep_mask].copy().reset_index(drop=True)
    needed_cols = ["gene"] + sub_meta["sequenced_id_str"].tolist()

    tbl = pq.read_table(data_dir / "gene_counts.parquet", columns=needed_cols)
    df_counts = tbl.to_pandas().set_index("gene")
    df_counts.index = df_counts.index.astype(str).str.upper()
    df_counts = df_counts[~df_counts.index.duplicated(keep="first")]

    vocab_set = set(vocab_genes)
    common_genes = [g for g in vocab_genes if g in df_counts.index]
    print(f"GDPx2 matched CellGemma vocab genes: {len(common_genes)} / {len(vocab_genes)}")

    mat = df_counts.loc[common_genes, sub_meta["sequenced_id_str"].tolist()].to_numpy(dtype=np.float32).T  # (N_wells, G)
    log_expr = normalize_log1p_10k(mat)

    cell_types = sorted(sub_meta["cell_line"].unique().tolist())
    # Plate-matched DMSO baselines per (cell_line, container_id) with fallback to cell_line DMSO mean
    ct_dmso_mean: Dict[str, np.ndarray] = {}
    plate_dmso_mean: Dict[tuple, np.ndarray] = {}
    for ct in cell_types:
        m_dmso = (sub_meta["cell_line"] == ct) & (sub_meta["sample_type"] == "Ginkgo Neg Control - DMSO")
        ct_dmso_mean[ct] = log_expr[m_dmso.to_numpy()].mean(axis=0)
        for cid, grp in sub_meta[m_dmso].groupby("container_id"):
            plate_dmso_mean[(ct, cid)] = log_expr[grp.index.to_numpy()].mean(axis=0)

    # Compute per-well DMSO-subtracted LFCs for all non-DMSO 900 nM wells
    trt_meta = sub_meta[sub_meta["sample_type"] != "Ginkgo Neg Control - DMSO"].copy()
    compounds = sorted(trt_meta["compound"].unique().tolist())
    smiles_map = fetch_smiles_pubchem(compounds, smiles_cache_path)
    valid_compounds = [c for c in compounds if smiles_map.get(c, "")]
    print(f"GDPx2 compounds with valid SMILES: {len(valid_compounds)} / {len(compounds)}")

    # Aggregate 4 replicates per (cell_line, compound) and compute exact 3->1 replicate noise ceiling!
    # Also select top 3,000 responsive genes by RMS LFC across all conditions
    raw_mean_lfcs = []
    sample_keys, sample_cts, sample_drugs, sample_r12_norms = [], [], [], []
    rep_tensors: Dict[str, List[np.ndarray]] = {ct: [] for ct in cell_types}
    rep_drugs: Dict[str, List[str]] = {ct: [] for ct in cell_types}

    for ct in cell_types:
        for dr in valid_compounds:
            grp = trt_meta[(trt_meta["cell_line"] == ct) & (trt_meta["compound"] == dr)]
            if len(grp) < 2:
                continue
            well_lfcs = []
            for idx_row, row in grp.iterrows():
                base = plate_dmso_mean.get((ct, row["container_id"]), ct_dmso_mean[ct])
                well_lfcs.append(log_expr[idx_row] - base)
            well_arr = np.stack(well_lfcs, axis=0)  # (R, G_all)
            raw_mean_lfcs.append(well_arr.mean(axis=0))
            sample_keys.append(f"{ct}__{dr}")
            sample_cts.append(ct)
            sample_drugs.append(dr)
            # Activity norm strictly from first 2 replicates (unbiased selection!)
            sample_r12_norms.append(float(np.linalg.norm(well_arr[:2].mean(axis=0))))
            if well_arr.shape[0] >= 4:
                rep_tensors[ct].append(well_arr[:4])
                rep_drugs[ct].append(dr)

    lfc_full = np.stack(raw_mean_lfcs, axis=0).astype(np.float32)  # (N_cond, G_all)
    rms = np.sqrt(np.mean(lfc_full ** 2, axis=0))
    top3k_idx = np.sort(np.argsort(rms)[::-1][:3000])
    top3k_genes = [common_genes[i] for i in top3k_idx]
    lfc_3k = lfc_full[:, top3k_idx]

    # Compute exact 3->1 Leave-One-Replicate-Out Noise Ceiling in 3,000-gene space
    ceilings = {}
    for ct in cell_types:
        arr = np.stack(rep_tensors[ct], axis=1)[:, :, top3k_idx]  # (4, N_drugs, 3000)
        c_all = estimate_donor_noise_ceiling(arr, top_de_k=50)
        # Also top-quartile active drugs ranked strictly on reps 0,1
        r01_norm = np.linalg.norm(arr[:2].mean(axis=0), axis=1)
        q75 = np.quantile(r01_norm, 0.75)
        act_mask = r01_norm >= q75
        c_act = estimate_donor_noise_ceiling(arr[:, act_mask, :], top_de_k=50)
        ceilings[ct] = {
            "n_compounds": int(arr.shape[1]),
            "lodo_all_3k": c_all.r_lodo_all,
            "lodo_top50": c_all.r_lodo_top50,
            "oracle_4rep_all": c_all.r_oracle_kdonor_all,
            "active_q4_n": int(act_mask.sum()),
            "active_q4_lodo_all_3k": c_act.r_lodo_all,
            "active_q4_lodo_top50": c_act.r_lodo_top50,
        }
        print(f"  {ct:36s}: all={c_all.r_lodo_all:.3f}, top50={c_all.r_lodo_top50:.3f} | active_Q4 top50={c_act.r_lodo_top50:.3f} (n={act_mask.sum()})")

    # Build 5-fold compound-disjoint CV splits
    rng = np.random.default_rng(42)
    perm = rng.permutation(valid_compounds).tolist()
    folds = {}
    for fi in range(5):
        te = sorted(perm[fi::5])
        tr = sorted(d for d in valid_compounds if d not in set(te))
        folds[f"fold_{fi}"] = {"calibration_pool": tr, "test_compounds": te}

    ctrl_expr_full = np.stack([ct_dmso_mean[ct] for ct in cell_types], axis=0).astype(np.float32)
    ctrl_expr_3k = ctrl_expr_full[:, top3k_idx]

    np.savez_compressed(
        out_dir / "gdpx2_lfc.npz",
        sample_keys=np.array(sample_keys, dtype=object),
        sample_cell_types=np.array(sample_cts, dtype=object),
        sample_compounds=np.array(sample_drugs, dtype=object),
        sample_r12_activity_norm=np.array(sample_r12_norms, dtype=np.float32),
        lfc_matrix=lfc_3k,
        gene_names=np.array(top3k_genes, dtype=object),
        all_gene_names=np.array(common_genes, dtype=object),
        cell_types=np.array(cell_types, dtype=object),
        ctrl_expr=ctrl_expr_3k,
        ctrl_expr_all_genes=ctrl_expr_full,
    )
    meta_out = {
        "dataset": "ginkgo-datapoints/GDPx2",
        "dose_nM": 900.0,
        "dose_uM": 0.9,
        "n_cell_types": len(cell_types),
        "cell_types": cell_types,
        "unique_compounds": valid_compounds,
        "compound_to_smiles": {c: smiles_map[c] for c in valid_compounds},
        "replicate_noise_ceiling": ceilings,
        "cv_folds": folds,
    }
    (out_dir / "splits_and_ceiling.json").write_text(json.dumps(meta_out, indent=2))
    print(f"Saved GDPx2 benchmark ({len(sample_keys)} conditions) to {out_dir}")


def build_gdpx1(vocab_genes: List[str], smiles_cache_path: Path) -> None:
    print("\n================ BUILDING GDPx1 (A549 CANCER POSITIVE CONTROL) ================")
    data_dir = Path("data/ginkgo/gdpx1")
    out_dir = Path("benchmarks/gdpx1_a549")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv", low_memory=False)
    id_col = "sample_id" if "sample_id" in meta.columns else "sequenced_id"
    meta["sequenced_id_str"] = meta[id_col].astype(str)

    # Filter to 1000 nM (1 uM) + DMSO negative controls
    keep_mask = (meta["sample_type"] == "Ginkgo Neg Control - DMSO") | (meta["compound_concentration"] == 1000.0)
    sub_meta = meta[keep_mask].copy().reset_index(drop=True)
    needed_cols = sub_meta["sequenced_id_str"].tolist() + ["gene_name"]

    tbl = pq.read_table(data_dir / "gene_counts.parquet", columns=needed_cols)
    df_counts = tbl.to_pandas()
    df_counts.index = df_counts.index.astype(str).str.upper()
    df_counts = df_counts[~df_counts.index.duplicated(keep="first")]

    common_genes = [g for g in vocab_genes if g in df_counts.index]
    print(f"GDPx1 matched CellGemma vocab genes: {len(common_genes)} / {len(vocab_genes)}")

    mat = df_counts.loc[common_genes, sub_meta["sequenced_id_str"].tolist()].to_numpy(dtype=np.float32).T
    log_expr = normalize_log1p_10k(mat)

    m_dmso = (sub_meta["sample_type"] == "Ginkgo Neg Control - DMSO").to_numpy()
    global_dmso = log_expr[m_dmso].mean(axis=0)
    plate_dmso = {}
    for cid, grp in sub_meta[m_dmso].groupby("container_id"):
        plate_dmso[cid] = log_expr[grp.index.to_numpy()].mean(axis=0)

    trt_meta = sub_meta[sub_meta["sample_type"] != "Ginkgo Neg Control - DMSO"].copy()
    compounds = sorted(trt_meta["compound"].unique().tolist())

    # Compute replicate-averaged LFCs and unbiased activity norm for all 1,263 compounds
    all_lfcs = []
    all_drugs = []
    all_r12_norms = []
    all_reps = []
    for dr, grp in trt_meta.groupby("compound"):
        if len(grp) < 4:
            continue
        well_lfcs = [log_expr[idx_row] - plate_dmso.get(row["container_id"], global_dmso) for idx_row, row in grp.iterrows()]
        w = np.stack(well_lfcs[:4], axis=0)
        all_lfcs.append(w.mean(axis=0))
        all_drugs.append(str(dr))
        all_r12_norms.append(float(np.linalg.norm(w[:2].mean(axis=0))))
        all_reps.append(w)

    lfc_all_drugs = np.stack(all_lfcs, axis=0).astype(np.float32)
    rms = np.sqrt(np.mean(lfc_all_drugs ** 2, axis=0))
    top3k_idx = np.sort(np.argsort(rms)[::-1][:3000])
    top3k_genes = [common_genes[i] for i in top3k_idx]

    # Replicate noise ceiling across ALL 1,263 compounds and top-150 active compounds
    rep_arr_3k = np.stack(all_reps, axis=1)[:, :, top3k_idx]  # (4, N_drugs, 3000)
    c_all = estimate_donor_noise_ceiling(rep_arr_3k, top_de_k=50)
    top150_idx = np.argsort(all_r12_norms)[::-1][:150]
    c_top150 = estimate_donor_noise_ceiling(rep_arr_3k[:, top150_idx, :], top_de_k=50)
    print(f"  GDPx1 A549 (all {len(all_drugs)} drugs): all={c_all.r_lodo_all:.3f}, top50={c_all.r_lodo_top50:.3f}")
    print(f"  GDPx1 A549 (top-150 active): all={c_top150.r_lodo_all:.3f}, top50={c_top150.r_lodo_top50:.3f}")

    # Select curated positive-control panel: ALL 38 Tahoe-overlap drugs + top-120 most active A549 drugs
    import glob, os, pickle, re
    vd_paths = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--ST-SE-Tahoe/**/var_dims.pkl"), recursive=True)
    vd = pickle.load(open(vd_paths[0], "rb"))
    tahoe_set = {re.search(r"\('([^']+)'", k).group(1).lower().strip() for k in vd["pert_names"] if isinstance(k, str) and k.startswith("[(") and re.search(r"\('([^']+)'", k)}
    tahoe_ov_drugs = [d for d in all_drugs if d.lower().strip() in tahoe_set]
    top120_drugs = [all_drugs[i] for i in np.argsort(all_r12_norms)[::-1][:120]]
    panel_drugs = sorted(set(tahoe_ov_drugs) | set(top120_drugs))
    print(f"  GDPx1 curated panel: {len(panel_drugs)} drugs ({len(tahoe_ov_drugs)} Tahoe-100M overlap + top-120 active)")

    smiles_map = fetch_smiles_pubchem(panel_drugs, smiles_cache_path)
    valid_panel = [d for d in panel_drugs if smiles_map.get(d, "")]
    drug_to_i = {d: i for i, d in enumerate(all_drugs)}
    keep_i = [drug_to_i[d] for d in valid_panel]

    c_panel = estimate_donor_noise_ceiling(rep_arr_3k[:, keep_i, :], top_de_k=50)
    print(f"  GDPx1 valid-SMILES panel (n={len(valid_panel)}): all={c_panel.r_lodo_all:.3f}, top50={c_panel.r_lodo_top50:.3f}")

    np.savez_compressed(
        out_dir / "gdpx1_a549_lfc.npz",
        sample_keys=np.array([f"A549__{d}" for d in valid_panel], dtype=object),
        sample_cell_types=np.array(["A549"] * len(valid_panel), dtype=object),
        sample_compounds=np.array(valid_panel, dtype=object),
        sample_r12_activity_norm=np.array([all_r12_norms[i] for i in keep_i], dtype=np.float32),
        lfc_matrix=lfc_all_drugs[keep_i][:, top3k_idx],
        gene_names=np.array(top3k_genes, dtype=object),
        all_gene_names=np.array(common_genes, dtype=object),
        cell_types=np.array(["A549"], dtype=object),
        ctrl_expr=global_dmso[None, top3k_idx].astype(np.float32),
        ctrl_expr_all_genes=global_dmso[None, :].astype(np.float32),
    )
    meta_out = {
        "dataset": "ginkgo-datapoints/GDPx1",
        "cell_line": "A549",
        "dose_nM": 1000.0,
        "dose_uM": 1.0,
        "n_total_compounds": len(all_drugs),
        "unique_compounds": valid_panel,
        "tahoe_overlap_compounds": [d for d in tahoe_ov_drugs if d in set(valid_panel)],
        "compound_to_smiles": {c: smiles_map[c] for c in valid_panel},
        "replicate_noise_ceiling": {
            "all_1263": {"lodo_all_3k": c_all.r_lodo_all, "lodo_top50": c_all.r_lodo_top50},
            "top150_active": {"lodo_all_3k": c_top150.r_lodo_all, "lodo_top50": c_top150.r_lodo_top50},
            "curated_panel": {"n": len(valid_panel), "lodo_all_3k": c_panel.r_lodo_all, "lodo_top50": c_panel.r_lodo_top50},
        },
    }
    (out_dir / "splits_and_ceiling.json").write_text(json.dumps(meta_out, indent=2))
    print(f"Saved GDPx1 A549 positive-control benchmark ({len(valid_panel)} compounds) to {out_dir}")


def main() -> None:
    # Load CellGemma gene vocabulary from OP3 curated benchmark (all 18,494 matched HGNC genes)
    op3 = np.load("benchmarks/op3_pbmc/op3_pseudobulk_lfc.npz", allow_pickle=True)
    # Check if all_gene_names exists, else use gene_names or fetch from CellGemma tokenizer
    if "all_gene_names" in op3:
        vocab_genes = [str(g) for g in op3["all_gene_names"]]
    else:
        # Load full CellGemma protein-coding gene list from OP3 DMSO baseline h5ad
        import anndata as ad
        ad_dmso = ad.read_h5ad("benchmarks/op3_pbmc/op3_dmso_baseline.h5ad")
        vocab_genes = sorted(set(str(g).upper() for g in ad_dmso.var_names))
    print(f"Reference uppercase gene vocabulary: {len(vocab_genes)} genes")
    smiles_cache = Path("data/ginkgo/smiles_cache.json")
    build_gdpx2(vocab_genes, smiles_cache)
    build_gdpx1(vocab_genes, smiles_cache)


if __name__ == "__main__":
    main()
