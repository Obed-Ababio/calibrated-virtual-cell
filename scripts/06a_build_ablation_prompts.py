"""Build Exact Full-Transcriptome Prompt Ablation Bundle on Active OP3 Myeloid & CD4+ T Drugs.

Constructs 5 rigorous prompt/preprocessing ablations across all top-quartile active compounds
in high-signal primary human `Myeloid cells` and `T cells CD4+` (using the full ~18.5k protein-coding
gene universe from `data/op3_raw/pseudobulk.h5ad`, identical to `01_prepare_op3_benchmark.py`):

  1. `tahoe_matched`: `Mean Global prediction:` uses `decoders/tahoe/mean_delta_global.json`
  2. `sciplex_matched`: `Mean Global prediction:` uses `decoders/sciplex/mean_delta_global.json`
  3. `op3_fold_mean_global`: `Mean Global prediction:` uses the true empirical OP3 calibration-fold
     mean LFC (strictly out-of-fold, zero test-compound leakage!)
  4. `clean_source_no_mt_rp`: Strips mitochondrial (`MT-*`) and ribosomal (`RP[SL]*`/`MRP[SL]*`)
     housekeeping genes from `Source:` and `Mean Global prediction:` before top-1000 ranking
  5. `high_dose_10uM`: Sets `Concentration: 10 uM` (L1000 / high-dose SciPlex regime) with `tahoe`
     `mean_delta_global.json`
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import sys
from typing import Dict, Tuple

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    build_cellgemma_prompt,
    build_drug_perturbation_text,
)

HK_RE = re.compile(r"^(?:MT-|MRPL|MRPS|RPL|RPS)", re.IGNORECASE)


def main() -> None:
    raw_dir = Path("data/op3_raw")
    meta_dir = Path("data/cellgemma_meta")
    bench_dir = Path("benchmarks/op3_pbmc")

    adata = ad.read_h5ad(raw_dir / "pseudobulk.h5ad")
    with open(meta_dir / "controls_sample.json", encoding="utf-8") as f:
        cg_genes_set = {g.upper() for g in json.load(f)["tahoe"]["genes"]}
    with open(meta_dir / "tokenizer.json", encoding="utf-8") as f:
        tok_vocab = json.load(f)["model"]["vocab"]

    var_upper = [str(g).upper() for g in adata.var_names]
    keep_var_idx = [i for i, g in enumerate(var_upper) if g in cg_genes_set and g in tok_vocab]
    full_genes = [var_upper[i] for i in keep_var_idx]
    non_hk_mask = np.array([not bool(HK_RE.match(g)) for g in full_genes], dtype=bool)

    raw_x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    counts = raw_x[:, keep_var_idx].astype(np.float32)
    expr = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)

    obs = adata.obs.reset_index(drop=True)
    neg_mask = obs["sm_name"].astype(str).str.lower().str.contains("dimethyl sulfoxide|^dmso$")
    target_cts = ["Myeloid cells", "T cells CD4+"]
    donors = sorted(obs["donor_id"].astype(str).unique())

    ct_ctrl_full: Dict[str, np.ndarray] = {}
    ct_donor_ctrl_full: Dict[Tuple[str, str], np.ndarray] = {}
    for ct in target_cts:
        ct_neg = (obs["cell_type"] == ct).to_numpy() & neg_mask.to_numpy()
        ct_ctrl_full[ct] = expr[ct_neg].mean(axis=0)
        for d in donors:
            d_neg = ct_neg & (obs["donor_id"] == d).to_numpy()
            ct_donor_ctrl_full[(ct, d)] = expr[d_neg].mean(axis=0) if d_neg.sum() > 0 else ct_ctrl_full[ct]

    # Full-gene per-(ct, drug) 3-donor mean LFC for out-of-fold empirical OP3 mean_delta_global
    treat_obs = obs[(~neg_mask) & (obs["cell_type"].isin(target_cts))].copy()
    donor_lfc: Dict[Tuple[str, str, str], np.ndarray] = {}
    for (ct, drug, d), grp in treat_obs.groupby(["cell_type", "sm_name", "donor_id"], observed=True):
        donor_lfc[(str(ct), str(drug), str(d))] = expr[grp.index.to_numpy()].mean(axis=0) - ct_donor_ctrl_full[(str(ct), str(d))]

    ct_drug_lfc_full: Dict[Tuple[str, str], np.ndarray] = {}
    for (ct, drug), _ in treat_obs.groupby(["cell_type", "sm_name"], observed=True):
        ct_s, dr_s = str(ct), str(drug)
        vecs = [donor_lfc[(ct_s, dr_s, d)] for d in donors if (ct_s, dr_s, d) in donor_lfc]
        if vecs:
            ct_drug_lfc_full[(ct_s, dr_s)] = np.mean(vecs, axis=0)

    tahoe_md = {k.upper(): float(v) for k, v in json.loads((meta_dir / "decoders/tahoe/mean_delta_global.json").read_text()).items()}
    sciplex_md = {k.upper(): float(v) for k, v in json.loads((meta_dir / "decoders/sciplex/mean_delta_global.json").read_text()).items()}
    tahoe_vec = np.array([tahoe_md.get(g, 0.0) for g in full_genes], dtype=np.float32)
    sciplex_vec = np.array([sciplex_md.get(g, 0.0) for g in full_genes], dtype=np.float32)

    bench_npz = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())
    sample_keys = [str(s) for s in bench_npz["sample_keys"]]
    sample_cts = [str(s) for s in bench_npz["sample_cell_types"]]
    sample_drugs = [str(s) for s in bench_npz["sample_compounds"]]
    sample_smiles = [str(s) for s in bench_npz["sample_smiles"]]
    sample_doses = [float(x) for x in bench_npz["sample_doses"]]
    d12_norm = bench_npz["sample_d12_activity_norm"].astype(np.float32)

    # Map each compound to its test fold so op3_fold_mean_global uses strictly calibration_pool!
    comp_to_cal_pool: Dict[str, list] = {}
    for _, fspec in splits["cv_folds"].items():
        for td in fspec["test_compounds"]:
            comp_to_cal_pool[td] = fspec["calibration_pool"]

    records = []
    for ct in target_cts:
        ct_idxs = [i for i, c in enumerate(sample_cts) if c == ct]
        norms = d12_norm[ct_idxs]
        q75 = float(np.quantile(norms[~np.isnan(norms)], 0.75))
        active_idxs = [i for i in ct_idxs if d12_norm[i] >= q75]

        ctrl_vec = ct_ctrl_full[ct]
        for i in active_idxs:
            skey = sample_keys[i]
            drug = sample_drugs[i]
            smi = sample_smiles[i]
            dose = sample_doses[i]

            cal_drugs = comp_to_cal_pool[drug]
            oof_vecs = [ct_drug_lfc_full[(ct, cd)] for cd in cal_drugs if (ct, cd) in ct_drug_lfc_full]
            oof_op3_vec = np.mean(oof_vecs, axis=0).astype(np.float32)

            pert_std = build_drug_perturbation_text(drug, smi, dose)
            pert_10uM = build_drug_perturbation_text(drug, smi, 10.0)

            variants = [
                ("tahoe_matched", pert_std, full_genes, ctrl_vec, np.maximum(0.0, ctrl_vec + tahoe_vec)),
                ("sciplex_matched", pert_std, full_genes, ctrl_vec, np.maximum(0.0, ctrl_vec + sciplex_vec)),
                ("op3_fold_mean_global", pert_std, full_genes, ctrl_vec, np.maximum(0.0, ctrl_vec + oof_op3_vec)),
                (
                    "clean_source_no_mt_rp",
                    pert_std,
                    [g for g, ok in zip(full_genes, non_hk_mask) if ok],
                    ctrl_vec[non_hk_mask],
                    np.maximum(0.0, (ctrl_vec + oof_op3_vec)[non_hk_mask]),
                ),
                ("high_dose_10uM", pert_10uM, full_genes, ctrl_vec, np.maximum(0.0, ctrl_vec + tahoe_vec)),
            ]

            for vname, ptxt, g_list, c_v, b_v in variants:
                records.append({
                    "ablation_id": f"{vname}__{skey}",
                    "variant": vname,
                    "sample_key": skey,
                    "cell_type": ct,
                    "compound": drug,
                    "dose_uM": 10.0 if vname == "high_dose_10uM" else dose,
                    "wrapped_prompt": build_cellgemma_prompt(ptxt, g_list, c_v, b_v, top_k=1000),
                })

    out_file = bench_dir / "prompts_ablation_active.jsonl.gz"
    with gzip.open(out_file, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} prompt-ablation records across {len(records)//5} active conditions to {out_file} ({out_file.stat().st_size/1024:.1f} KB).")


if __name__ == "__main__":
    main()
