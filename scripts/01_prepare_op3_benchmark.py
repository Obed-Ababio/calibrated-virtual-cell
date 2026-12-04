"""Build Clean-DMSO Primary Human PBMC Benchmark & Donor Noise-Ceiling Audit (OP3 / GSE279945).

Fixes positive-control baseline contamination (`Dimethyl Sulfoxide` only, excluding
`Belinostat` and `Dabrafenib` plate positive controls) and computes:
  1. Exact Leave-One-Donor-Out (2-vs-1) and 3-Donor Spearman-Brown Noise Ceilings per cell type
     and per held-out compound activity quartile.
  2. Strict cross-donor Transcriptional Cliff reproducibility audit across Morgan Tanimoto
     thresholds (0.40 to 0.70) and L1000/LINCS compound overlap audit.
  3. 5-fold compound cross-validation splits supporting k in {8, 16, 32, 64} calibration drugs
     plus exact Gemma-4 turn-wrapped prompts (`prompts_op3.jsonl.gz`) for RTX 3080 Ti extraction.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    build_cellgemma_prompt,
    build_drug_perturbation_text,
)
from src.splits.scaffold_cliffs import (
    compute_chemical_fingerprints,
    tanimoto_similarity_matrix,
)


def row_corr(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float((ac @ bc) / den) if den > 1e-8 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean-DMSO OP3 benchmark & noise ceiling.")
    parser.add_argument("--raw_dir", default="data/op3_raw")
    parser.add_argument("--cellgemma_meta_dir", default="data/cellgemma_meta")
    parser.add_argument("--out_dir", default="benchmarks/op3_pbmc")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--top_hvg_eval", type=int, default=3000)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    meta_dir = Path(args.cellgemma_meta_dir)
    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading OP3 pseudobulk.h5ad and CellGemma protein-coding vocabulary...")
    adata = ad.read_h5ad(raw_dir / "pseudobulk.h5ad")
    moa_df = pd.read_csv(raw_dir / "moa_annotations.csv")

    with open(meta_dir / "controls_sample.json", encoding="utf-8") as f:
        cg_genes_set = {g.upper() for g in json.load(f)["tahoe"]["genes"]}
    with open(meta_dir / "tokenizer.json", encoding="utf-8") as f:
        tok_vocab = json.load(f)["model"]["vocab"]

    var_upper = [str(g).upper() for g in adata.var_names]
    keep_var_idx = [i for i, g in enumerate(var_upper) if g in cg_genes_set and g in tok_vocab]
    full_genes = [var_upper[i] for i in keep_var_idx]
    print(f"Matched {len(full_genes)} single-token human protein-coding genes.")

    raw_x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    counts = raw_x[:, keep_var_idx].astype(np.float32)
    expr = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)

    obs = adata.obs.reset_index(drop=True)
    # CRITICAL FIX: Use ONLY inert Dimethyl Sulfoxide as negative control baseline!
    # Exclude positive plate controls (Belinostat, Dabrafenib) from baseline subtraction.
    neg_mask = obs["sm_name"].astype(str).str.lower().str.contains("dimethyl sulfoxide|^dmso$")
    assert int(neg_mask.sum()) > 0, "Failed to match Dimethyl Sulfoxide negative control wells!"
    print(f"Matched {int(neg_mask.sum())} true Dimethyl Sulfoxide negative control pseudobulks.")

    cell_types = sorted(obs["cell_type"].astype(str).unique())
    donors = sorted(obs["donor_id"].astype(str).unique())

    ct_donor_ctrl_full: Dict[Tuple[str, str], np.ndarray] = {}
    ct_ctrl_full: Dict[str, np.ndarray] = {}
    for ct in cell_types:
        ct_neg = (obs["cell_type"] == ct).to_numpy() & neg_mask.to_numpy()
        ct_ctrl_full[ct] = expr[ct_neg].mean(axis=0)
        for d in donors:
            d_neg = ct_neg & (obs["donor_id"] == d).to_numpy()
            ct_donor_ctrl_full[(ct, d)] = expr[d_neg].mean(axis=0) if d_neg.sum() > 0 else ct_ctrl_full[ct]

    print("[2/6] Building clean donor-matched DMSO LFCs (per-donor & 3-donor mean)...")
    treat_obs = obs[~neg_mask].copy()
    moa_lookup = dict(zip(moa_df["sm_name"].astype(str), moa_df["moa"].fillna("unknown").astype(str)))

    sample_keys: List[str] = []
    sample_cts: List[str] = []
    sample_drugs: List[str] = []
    sample_smiles: List[str] = []
    sample_doses: List[float] = []
    sample_moas: List[str] = []
    full_lfc_rows: List[np.ndarray] = []

    # Also keep per-donor LFC vectors to compute exact biological noise ceilings
    donor_lfc_full: Dict[Tuple[str, str, str], np.ndarray] = {}
    for (ct, drug, d), grp in treat_obs.groupby(["cell_type", "sm_name", "donor_id"], observed=True):
        rows = grp.index.to_numpy()
        donor_lfc_full[(str(ct), str(drug), str(d))] = (
            expr[rows].mean(axis=0) - ct_donor_ctrl_full[(str(ct), str(d))]
        )

    for (ct, drug), grp in treat_obs.groupby(["cell_type", "sm_name"], observed=True):
        ct_str, drug_str = str(ct), str(drug)
        smi = str(grp["SMILES"].iloc[0])
        if not smi or smi.lower() == "nan":
            continue
        dose = float(grp["dose_uM"].iloc[0])
        d_vecs = [donor_lfc_full[(ct_str, drug_str, d)] for d in donors if (ct_str, drug_str, d) in donor_lfc_full]
        mean_lfc = np.mean(d_vecs, axis=0)

        sample_keys.append(f"{ct_str}__{drug_str}")
        sample_cts.append(ct_str)
        sample_drugs.append(drug_str)
        sample_smiles.append(smi)
        sample_doses.append(dose)
        sample_moas.append(moa_lookup.get(drug_str, "unknown"))
        full_lfc_rows.append(mean_lfc)

    full_lfc_mat = np.asarray(full_lfc_rows, dtype=np.float32)
    gene_rms = np.sqrt(np.mean(full_lfc_mat ** 2, axis=0))
    eval_gene_idx = np.argsort(gene_rms)[::-1][: min(args.top_hvg_eval, len(full_genes))]
    eval_gene_idx.sort()
    eval_genes = [full_genes[i] for i in eval_gene_idx]
    eval_lfc_mat = full_lfc_mat[:, eval_gene_idx]

    print("[3/6] Auditing Donor-to-Donor Noise Ceilings, L1000 Overlap & Cliff Reproducibility...")
    donor_lfc_eval = {k: v[eval_gene_idx] for k, v in donor_lfc_full.items()}
    ceiling_by_cell_type = {}
    sample_2v1_all = np.full(len(sample_keys), np.nan, dtype=np.float32)
    sample_2v1_top50 = np.full(len(sample_keys), np.nan, dtype=np.float32)
    sample_d12_norm = np.full(len(sample_keys), np.nan, dtype=np.float32)
    key_to_idx = {k: i for i, k in enumerate(sample_keys)}

    for ct in cell_types:
        drugs_3 = sorted({
            dr for (c, dr, _) in donor_lfc_eval.keys()
            if c == ct and all((ct, dr, d) in donor_lfc_eval for d in donors)
        })
        d_means = {
            d: np.mean([donor_lfc_eval[(ct, dr, d)] for dr in drugs_3], axis=0)
            for d in donors
        }
        r11_all, r21_all, r11_top50, r21_top50 = [], [], [], []
        for dr in drugs_3:
            res = {d: donor_lfc_eval[(ct, dr, d)] - d_means[d] for d in donors}
            r11 = float(np.mean([
                row_corr(res[donors[0]], res[donors[1]]),
                row_corr(res[donors[0]], res[donors[2]]),
                row_corr(res[donors[1]], res[donors[2]]),
            ]))
            lodo_a, lodo_t50 = [], []
            for hi in range(3):
                d_te = donors[hi]
                d_tr = [donors[j] for j in range(3) if j != hi]
                pred2 = 0.5 * (res[d_tr[0]] + res[d_tr[1]])
                lodo_a.append(row_corr(pred2, res[d_te]))
                top_idx = np.argsort(np.abs(res[d_te]))[::-1][:50]
                lodo_t50.append(row_corr(pred2[top_idx], res[d_te][top_idx]))
                r11_top50.append(row_corr(res[d_tr[0]][top_idx], res[d_te][top_idx]))
            r21 = float(np.mean(lodo_a))
            t21 = float(np.mean(lodo_t50))
            r11_all.append(r11)
            r21_all.append(r21)
            r21_top50.append(t21)

            s_idx = key_to_idx.get(f"{ct}__{dr}")
            if s_idx is not None:
                sample_2v1_all[s_idx] = r21
                sample_2v1_top50[s_idx] = t21
                sample_d12_norm[s_idx] = float(np.linalg.norm(0.5 * (res[donors[0]] + res[donors[1]])))

        mr11 = float(np.mean(r11_all))
        mt11 = float(np.mean(r11_top50))
        ceiling_by_cell_type[ct] = {
            "n_3donor_compounds": len(drugs_3),
            "donor_1v1_pearson_delta_all": round(mr11, 4),
            "donor_2v1_pearson_delta_all": round(float(np.mean(r21_all)), 4),
            "oracle_vs_3donor_ceiling_all": round(float(np.sqrt(3 * max(mr11, 0) / (1 + 2 * max(mr11, 0)))), 4),
            "donor_2v1_pearson_delta_top50": round(float(np.mean(r21_top50)), 4),
            "oracle_vs_3donor_ceiling_top50": round(float(np.sqrt(3 * max(mt11, 0) / (1 + 2 * max(mt11, 0)))), 4),
        }

    # Strict chemical cliff reproducibility audit + L1000 overlap
    compound_to_smiles = dict(zip(sample_drugs, sample_smiles))
    unique_compounds = sorted(compound_to_smiles.keys())
    fps = compute_chemical_fingerprints([compound_to_smiles[d] for d in unique_compounds], n_bits=2048)
    sim_mat = tanimoto_similarity_matrix(fps)
    np.fill_diagonal(sim_mat, 0.0)

    cliff_audit = {}
    for tau in (0.70, 0.65, 0.60, 0.50, 0.40):
        n_chem_pairs = int((sim_mat >= tau).sum() // 2)
        repro_cliffs = 0
        repro_concordant = 0
        both_active = 0
        for i in range(len(unique_compounds)):
            for j in range(i + 1, len(unique_compounds)):
                if sim_mat[i, j] >= tau:
                    da, db = unique_compounds[i], unique_compounds[j]
                    for ct in cell_types:
                        if all((ct, dr, d) in donor_lfc_eval for dr in (da, db) for d in donors):
                            d12_a = 0.5 * (donor_lfc_eval[(ct, da, donors[0])] + donor_lfc_eval[(ct, da, donors[1])])
                            d12_b = 0.5 * (donor_lfc_eval[(ct, db, donors[0])] + donor_lfc_eval[(ct, db, donors[1])])
                            d3_a = donor_lfc_eval[(ct, da, donors[2])]
                            d3_b = donor_lfc_eval[(ct, db, donors[2])]
                            if row_corr(d12_a, d3_a) > 0.25 and row_corr(d12_b, d3_b) > 0.25:
                                both_active += 1
                                if row_corr(d12_a, d12_b) < 0.15 and row_corr(d3_a, d3_b) < 0.15:
                                    repro_cliffs += 1
                                elif row_corr(d12_a, d12_b) >= 0.40 and row_corr(d3_a, d3_b) >= 0.40:
                                    repro_concordant += 1
        cliff_audit[f"tanimoto_ge_{tau:.2f}"] = {
            "unique_compound_pairs": n_chem_pairs,
            "both_reproducibly_active_pair_celltypes": both_active,
            "reproducible_concordant_pairs": repro_concordant,
            "reproducible_cliff_pairs": repro_cliffs,
        }

    has_lincs = moa_df["sm_lincs_id"].notna() & (~moa_df["sm_lincs_id"].astype(str).isin(["nan", "None", ""]))
    has_brd = moa_df["pert_id"].notna() & (~moa_df["pert_id"].astype(str).isin(["nan", "None", ""]))

    audit_report = {
        "dataset": "OP3_GSE279945_Primary_Human_PBMC_CleanDMSO",
        "negative_control_wells_used": "Dimethyl Sulfoxide ONLY (Belinostat & Dabrafenib excluded from baseline)",
        "l1000_compound_overlap": {
            "total_annotated_compounds": int(len(moa_df)),
            "with_lincs_id": int(has_lincs.sum()),
            "pct_lincs_id": round(100.0 * float(has_lincs.mean()), 2),
            "with_broad_brd_id": int(has_brd.sum()),
            "pct_broad_brd_id": round(100.0 * float(has_brd.mean()), 2),
        },
        "donor_noise_ceiling_by_cell_type": ceiling_by_cell_type,
        "strict_cliff_reproducibility_audit": cliff_audit,
    }
    (res_dir / "summary_op3_noise_and_cliff_audit.json").write_text(json.dumps(audit_report, indent=2))

    print("[4/6] Creating deterministic 5-fold compound splits (supports k = 8, 16, 32, 64)...")
    rng = np.random.default_rng(20261203)
    perm = rng.permutation(len(unique_compounds))
    folds: Dict[str, Dict[str, List[str]]] = {}
    fold_indices = np.array_split(perm, args.n_folds)
    for fi, te_idx in enumerate(fold_indices):
        te_set = {unique_compounds[idx] for idx in te_idx}
        tr_pool = [d for d in unique_compounds if d not in te_set]
        folds[f"fold_{fi}"] = {
            "calibration_pool": sorted(tr_pool),
            "test_compounds": sorted(te_set),
        }

    print("[5/6] Building exact Gemma-4 turn-wrapped prompts (`prompts_op3.jsonl.gz`)...")
    with open(meta_dir / "decoders/parse/mean_delta_global.json", encoding="utf-8") as f:
        parse_mean_delta = {k.upper(): float(v) for k, v in json.load(f).items()}
    parse_vec_full = np.array([parse_mean_delta.get(g, 0.0) for g in full_genes], dtype=np.float32)

    prompts_path = out_dir / "prompts_op3.jsonl.gz"
    with gzip.open(prompts_path, "wt", encoding="utf-8") as gz:
        for i, key in enumerate(sample_keys):
            ct = sample_cts[i]
            ctrl_vec = ct_ctrl_full[ct]
            base_vec = np.maximum(0.0, ctrl_vec + parse_vec_full)
            pert_txt = build_drug_perturbation_text(
                drug_name=sample_drugs[i],
                smiles=sample_smiles[i],
                concentration_um=sample_doses[i],
            )
            wrapped = build_cellgemma_prompt(
                perturbation_text=pert_txt,
                genes=full_genes,
                ctrl_expr=ctrl_vec,
                mean_global_baseline_expr=base_vec,
                top_k=1000,
            )
            rec = {
                "sample_key": key,
                "cell_type": ct,
                "compound": sample_drugs[i],
                "smiles": sample_smiles[i],
                "dose_uM": sample_doses[i],
                "moa": sample_moas[i],
                "wrapped_prompt": wrapped,
            }
            gz.write(json.dumps(rec) + "\n")

    print("[6/6] Saving clean benchmark bundle...")
    (out_dir / "genes.json").write_text(json.dumps(eval_genes, indent=2))
    splits_payload = {
        "dataset": "OP3_GSE279945_Primary_Human_PBMC_CleanDMSO",
        "num_conditions": len(sample_keys),
        "num_unique_compounds": len(unique_compounds),
        "num_eval_genes": len(eval_genes),
        "cell_types": cell_types,
        "unique_compounds": unique_compounds,
        "compound_to_smiles": compound_to_smiles,
        "compound_to_moa": moa_lookup,
        "cv_folds": folds,
        "donor_noise_ceiling_by_cell_type": ceiling_by_cell_type,
    }
    # Replace old splits_and_cliffs.json cleanly
    old_splits = out_dir / "splits_and_cliffs.json"
    if old_splits.exists():
        old_splits.unlink()
    (out_dir / "splits_and_ceiling.json").write_text(json.dumps(splits_payload, indent=2))

    ctrl_eval = np.asarray([ct_ctrl_full[ct][eval_gene_idx] for ct in cell_types], dtype=np.float16)
    base_eval = np.asarray(
        [np.maximum(0.0, ct_ctrl_full[ct] + parse_vec_full)[eval_gene_idx] for ct in cell_types],
        dtype=np.float16,
    )
    np.savez_compressed(
        out_dir / "op3_pseudobulk_lfc.npz",
        sample_keys=np.array(sample_keys, dtype=object),
        sample_cell_types=np.array(sample_cts, dtype=object),
        sample_compounds=np.array(sample_drugs, dtype=object),
        sample_smiles=np.array(sample_smiles, dtype=object),
        sample_doses=np.array(sample_doses, dtype=np.float32),
        lfc_matrix=eval_lfc_mat.astype(np.float16),
        sample_donor_2v1_all=sample_2v1_all,
        sample_donor_2v1_top50=sample_2v1_top50,
        sample_d12_activity_norm=sample_d12_norm,
        cell_types=np.array(cell_types, dtype=object),
        ctrl_expr=ctrl_eval,
        mean_baseline_expr=base_eval,
    )
    print("Clean-DMSO OP3 benchmark bundle and noise-ceiling audit saved successfully.")


if __name__ == "__main__":
    main()
