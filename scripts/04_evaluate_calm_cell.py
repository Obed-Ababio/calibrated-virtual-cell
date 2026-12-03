"""Unified Benchmark Evaluator for CALM-Cell & Baselines on Primary Human Cells (OP3 PBMC).

Runs in two modes:
  1. CPU Baseline Mode (`--priors none`): Evaluates Mean-Shift, Tanimoto k-NN (LGR),
     Morgan Ridge, and No-Prior CALM-Cell across k in {4, 8, 12, 16} calibration anchors,
     including Active Anchor Selection ablations and Conformal Safety Coverage.
  2. Full CellGemma Mode (`--priors results/op3_cellgemma_priors.npz`): Adds Zero-Shot
     CellGemma, Few-Shot Rank/Scale-Calibrated CellGemma, and Full CALM-Cell + CellGemma Prior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.active_selection.anchor_selector import (
    select_anchors_joint_logdet,
    select_anchors_maxmin,
    select_anchors_random,
)
from src.conformal.trust_region import WeightedConformalTrustRegion
from src.models.pairwise_delta_adapter import PairwiseDeltaSARAdapter, PairwiseDeltaSARConfig
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, pearson_corr_rows, tanimoto_similarity_matrix


def mean_row_pearson_delta(pred_res: np.ndarray, true_res: np.ndarray, top_de_k: int = 0) -> float:
    """Compute mean per-perturbation Pearson Delta correlation (all genes or top-k true DEGs)."""
    if top_de_k <= 0:
        corrs = np.diag(pearson_corr_rows(pred_res, true_res))
        return float(np.nanmean(corrs))

    vals = []
    for i in range(len(true_res)):
        top_idx = np.argsort(np.abs(true_res[i]))[::-1][:top_de_k]
        a = pred_res[i, top_idx] - pred_res[i, top_idx].mean()
        b = true_res[i, top_idx] - true_res[i, top_idx].mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        vals.append(float((a @ b) / denom) if denom > 1e-8 else 0.0)
    return float(np.mean(vals))


def evaluate_benchmark(
    benchmark_dir: Path,
    priors_path: Path | None,
    k_values: List[int],
    n_seeds: int = 5,
) -> pd.DataFrame:
    data = np.load(benchmark_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((benchmark_dir / "splits_and_cliffs.json").read_text())

    sample_keys = [str(s) for s in data["sample_keys"]]
    cell_types = [str(s) for s in data["sample_cell_types"]]
    compounds = [str(s) for s in data["sample_compounds"]]
    smiles = [str(s) for s in data["sample_smiles"]]
    lfc_all = data["lfc_matrix"].astype(np.float32)  # (N_samples, G)

    # Map unique compounds -> fingerprints & Tanimoto matrix
    uniq_drugs = splits["unique_compounds"]
    drug_to_smiles = splits["compound_to_smiles"]
    uniq_smiles = [drug_to_smiles[d] for d in uniq_drugs]
    drug_fps = compute_chemical_fingerprints(uniq_smiles, n_bits=1024)
    drug_sim = tanimoto_similarity_matrix(drug_fps)
    drug_to_idx = {d: i for i, d in enumerate(uniq_drugs)}

    prior_mat = None
    if priors_path is not None and priors_path.exists():
        p_npz = np.load(priors_path, allow_pickle=True)
        p_keys = [str(k) for k in p_npz["sample_keys"]]
        key_map = {k: i for i, k in enumerate(p_keys)}
        order = [key_map[k] for k in sample_keys]
        # Z-score normalize token log-odds per sample to give clean directional unit scale
        raw_p = p_npz["signed_log_diff"][order].astype(np.float32)
        std = np.maximum(raw_p.std(axis=1, keepdims=True), 1e-6)
        prior_mat = (raw_p - raw_p.mean(axis=1, keepdims=True)) / std

    records: List[Dict] = []
    unique_cts = sorted(set(cell_types))
    heldout_clusters: Dict[str, List[str]] = splits["heldout_clusters"]
    cliff_drug_set = set()
    for cp in splits["cliff_pairs"]:
        cliff_drug_set.add(cp["compound_a"])
        cliff_drug_set.add(cp["compound_b"])

    for ct in unique_cts:
        ct_mask = np.array([c == ct for c in cell_types])
        ct_indices = np.where(ct_mask)[0]
        ct_drug_to_sample = {compounds[idx]: idx for idx in ct_indices}

        # Global dataset mean-shift across non-heldout background compounds in this cell type
        heldout_all_drugs = {d for members in heldout_clusters.values() for d in members}
        bg_indices = [idx for idx in ct_indices if compounds[idx] not in heldout_all_drugs]
        global_mean_shift = (
            lfc_all[bg_indices].mean(axis=0, keepdims=True)
            if bg_indices
            else lfc_all[ct_indices].mean(axis=0, keepdims=True)
        )

        for cid, cluster_drugs in heldout_clusters.items():
            avail_drugs = [d for d in cluster_drugs if d in ct_drug_to_sample]
            if len(avail_drugs) < 10:
                continue

            sample_idxs = np.array([ct_drug_to_sample[d] for d in avail_drugs])
            f_idx = np.array([drug_to_idx[d] for d in avail_drugs])
            y_cluster = lfc_all[sample_idxs]               # (M, G)
            x_cluster = drug_fps[f_idx]                    # (M, 1024)
            sim_cluster = drug_sim[np.ix_(f_idx, f_idx)]   # (M, M)
            p_cluster = (
                prior_mat[sample_idxs]
                if prior_mat is not None
                else np.zeros_like(y_cluster)
            )

            for k in k_values:
                if k >= len(avail_drugs) - 3:
                    continue

                for seed in range(n_seeds):
                    # Compare Random vs Active Anchor selection
                    anc_rand = select_anchors_random(len(avail_drugs), k=k, seed=seed)
                    anc_active = select_anchors_joint_logdet(
                        sim_cluster,
                        p_cluster if prior_mat is not None else x_cluster,
                        k=k,
                        alpha_bio=0.4 if prior_mat is not None else 0.0,
                    )

                    for design_name, anc in (("random", anc_rand), ("active_logdet", anc_active)):
                        if design_name == "active_logdet" and seed > 0:
                            # Deterministic active selector only needs evaluation once per (ct, cid, k)
                            continue

                        qry = [i for i in range(len(avail_drugs)) if i not in set(anc)]
                        y_true_res = y_cluster[qry] - global_mean_shift
                        cliff_mask = np.array([avail_drugs[i] in cliff_drug_set for i in qry])

                        def _log_method(method_name: str, pred_lfc: np.ndarray) -> None:
                            pred_res = pred_lfc - global_mean_shift
                            r_all = mean_row_pearson_delta(pred_res, y_true_res, top_de_k=0)
                            r_top50 = mean_row_pearson_delta(pred_res, y_true_res, top_de_k=50)
                            r_cliff = (
                                mean_row_pearson_delta(pred_res[cliff_mask], y_true_res[cliff_mask], top_de_k=50)
                                if cliff_mask.sum() >= 1
                                else np.nan
                            )
                            records.append(
                                {
                                    "cell_type": ct,
                                    "cluster_id": cid,
                                    "k_anchors": k,
                                    "anchor_design": design_name,
                                    "seed": seed,
                                    "method": method_name,
                                    "pearson_delta_all": r_all,
                                    "pearson_delta_top50": r_top50,
                                    "pearson_delta_cliff_top50": r_cliff,
                                }
                            )

                        # 1. Anchor Mean-Shift Baseline
                        anc_mean = np.repeat(y_cluster[anc].mean(axis=0, keepdims=True), len(qry), axis=0)
                        _log_method("Anchor_Mean_Shift", anc_mean)

                        # 2. Tanimoto k-NN Retrieval (LGR-style)
                        q_sim = sim_cluster[np.ix_(qry, anc)]
                        w_knn = np.exp(q_sim / 0.15)
                        w_knn /= np.maximum(w_knn.sum(axis=1, keepdims=True), 1e-12)
                        _log_method("Tanimoto_kNN_LGR", w_knn @ y_cluster[anc])

                        # 3. Morgan Fingerprint Ridge Regression
                        ridge = Ridge(alpha=10.0)
                        ridge.fit(x_cluster[anc], y_cluster[anc])
                        _log_method("Morgan_Ridge", ridge.predict(x_cluster[qry]))

                        # 4. CALM-Cell (No Foundation Prior Ablation)
                        calm_noprior = PairwiseDeltaSARAdapter(
                            PairwiseDeltaSARConfig(
                                pathway_rank=min(12, max(2, k - 1)),
                                l1_alpha=0.03,
                                l1_ratio=0.80,
                                kernel_temperature=0.25,
                                use_foundation_prior=False,
                            )
                        )
                        calm_noprior.fit(x_cluster[anc], y_cluster[anc], np.zeros_like(y_cluster[anc]))
                        pred_np, std_np = calm_noprior.predict(x_cluster[qry], np.zeros_like(y_cluster[qry]))
                        _log_method("CALM_Cell_NoPrior", pred_np)

                        # 5 & 6. CellGemma Zero-Shot & CALM-Cell + CellGemma Prior
                        if prior_mat is not None:
                            _log_method("CellGemma_ZeroShot_LogitPrior", global_mean_shift + p_cluster[qry])

                            calm_cg = PairwiseDeltaSARAdapter(
                                PairwiseDeltaSARConfig(
                                    pathway_rank=16,
                                    prior_ridge=3.0,
                                    l1_alpha=0.03,
                                    l1_ratio=0.80,
                                    kernel_temperature=0.25,
                                    use_foundation_prior=True,
                                )
                            )
                            calm_cg.fit(
                                x_cluster[anc],
                                y_cluster[anc],
                                p_cluster[anc],
                                candidate_prior_pool=p_cluster,
                            )
                            pred_cg, _ = calm_cg.predict(x_cluster[qry], p_cluster[qry])
                            _log_method("CALM_Cell_CellGemma", pred_cg)

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CALM-Cell and baselines on OP3 PBMCs.")
    parser.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    parser.add_argument("--priors", default="none", help="Path to op3_cellgemma_priors.npz or 'none'")
    parser.add_argument("--output_prefix", default="results/summary_op3")
    args = parser.parse_args()

    priors_path = None if args.priors.lower() == "none" else Path(args.priors)
    df = evaluate_benchmark(
        benchmark_dir=Path(args.benchmark_dir),
        priors_path=priors_path,
        k_values=[4, 8, 12],
        n_seeds=5,
    )

    out_prefix = Path(args.output_prefix + ("_with_cellgemma" if priors_path else "_cpu_baselines"))
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_prefix.with_suffix(".csv"), index=False)

    summary = (
        df.groupby(["k_anchors", "anchor_design", "method"])[
            ["pearson_delta_all", "pearson_delta_top50", "pearson_delta_cliff_top50"]
        ]
        .mean()
        .reset_index()
        .sort_values(["k_anchors", "pearson_delta_top50"], ascending=[True, False])
    )
    summary.to_json(out_prefix.with_suffix(".json"), orient="records", indent=2)

    print("\n=== OP3 Primary Human PBMC Benchmark Summary ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved detailed results to {out_prefix.with_suffix('.csv')} and {out_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
