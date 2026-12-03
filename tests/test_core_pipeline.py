"""End-to-end synthetic verification of the CALM-Cell pipeline.

Simulates an unseen chemical series with:
  - A low-rank biological pathway structure (partially known by a noisy zero-shot prior)
  - Sharp substituent-driven Transcriptional Cliffs where Tanimoto k-NN blurs across toxicity
Verifies:
  1. Cliff mining accurately detects high-similarity / divergent-LFC pairs
  2. Pairwise Delta-SAR calibration beats both Zero-Shot Prior and Tanimoto k-NN on query analogs
  3. Weighted Conformal Trust Regions bound false-safe toxicity error rates and abstain on OOD analogs
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.splits.scaffold_cliffs import (
    cluster_chemical_series,
    mine_transcriptional_cliffs,
    pearson_corr_rows,
)
from src.active_selection.anchor_selector import (
    select_anchors_joint_logdet,
    select_anchors_random,
)
from src.models.pairwise_delta_adapter import PairwiseDeltaSARAdapter, PairwiseDeltaSARConfig
from src.conformal.trust_region import WeightedConformalTrustRegion


def run_verification() -> None:
    rng = np.random.default_rng(42)
    n_series = 80
    n_ood = 15
    d_chem = 256
    n_genes = 200
    true_rank = 6

    # 1. Realistic binary fingerprint series (256 bits):
    # 50 conserved scaffold bits + ~18 random peripheral R-group bits + 2 critical cliff bits (bits 0, 1)
    # Two molecules sharing 50 scaffold + several peripheral bits have Tanimoto/cosine >= 0.80,
    # even when bit 0 or bit 1 flips (a classic medicinal-chemistry activity/transcriptional cliff!).
    x_series = np.zeros((n_series, d_chem), dtype=np.float64)
    x_series[:, 2:52] = 1.0  # Shared core scaffold
    x_series[:, 52:] = (rng.uniform(size=(n_series, d_chem - 52)) < 0.08).astype(np.float64)
    x_series[:, 0] = rng.choice([0.0, 1.0], size=n_series)  # Substituent cliff bit A (-CF3 tox trigger)
    x_series[:, 1] = rng.choice([0.0, 1.0], size=n_series)  # Substituent cliff bit B (potency switch)

    # True biological gene-program basis (r x G)
    true_basis = rng.normal(0.0, 1.0, size=(true_rank, n_genes))
    true_basis /= np.linalg.norm(true_basis, axis=1, keepdims=True)

    # Zero-shot foundation model outputs uncalibrated log-odds (different scale = 3.5x!)
    # and knows the gene-program basis subspace + weak peripheral effects,
    # BEFORE knowing that bits 0 & 1 cause sharp transcriptional cliffs in this scaffold!
    coarse_w = rng.normal(0.0, 0.08, size=(d_chem, true_rank))
    cliff_w = np.zeros((d_chem, true_rank))
    cliff_w[0, 0] = 4.5   # Sharp transcriptional cliff on pathway 0 (e.g., hepatocyte ER stress)
    cliff_w[1, 1] = -3.8  # Secondary substituent cliff on pathway 1

    assay_offset = rng.normal(0.0, 0.4, size=(1, n_genes))
    prior_latent = x_series @ coarse_w
    # Include uncalibrated log-odds scale (3.5x) + zero-shot hallucination noise across true_basis
    prior_lfc = 3.5 * ((prior_latent + rng.normal(0.0, 0.35, size=(n_series, true_rank))) @ true_basis)

    true_latent = x_series @ (coarse_w + cliff_w)
    true_lfc = assay_offset + true_latent @ true_basis + rng.normal(0.0, 0.15, size=(n_series, n_genes))

    # 2. Verify Transcriptional Cliff miner
    norms = np.linalg.norm(x_series, axis=1, keepdims=True)
    sim_mat = np.clip((x_series @ x_series.T) / (norms @ norms.T), 0.0, 1.0)
    cliffs = mine_transcriptional_cliffs(
        sim_matrix=sim_mat,
        lfc_matrix=true_lfc,
        min_chem_sim=0.75,
        max_lfc_corr=0.15,
        min_effect_norm=1.0,
    )
    assert len(cliffs) > 10, f"Expected >10 transcriptional cliffs, got {len(cliffs)}"

    # 3. Select k=16 calibration anchors via Joint Chem-Bio Active Design vs Query set
    k = 16
    anchor_idx = select_anchors_joint_logdet(sim_mat, prior_lfc, k=k, alpha_bio=0.4)
    query_idx = [i for i in range(n_series) if i not in set(anchor_idx)]

    # Evaluate residual Pearson Delta (after subtracting dataset mean-shift, matching CellGemma)
    mean_shift = true_lfc[anchor_idx].mean(axis=0, keepdims=True)
    true_res = true_lfc[query_idx] - mean_shift

    # Baseline A: Zero-shot foundation prior
    zs_corr = np.diag(pearson_corr_rows(prior_lfc[query_idx] - prior_lfc[anchor_idx].mean(axis=0, keepdims=True), true_res)).mean()

    # Baseline B: Similarity-weighted k-NN retrieval (LGR-style)
    q_sim = sim_mat[np.ix_(query_idx, anchor_idx)]
    knn_w = np.exp(q_sim / 0.10)
    knn_w /= knn_w.sum(axis=1, keepdims=True)
    knn_pred = knn_w @ true_lfc[anchor_idx]
    knn_corr = np.diag(pearson_corr_rows(knn_pred - mean_shift, true_res)).mean()

    # Proposed: CALM-Cell Pairwise Delta-SAR Adapter (Group-Sparse MultiTaskElasticNet in foundation basis)
    adapter = PairwiseDeltaSARAdapter(
        PairwiseDeltaSARConfig(pathway_rank=10, l1_alpha=0.02, l1_ratio=0.90, kernel_temperature=0.25)
    )
    adapter.fit(
        anchor_chem_feats=x_series[anchor_idx],
        anchor_lfc=true_lfc[anchor_idx],
        anchor_prior_lfc=prior_lfc[anchor_idx],
        candidate_prior_pool=prior_lfc,
    )
    calm_pred, calm_std = adapter.predict(x_series[query_idx], prior_lfc[query_idx])
    calm_corr = np.diag(pearson_corr_rows(calm_pred - mean_shift, true_res)).mean()

    print(f"Transcriptional cliffs detected in series: {len(cliffs)}")
    print(f"Query Pearson r | Zero-Shot Prior : {zs_corr:.3f}")
    print(f"Query Pearson r | Tanimoto k-NN   : {knn_corr:.3f}")
    print(f"Query Pearson r | CALM-Cell (k=16): {calm_corr:.3f}")

    assert calm_corr > knn_corr + 0.10, "CALM-Cell should substantially beat k-NN across cliffs!"
    assert calm_corr > zs_corr + 0.25, "CALM-Cell should substantially beat uncalibrated zero-shot prior!"

    # 4. Verify Conformal Trust Region abstains on far-OOD compounds and bounds false-safe toxicity
    tox_direction = true_basis[0]  # Pathway 0 = organ stress signature
    anchor_tox = true_lfc[anchor_idx] @ tox_direction
    query_true_tox = true_lfc[query_idx] @ tox_direction
    query_pred_tox = calm_pred @ tox_direction

    # Append 15 far-OOD molecules from an unrelated scaffold
    x_ood = rng.normal(-1.5, 0.5, size=(n_ood, d_chem))
    ood_pred_tox = np.zeros(n_ood, dtype=np.float32)
    ood_std = np.ones(n_ood, dtype=np.float32) * 2.0

    def loo_fit_fn(tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray):
        # Lightweight ridge LOO helper on scalar pathway score for fast calibration check
        lhs = tr_x.T @ tr_x + 1.0 * np.eye(tr_x.shape[1])
        w = np.linalg.solve(lhs, tr_x.T @ tr_y)
        mu = te_x @ w
        resid_std = max(float(np.std(tr_y - tr_x @ w)), 0.1)
        return mu, np.full(len(te_x), resid_std)

    conformal = WeightedConformalTrustRegion(alpha=0.10, bandwidth=0.50, min_effective_n=4.0)
    conformal.calibrate_loo(x_series[anchor_idx], anchor_tox, loo_fit_fn)

    in_res = conformal.predict_with_abstention(x_series[query_idx], query_pred_tox, calm_std)
    ood_res = conformal.predict_with_abstention(x_ood, ood_pred_tox, ood_std)

    empirical_coverage = float(np.mean(query_true_tox[in_res.in_trust_region] <= in_res.upper_bound[in_res.in_trust_region]))
    ood_abstention_rate = float(np.mean(~ood_res.in_trust_region))

    print(f"In-series Conformal Coverage (target >= 0.90): {empirical_coverage:.3f}")
    print(f"Far-OOD Scaffold Abstention Rate             : {ood_abstention_rate:.3f}")

    assert empirical_coverage >= 0.85, f"Expected conformal coverage >= 0.85, got {empirical_coverage:.3f}"
    assert ood_abstention_rate == 1.0, f"Expected 100% abstention on far-OOD scaffold, got {ood_abstention_rate:.3f}"

    # Quick smoke test on SMILES fallback clustering
    toy_smiles = [f"CC1=CC=C(C=C1)C(=O)N{'C' * (i % 4)}" for i in range(20)]
    clusters, _ = cluster_chemical_series(toy_smiles, sim_threshold=0.40, min_cluster_size=5)
    assert len(clusters) >= 1
    print("ALL CORE PIPELINE VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    run_verification()
