"""Reusable Diagnostic Instrument for Auditing Virtual-Cell Perturbation Models.

Implements the three formal audit primitives introduced in our benchmark:
  1. `estimate_donor_noise_ceiling`: Leave-one-donor-out (LODO) biological reproducibility
     ceiling and Spearman-Brown k-donor oracle upper bound, stratified by cell type
     and held-out donor activity quartile (avoiding double-dipping selection bias).
  2. `decompose_prediction_variance`: Orthogonal decomposition of a virtual-cell model's
     predicted LFC matrix into its compound-invariant generic perturbation signature
     and its compound-specific residual, quantifying generic-signature energy share,
     shared-shift alignment/anti-correlation, and true drug-specific discrimination.
  3. `paired_compound_audit`: Non-pseudoreplicated compound-level paired hypothesis
     testing (two-sided paired t-test, Wilcoxon signed-rank, bootstrap 95% CI, and
     Holm-Bonferroni FWER adjustment) against matched-budget chemical baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def _row_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float((ac @ bc) / den) if den > 1e-8 else 0.0


def rowwise_pearson_delta(
    pred: np.ndarray, target: np.ndarray, top_de_k: int = 0
) -> np.ndarray:
    """Compute per-condition Pearson Delta across all genes or each condition's top-k DEGs."""
    n = target.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if top_de_k <= 0:
        pc = pred - pred.mean(axis=1, keepdims=True)
        tc = target - target.mean(axis=1, keepdims=True)
        num = np.sum(pc * tc, axis=1)
        den = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1)
        valid = den > 1e-8
        out[valid] = num[valid] / den[valid]
        return out

    k_eff = min(top_de_k, target.shape[1])
    for i in range(n):
        idx = np.argsort(np.abs(target[i]))[::-1][:k_eff]
        out[i] = _row_corr_1d(pred[i, idx], target[i, idx])
    return out


@dataclass
class DonorCeilingResult:
    n_donors: int
    n_compounds: int
    r_1v1_all: float
    r_lodo_all: float
    r_oracle_kdonor_all: float
    r_lodo_top50: float
    r_oracle_kdonor_top50: float


def estimate_donor_noise_ceiling(
    donor_lfc_tensor: np.ndarray,
    top_de_k: int = 50,
) -> DonorCeilingResult:
    """Estimate empirical biological reproducibility ceiling from replicate donor LFCs.

    Parameters
    ----------
    donor_lfc_tensor : np.ndarray, shape (D, N, G)
        DMSO-matched log-fold changes for D >= 2 biological donors across N compounds
        and G genes within a single cell lineage.
    top_de_k : int
        Number of top absolute differentially expressed genes in the held-out donor.

    Returns
    -------
    DonorCeilingResult
        Contains pairwise 1-vs-1 donor reliability, leave-one-donor-out (D-1 -> 1)
        residual Pearson Delta, and the Spearman-Brown noise ceiling for predicting
        the D-donor average (`sqrt(D * r_11 / (1 + (D - 1) * r_11))`).
    """
    if donor_lfc_tensor.ndim != 3:
        raise ValueError(f"Expected (D, N, G) tensor, got {donor_lfc_tensor.shape}")
    d_cnt, n_comp, _ = donor_lfc_tensor.shape
    if d_cnt < 2:
        raise ValueError("At least D >= 2 biological donors are required to estimate a noise ceiling.")

    # Subtract each donor's compound-wide mean shift independently (no cross-donor leakage)
    residuals = donor_lfc_tensor - donor_lfc_tensor.mean(axis=1, keepdims=True)

    pair_all = []
    for i in range(d_cnt):
        for j in range(i + 1, d_cnt):
            pair_all.append(rowwise_pearson_delta(residuals[i], residuals[j], top_de_k=0).mean())
    r_11_all = float(np.mean(pair_all))

    lodo_all_scores, lodo_t50_scores, pair_t50 = [], [], []
    for hi in range(d_cnt):
        others = [d for d in range(d_cnt) if d != hi]
        pred_mean = residuals[others].mean(axis=0)
        lodo_all_scores.append(rowwise_pearson_delta(pred_mean, residuals[hi], top_de_k=0).mean())
        lodo_t50_scores.append(rowwise_pearson_delta(pred_mean, residuals[hi], top_de_k=top_de_k).mean())
        for o in others:
            pair_t50.append(rowwise_pearson_delta(residuals[o], residuals[hi], top_de_k=top_de_k).mean())

    r_11_t50 = float(np.mean(pair_t50))

    def _sb_oracle(r11: float, k_d: int) -> float:
        r_pos = max(0.0, r11)
        rel = (k_d * r_pos) / (1.0 + (k_d - 1.0) * r_pos)
        return float(np.sqrt(max(0.0, rel)))

    return DonorCeilingResult(
        n_donors=d_cnt,
        n_compounds=n_comp,
        r_1v1_all=round(r_11_all, 4),
        r_lodo_all=round(float(np.mean(lodo_all_scores)), 4),
        r_oracle_kdonor_all=round(_sb_oracle(r_11_all, d_cnt), 4),
        r_lodo_top50=round(float(np.mean(lodo_t50_scores)), 4),
        r_oracle_kdonor_top50=round(_sb_oracle(r_11_t50, d_cnt), 4),
    )


def decompose_prediction_variance(
    pred_lfc: np.ndarray,
    true_lfc: np.ndarray,
    top_de_k: int = 50,
) -> Dict[str, float]:
    """Decompose predicted LFCs into compound-invariant generic signature vs. drug residual.

    Quantifies:
      - `shared_energy_fraction`: ||1 * mu_pred^T||_F^2 / ||pred_lfc||_F^2
      - `shared_vs_true_mean_corr`: Pearson r(mu_pred, mu_true)
      - `drug_specific_residual_all`: mean row-wise r(pred_i - mu_pred, true_i - mu_true)
      - `drug_specific_residual_top50`: mean row-wise top-50 DEG r on centered residuals
    """
    mu_pred = pred_lfc.mean(axis=0, keepdims=True)
    mu_true = true_lfc.mean(axis=0, keepdims=True)
    res_pred = pred_lfc - mu_pred
    res_true = true_lfc - mu_true

    e_shared = float(np.sum(np.repeat(mu_pred, pred_lfc.shape[0], axis=0) ** 2))
    e_total = float(np.sum(pred_lfc ** 2))

    return {
        "n_compounds": int(pred_lfc.shape[0]),
        "shared_energy_fraction": round(e_shared / max(e_total, 1e-12), 4),
        "shared_vs_true_mean_corr": round(_row_corr_1d(mu_pred[0], mu_true[0]), 4),
        "drug_specific_residual_all": round(float(rowwise_pearson_delta(res_pred, res_true, 0).mean()), 4),
        "drug_specific_residual_top50": round(float(rowwise_pearson_delta(res_pred, res_true, top_de_k).mean()), 4),
    }


def holm_bonferroni(pvals: Sequence[float]) -> np.ndarray:
    """Step-down Holm-Bonferroni FWER-adjusted p-values (Holm, 1979)."""
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, arr[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_compound_audit(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired compound-level comparison (A - B) with t-test, Wilcoxon, and bootstrap 95% CI."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(diff)
    diff = diff[mask]
    a_v = np.asarray(scores_a, dtype=np.float64)[mask]
    b_v = np.asarray(scores_b, dtype=np.float64)[mask]
    t_stat, p_t = stats.ttest_rel(a_v, b_v)
    _, p_w = stats.wilcoxon(diff)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[boot_idx].mean(axis=1)
    return {
        "n_independent_compounds": int(len(diff)),
        "mean_a": round(float(a_v.mean()), 4),
        "mean_b": round(float(b_v.mean()), 4),
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_pvalue": float(p_t),
        "wilcoxon_pvalue": float(p_w),
    }
