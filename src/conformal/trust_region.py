"""Covariate-Shift Weighted Leave-One-Out Conformal Trust Regions for Virtual Screening.

Provides finite-sample calibrated prediction intervals on scalar toxicity/pathway scores
and explicit abstention flags when a virtual analog moves outside the local calibration
trust region (following Tibshirani et al. weighted conformal prediction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple
import numpy as np


@dataclass
class ConformalSafetyResult:
    point_pred: np.ndarray        # (M,) predicted toxicity / pathway score
    upper_bound: np.ndarray       # (M,) (1 - alpha) conformal upper bound on toxicity
    in_trust_region: np.ndarray   # (M,) boolean mask (False = abstain / require wet-lab test)
    effective_sample_size: np.ndarray  # (M,) Kish effective anchor sample size per query


class WeightedConformalTrustRegion:
    def __init__(
        self,
        alpha: float = 0.10,
        bandwidth: float = 0.50,
        min_effective_n: float = 4.0,
    ):
        self.alpha = alpha
        self.bandwidth = bandwidth
        self.min_effective_n = min_effective_n
        self.anchor_chem_: np.ndarray | None = None
        self.loo_scores_: np.ndarray | None = None
        self.loo_scales_: np.ndarray | None = None

    def calibrate_loo(
        self,
        anchor_chem_feats: np.ndarray,
        anchor_pathway_scores: np.ndarray,
        fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    ) -> "WeightedConformalTrustRegion":
        """Compute normalized leave-one-out nonconformity residuals across the k anchors.

        Args:
            anchor_chem_feats: (k, D) chemical features
            anchor_pathway_scores: (k,) observed scalar toxicity/pathway activity scores
            fit_predict_fn: callable(train_x, train_y, test_x) -> (pred_mean, pred_std)
        """
        k = len(anchor_pathway_scores)
        self.anchor_chem_ = anchor_chem_feats.astype(np.float64)
        scores = np.zeros(k, dtype=np.float64)
        scales = np.zeros(k, dtype=np.float64)

        for i in range(k):
            mask = np.ones(k, dtype=bool)
            mask[i] = False
            mu, sigma = fit_predict_fn(
                self.anchor_chem_[mask],
                anchor_pathway_scores[mask],
                self.anchor_chem_[i : i + 1],
            )
            scale = max(float(sigma[0]), 1e-3)
            # One-sided upper toxicity residual (can also use |y - mu| for two-sided)
            scores[i] = max(0.0, float(anchor_pathway_scores[i] - mu[0])) / scale
            scales[i] = scale

        self.loo_scores_ = scores
        self.loo_scales_ = scales
        return self

    def predict_with_abstention(
        self,
        query_chem_feats: np.ndarray,
        query_point_pred: np.ndarray,
        query_epistemic_std: np.ndarray,
        max_allowable_upper_bound: float | None = None,
    ) -> ConformalSafetyResult:
        """Compute covariate-shift weighted conformal upper bounds and abstention masks."""
        assert self.anchor_chem_ is not None and self.loo_scores_ is not None

        q_chem = query_chem_feats.astype(np.float64)
        q_norm = np.linalg.norm(q_chem, axis=1, keepdims=True)
        a_norm = np.linalg.norm(self.anchor_chem_, axis=1, keepdims=True)
        cos_sim = (q_chem @ self.anchor_chem_.T) / np.maximum(q_norm @ a_norm.T, 1e-8)  # (M, k)

        # Likelihood-ratio / kernel weights w_i(x) = exp(-(1 - sim) / bandwidth)
        raw_w = np.exp(-(1.0 - cos_sim) / max(self.bandwidth, 1e-4))  # (M, k)

        m, k = raw_w.shape
        upper = np.zeros(m, dtype=np.float32)
        in_trust = np.zeros(m, dtype=bool)
        ess = np.zeros(m, dtype=np.float32)

        order = np.argsort(self.loo_scores_)
        sorted_scores = self.loo_scores_[order]

        for j in range(m):
            w = raw_w[j]
            # Kish effective sample size measures how many anchors locally support query j
            n_eff = float((w.sum() ** 2) / np.maximum((w ** 2).sum(), 1e-12))
            ess[j] = n_eff

            # Include point mass w_{k+1} = 1.0 at +infinity per Tibshirani et al. (2019)
            w_sorted = w[order]
            total_mass = float(w_sorted.sum() + 1.0)
            cum_prob = np.cumsum(w_sorted) / total_mass
            target_q = 1.0 - self.alpha

            idx = int(np.searchsorted(cum_prob, target_q, side="left"))
            if idx >= k or n_eff < self.min_effective_n:
                # Insufficient local calibration support -> infinite conformal bound -> ABSTAIN
                upper[j] = np.inf
                in_trust[j] = False
            else:
                q_hat = float(sorted_scores[idx])
                scale = max(float(query_epistemic_std[j]), 1e-3)
                ub = float(query_point_pred[j]) + q_hat * scale
                upper[j] = ub
                in_trust[j] = True if max_allowable_upper_bound is None else (ub <= max_allowable_upper_bound)

        return ConformalSafetyResult(
            point_pred=query_point_pred.astype(np.float32),
            upper_bound=upper,
            in_trust_region=in_trust,
            effective_sample_size=ess,
        )
