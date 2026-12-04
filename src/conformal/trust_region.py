"""Distribution-Free Split Conformal & Jackknife+ Intervals for Perturbation Scores.

Implements strictly valid finite-sample conformal constructions under exchangeability:
  1. SplitConformalInterval: Uses identical predictor (mu_hat, sigma_hat) on held-out
     calibration split and test queries, with exact finite-sample order statistic
     ceil((n_cal + 1) * (1 - alpha)). Explicitly flags unattainable alpha when
     ceil((n_cal + 1) * (1 - alpha)) > n_cal.
  2. JackknifePlusInterval (Barber et al., 2021, Annals of Statistics): Uses leave-one-out
     refits evaluated directly at each test point x_test:
         U^+_i(x_test) = mu_{-i}(x_test) + |y_i - mu_{-i}(x_i)|
     providing a rigorous finite-sample coverage guarantee >= 1 - 2*alpha without sample splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Tuple
import numpy as np


@dataclass
class ConformalIntervalResult:
    point_pred: np.ndarray   # (M,)
    lower_bound: np.ndarray  # (M,)
    upper_bound: np.ndarray  # (M,)
    is_finite: np.ndarray    # (M,) False when sample size k is too small for requested alpha


class SplitConformalInterval:
    """Exact finite-sample split conformal prediction interval with matched scale function."""

    def __init__(self, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.q_hat_: float = np.inf
        self.n_cal_: int = 0

    def calibrate(
        self,
        cal_pred_mean: np.ndarray,
        cal_pred_scale: np.ndarray,
        cal_true_y: np.ndarray,
    ) -> "SplitConformalInterval":
        """Compute normalized conformity quantile using the exact test-time predictor."""
        n = len(cal_true_y)
        self.n_cal_ = n
        rank = math.ceil((n + 1) * (1.0 - self.alpha))
        if rank > n:
            # Sample size too small for target alpha (e.g. n < 19 at alpha = 0.05) -> infinite bound
            self.q_hat_ = np.inf
            return self

        scales = np.maximum(np.asarray(cal_pred_scale, dtype=np.float64), 1e-6)
        scores = np.abs(np.asarray(cal_true_y, dtype=np.float64) - np.asarray(cal_pred_mean, dtype=np.float64)) / scales
        sorted_scores = np.sort(scores)
        self.q_hat_ = float(sorted_scores[rank - 1])
        return self

    def predict_interval(
        self,
        query_pred_mean: np.ndarray,
        query_pred_scale: np.ndarray,
    ) -> ConformalIntervalResult:
        mu = np.asarray(query_pred_mean, dtype=np.float64)
        sc = np.maximum(np.asarray(query_pred_scale, dtype=np.float64), 1e-6)
        if not np.isfinite(self.q_hat_):
            inf_arr = np.full_like(mu, np.inf, dtype=np.float32)
            return ConformalIntervalResult(
                point_pred=mu.astype(np.float32),
                lower_bound=-inf_arr,
                upper_bound=inf_arr,
                is_finite=np.zeros(len(mu), dtype=bool),
            )
        half_w = self.q_hat_ * sc
        return ConformalIntervalResult(
            point_pred=mu.astype(np.float32),
            lower_bound=(mu - half_w).astype(np.float32),
            upper_bound=(mu + half_w).astype(np.float32),
            is_finite=np.ones(len(mu), dtype=bool),
        )


class JackknifePlusInterval:
    """Exact Barber et al. (2021) Jackknife+ interval for small-k calibration sets."""

    def __init__(self, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.x_cal_: np.ndarray | None = None
        self.y_cal_: np.ndarray | None = None
        self.loo_residuals_: np.ndarray | None = None
        self._fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None

    def fit(
        self,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
        fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> "JackknifePlusInterval":
        k = len(y_cal)
        self.x_cal_ = np.asarray(x_cal, dtype=np.float64)
        self.y_cal_ = np.asarray(y_cal, dtype=np.float64)
        self._fit_predict_fn = fit_predict_fn

        res = np.zeros(k, dtype=np.float64)
        for i in range(k):
            mask = np.ones(k, dtype=bool)
            mask[i] = False
            pred_i = fit_predict_fn(self.x_cal_[mask], self.y_cal_[mask], self.x_cal_[i : i + 1])
            res[i] = abs(float(self.y_cal_[i] - pred_i[0]))
        self.loo_residuals_ = res
        return self

    def predict_interval(self, x_query: np.ndarray) -> ConformalIntervalResult:
        assert self.x_cal_ is not None and self.y_cal_ is not None
        assert self.loo_residuals_ is not None and self._fit_predict_fn is not None

        xq = np.asarray(x_query, dtype=np.float64)
        k = len(self.y_cal_)
        m = len(xq)

        up_rank = math.ceil((k + 1) * (1.0 - self.alpha))
        lo_rank = math.floor((k + 1) * self.alpha)

        full_pred = self._fit_predict_fn(self.x_cal_, self.y_cal_, xq)
        if up_rank > k or lo_rank < 1:
            inf_arr = np.full(m, np.inf, dtype=np.float32)
            return ConformalIntervalResult(
                point_pred=full_pred.astype(np.float32),
                lower_bound=-inf_arr,
                upper_bound=inf_arr,
                is_finite=np.zeros(m, dtype=bool),
            )

        loo_preds = np.zeros((k, m), dtype=np.float64)
        for i in range(k):
            mask = np.ones(k, dtype=bool)
            mask[i] = False
            loo_preds[i] = self._fit_predict_fn(self.x_cal_[mask], self.y_cal_[mask], xq)

        upper_candidates = np.sort(loo_preds + self.loo_residuals_[:, None], axis=0)
        lower_candidates = np.sort(loo_preds - self.loo_residuals_[:, None], axis=0)

        return ConformalIntervalResult(
            point_pred=full_pred.astype(np.float32),
            lower_bound=lower_candidates[lo_rank - 1].astype(np.float32),
            upper_bound=upper_candidates[up_rank - 1].astype(np.float32),
            is_finite=np.ones(m, dtype=bool),
        )
