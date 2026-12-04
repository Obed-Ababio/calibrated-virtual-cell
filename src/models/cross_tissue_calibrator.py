"""Cross-Tissue Perturbation Calibrators for Virtual-Cell Foundation Models.

Addresses the setting where a foundation model (e.g., CellGemma-E4B) was pretrained on
immortalized cancer cell lines (L1000, Tahoe, SciPlex) and must transfer into an unseen
primary human tissue (e.g., primary Myeloid or CD4+ T cells) using k calibration perturbations:

1. ScalarScaleShiftCalibrator:
   Fits a 2-parameter (intercept vector + scalar slope) affine calibration on the prior:
     y_hat(m) = mean(y_anc) + beta * (p(m) - mean(p_anc))
   Tests whether CellGemma's raw gene-level directions transfer directly without rotation.

2. CrossTissueSubspaceCalibrator:
   Projects foundation priors p(m) in R^G into CellGemma's top-r latent drug-mechanism
   subspace u(m) in R^r, then learns a Ridge-regularized cross-tissue readout W in R^(r x G)
   mapping foundation drug-mechanism coordinates to primary-tissue gene programs—allowing
   cell-cycle/epithelial signatures learned in cancer lines to rotate into primary immune
   transcriptional programs using k in {8, 16, 32, 64} calibration compounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


class ScalarScaleShiftCalibrator:
    """Global slope + assay mean-shift rescaling of zero-shot foundation priors."""

    def __init__(self, ridge: float = 1.0):
        self.ridge = ridge
        self.y_mean_: np.ndarray | None = None
        self.p_mean_: np.ndarray | None = None
        self.beta_: float = 0.0

    def fit(self, anchor_prior: np.ndarray, anchor_lfc: np.ndarray) -> "ScalarScaleShiftCalibrator":
        p = anchor_prior.astype(np.float64)
        y = anchor_lfc.astype(np.float64)
        self.p_mean_ = p.mean(axis=0, keepdims=True)
        self.y_mean_ = y.mean(axis=0, keepdims=True)
        pc = p - self.p_mean_
        yc = y - self.y_mean_
        num = float(np.sum(pc * yc))
        den = float(np.sum(pc ** 2)) + self.ridge
        self.beta_ = max(0.0, num / max(den, 1e-8))
        return self

    def predict(self, query_prior: np.ndarray) -> np.ndarray:
        assert self.y_mean_ is not None and self.p_mean_ is not None
        pc = query_prior.astype(np.float64) - self.p_mean_
        return (self.y_mean_ + self.beta_ * pc).astype(np.float32)


@dataclass
class CrossTissueConfig:
    latent_rank: int = 16
    ridge_alpha: float = 10.0
    blend_direct_prior: bool = True


class CrossTissueSubspaceCalibrator:
    """Reduced-rank cross-tissue readout over virtual-cell latent mechanism coordinates."""

    def __init__(self, config: CrossTissueConfig | None = None):
        self.cfg = config or CrossTissueConfig()
        self.gene_basis_: np.ndarray | None = None   # (G, r)
        self.readout_w_: np.ndarray | None = None    # (r, G)
        self.p_pool_mean_: np.ndarray | None = None  # (1, G)
        self.u_anc_mean_: np.ndarray | None = None   # (1, r)
        self.y_anc_mean_: np.ndarray | None = None   # (1, G)
        self.scalar_cal_: ScalarScaleShiftCalibrator | None = None
        self.direct_weight_: float = 0.0

    def fit(
        self,
        anchor_prior: np.ndarray,
        anchor_lfc: np.ndarray,
        prior_pool: np.ndarray | None = None,
    ) -> "CrossTissueSubspaceCalibrator":
        p_anc = anchor_prior.astype(np.float64)
        y_anc = anchor_lfc.astype(np.float64)
        pool = (prior_pool if prior_pool is not None else anchor_prior).astype(np.float64)

        self.p_pool_mean_ = pool.mean(axis=0, keepdims=True)
        pool_c = pool - self.p_pool_mean_
        _, s_vals, vt = np.linalg.svd(pool_c, full_matrices=False)
        r = min(self.cfg.latent_rank, vt.shape[0], max(1, len(anchor_lfc) - 1))
        self.gene_basis_ = vt[:r].T  # (G, r)

        # Latent drug-mechanism coordinates normalized by singular scale for isotropic ridge
        scale = np.maximum(s_vals[:r] / np.sqrt(max(len(pool_c), 1)), 1e-6)
        u_anc = ((p_anc - self.p_pool_mean_) @ self.gene_basis_) / scale[None, :]
        self._u_scale = scale

        self.u_anc_mean_ = u_anc.mean(axis=0, keepdims=True)
        self.y_anc_mean_ = y_anc.mean(axis=0, keepdims=True)
        uc = u_anc - self.u_anc_mean_
        yc = y_anc - self.y_anc_mean_

        lhs = uc.T @ uc + self.cfg.ridge_alpha * np.eye(r, dtype=np.float64)
        self.readout_w_ = np.linalg.solve(lhs, uc.T @ yc)  # (r, G)

        if self.cfg.blend_direct_prior:
            self.scalar_cal_ = ScalarScaleShiftCalibrator(ridge=self.cfg.ridge_alpha).fit(p_anc, y_anc)
            self.direct_weight_ = 0.25
        else:
            self.scalar_cal_ = None
            self.direct_weight_ = 0.0
        return self

    def predict(self, query_prior: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predicted_lfc, leverage_uncertainty) for query perturbations."""
        assert self.gene_basis_ is not None and self.readout_w_ is not None
        assert self.p_pool_mean_ is not None and self.u_anc_mean_ is not None
        assert self.y_anc_mean_ is not None

        q_p = query_prior.astype(np.float64)
        u_q = ((q_p - self.p_pool_mean_) @ self.gene_basis_) / self._u_scale[None, :]
        uc_q = u_q - self.u_anc_mean_
        subspace_pred = self.y_anc_mean_ + uc_q @ self.readout_w_

        if self.scalar_cal_ is not None and self.direct_weight_ > 0.0:
            direct_pred = self.scalar_cal_.predict(q_p).astype(np.float64)
            pred = (1.0 - self.direct_weight_) * subspace_pred + self.direct_weight_ * direct_pred
        else:
            pred = subspace_pred

        # Predictive Mahalanobis norm in latent mechanism space as consistent scale proxy
        unc = np.sqrt(1.0 + np.sum(uc_q ** 2, axis=1))
        return pred.astype(np.float32), unc.astype(np.float32)
