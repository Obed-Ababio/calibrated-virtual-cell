"""Pairwise Chemical-Delta Adapter over Virtual-Cell Foundation Latent Space.

Instead of predicting y* in R^G directly from k << G noisy compounds (which overfits)
or taking a naive Tanimoto average (which blurs across transcriptional cliffs), CALM-Cell:
1. Extracts a low-rank biological pathway basis U in R^(G x r) from the foundation model's
   prior representations / control-conditioned Jacobian.
2. Uses all k*(k-1) directional anchor pairs (m_i -> m_j) to fit a regularized
   structure-difference operator mapping chemical edits Delta_phi(m_i, m_j) to latent
   pathway shifts Delta_z_{ij} = U^T (y_j - y_i) - (z^prior_j - z^prior_i).
3. Combines zero-shot foundation residual priors with similarity-weighted directional
   extrapolation from each anchor i -> query m*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from sklearn.linear_model import MultiTaskElasticNet


@dataclass
class PairwiseDeltaSARConfig:
    pathway_rank: int = 16
    prior_ridge: float = 4.0
    l1_alpha: float = 0.08
    l1_ratio: float = 0.85
    kernel_temperature: float = 0.25
    use_foundation_prior: bool = True


class PairwiseDeltaSARAdapter:
    def __init__(self, config: PairwiseDeltaSARConfig | None = None):
        self.cfg = config or PairwiseDeltaSARConfig()
        self.basis_: np.ndarray | None = None          # (G, r)
        self.prior_gain_: np.ndarray | None = None     # (r, r) Empirical-Bayes prior calibration
        self.delta_weights_: np.ndarray | None = None  # (D_chem, r)
        self.anchor_chem_: np.ndarray | None = None    # (k, D_chem)
        self.anchor_y_: np.ndarray | None = None       # (k, G)
        self.anchor_cal_prior_: np.ndarray | None = None  # (k, G) scale-calibrated prior
        self.mean_shift_: np.ndarray | None = None     # (G,)

    @staticmethod
    def build_pathway_basis(
        prior_predictions: np.ndarray,
        rank: int = 32,
    ) -> np.ndarray:
        """Extract orthonormal gene-program subspace (G, r) from foundation model prior states."""
        centered = prior_predictions - prior_predictions.mean(axis=0, keepdims=True)
        # SVD on (N_candidates, G) -> Vt has shape (min(N, G), G)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        r = min(rank, vt.shape[0])
        return vt[:r].T.astype(np.float64)

    def fit(
        self,
        anchor_chem_feats: np.ndarray,
        anchor_lfc: np.ndarray,
        anchor_prior_lfc: np.ndarray,
        candidate_prior_pool: np.ndarray | None = None,
    ) -> "PairwiseDeltaSARAdapter":
        """Fit directional Delta-SAR operator on k calibration molecules.

        Args:
            anchor_chem_feats: (k, D_chem) chemical descriptors / fingerprints
            anchor_lfc: (k, G) observed wet-lab log-fold changes
            anchor_prior_lfc: (k, G) zero-shot foundation model predicted LFCs
            candidate_prior_pool: optional (N_pool, G) zero-shot predictions across the full
                virtual series to span the foundation model's local pathway subspace.
        """
        k, g = anchor_lfc.shape
        d_chem = anchor_chem_feats.shape[1]

        self.anchor_chem_ = anchor_chem_feats.astype(np.float64)
        self.anchor_y_ = anchor_lfc.astype(np.float64)
        raw_prior = (
            anchor_prior_lfc.astype(np.float64)
            if self.cfg.use_foundation_prior
            else np.zeros_like(anchor_lfc, dtype=np.float64)
        )

        pool = candidate_prior_pool if candidate_prior_pool is not None else raw_prior
        if self.cfg.use_foundation_prior and np.linalg.norm(pool) > 1e-8:
            self.basis_ = self.build_pathway_basis(pool, rank=self.cfg.pathway_rank)
        else:
            y_centered = self.anchor_y_ - self.anchor_y_.mean(axis=0, keepdims=True)
            self.basis_ = self.build_pathway_basis(y_centered, rank=min(self.cfg.pathway_rank, max(1, k - 1)))

        r_dim = self.basis_.shape[1]

        # Step 1: Diagonal Empirical-Bayes Pathway Prior Calibration (gamma in R^r)
        # Fits 1 scalar shrinkage/scale factor per orthogonal foundation SVD mode so k=16
        # never overfits an r x r dense matrix, while translating log-odds -> assay LFC units.
        if self.cfg.use_foundation_prior and k >= 3 and np.linalg.norm(raw_prior) > 1e-8:
            p_lat = (raw_prior - raw_prior.mean(axis=0, keepdims=True)) @ self.basis_  # (k, r)
            y_lat = (self.anchor_y_ - self.anchor_y_.mean(axis=0, keepdims=True)) @ self.basis_  # (k, r)
            num = np.sum(p_lat * y_lat, axis=0)
            den = np.sum(p_lat ** 2, axis=0) + self.cfg.prior_ridge
            # Non-negative shrinkage keeps aligned prior modes and zeroes noisy modes
            gamma = np.maximum(0.0, num / np.maximum(den, 1e-8))
            self.prior_gain_ = np.diag(gamma)
            p_centered = raw_prior - raw_prior.mean(axis=0, keepdims=True)
            self.prior_mean_ = raw_prior.mean(axis=0, keepdims=True)
            self.anchor_cal_prior_ = (p_centered @ self.basis_ @ self.prior_gain_) @ self.basis_.T
        else:
            self.prior_gain_ = np.zeros((r_dim, r_dim), dtype=np.float64)
            self.prior_mean_ = np.zeros((1, g), dtype=np.float64)
            self.anchor_cal_prior_ = np.zeros_like(self.anchor_y_, dtype=np.float64)

        # Calibrate local assay offset (residual mean shift between wet-lab and calibrated prior)
        residuals = self.anchor_y_ - self.anchor_cal_prior_
        self.mean_shift_ = residuals.mean(axis=0)

        # Step 2: Construct unique undirected pairs (i < j): k*(k-1)/2 transitions
        # Group-sparse MultiTaskElasticNet (||W||_{2,1} + ||W||_F^2) pinpoints the sparse
        # R-group substructures driving transcriptional cliffs in O(s log D_chem) anchors!
        if k < 2:
            self.delta_weights_ = np.zeros((d_chem, r_dim), dtype=np.float64)
            return self

        pair_dx = []
        pair_dz = []
        anchor_latent_res = (residuals - self.mean_shift_) @ self.basis_  # (k, r)

        norms = np.linalg.norm(self.anchor_chem_, axis=1, keepdims=True)
        cos_sim = (self.anchor_chem_ @ self.anchor_chem_.T) / np.maximum(norms @ norms.T, 1e-8)

        scale_norm = 1.0 / np.sqrt(max(k - 1, 1))
        for i in range(k):
            for j in range(i + 1, k):
                dx = self.anchor_chem_[j] - self.anchor_chem_[i]
                dz = anchor_latent_res[j] - anchor_latent_res[i]
                weight = np.exp((cos_sim[i, j] - 1.0) / max(self.cfg.kernel_temperature, 1e-4))
                w_scale = np.sqrt(weight) * scale_norm
                pair_dx.append(dx * w_scale)
                pair_dz.append(dz * w_scale)

        x_mat = np.asarray(pair_dx, dtype=np.float64)  # (P, D_chem)
        z_mat = np.asarray(pair_dz, dtype=np.float64)  # (P, r)

        enet = MultiTaskElasticNet(
            alpha=self.cfg.l1_alpha,
            l1_ratio=self.cfg.l1_ratio,
            fit_intercept=False,
            max_iter=3000,
            tol=1e-4,
        )
        enet.fit(x_mat, z_mat)
        self.delta_weights_ = enet.coef_.T.astype(np.float64)  # (D_chem, r)

        return self

    def predict(
        self,
        query_chem_feats: np.ndarray,
        query_prior_lfc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict continuous post-calibration LFC and disagreement uncertainty across anchors.

        Returns:
            pred_lfc: (M, G) calibrated log-fold change predictions
            epistemic_std: (M,) disagreement across directional anchor extrapolations
        """
        assert self.basis_ is not None and self.delta_weights_ is not None
        assert self.prior_gain_ is not None and self.anchor_cal_prior_ is not None
        assert self.anchor_chem_ is not None and self.anchor_y_ is not None
        assert self.mean_shift_ is not None

        q_chem = query_chem_feats.astype(np.float64)
        if self.cfg.use_foundation_prior and np.linalg.norm(query_prior_lfc) > 1e-8:
            raw_q_prior = query_prior_lfc.astype(np.float64) - self.prior_mean_
            q_cal_prior = (raw_q_prior @ self.basis_ @ self.prior_gain_) @ self.basis_.T
        else:
            q_cal_prior = np.zeros_like(query_prior_lfc, dtype=np.float64)

        m = q_chem.shape[0]
        k, g = self.anchor_y_.shape

        # Compute similarity weights from each anchor i to query q
        q_norm = np.linalg.norm(q_chem, axis=1, keepdims=True)
        a_norm = np.linalg.norm(self.anchor_chem_, axis=1, keepdims=True)
        sim = (q_chem @ self.anchor_chem_.T) / np.maximum(q_norm @ a_norm.T, 1e-8)  # (M, k)
        logits = sim / max(self.cfg.kernel_temperature, 1e-4)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)  # (M, k)

        # Anchor residuals relative to scale-calibrated foundation prior
        anchor_res = self.anchor_y_ - self.anchor_cal_prior_  # (k, G)
        preds = np.zeros((m, g), dtype=np.float64)
        disagreement = np.zeros((m,), dtype=np.float64)

        for q_idx in range(m):
            # Directional delta from every anchor i -> query q_idx
            dx = q_chem[q_idx : q_idx + 1] - self.anchor_chem_  # (k, D_chem)
            dz_hat = dx @ self.delta_weights_                   # (k, r)
            dy_delta = dz_hat @ self.basis_.T                   # (k, G)

            branch_estimates = q_cal_prior[q_idx : q_idx + 1] + anchor_res + dy_delta  # (k, G)
            w = weights[q_idx]                                                     # (k,)
            mean_est = w @ branch_estimates                                        # (G,)
            preds[q_idx] = mean_est

            # Weighted variance across anchor branches + distance penalty for OOD queries
            diffs = np.linalg.norm(branch_estimates - mean_est[None, :], axis=1)
            max_sim = float(sim[q_idx].max())
            ood_scale = 1.0 + max(0.0, 1.0 - max_sim)
            disagreement[q_idx] = float((w @ diffs) * ood_scale)

        return preds.astype(np.float32), disagreement.astype(np.float32)
