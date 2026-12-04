"""Pytest suite verifying cross-tissue subspace calibration, conformal validity, and cliff audits."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import Ridge

from src.active_selection.anchor_selector import select_anchors_joint_logdet
from src.conformal.trust_region import JackknifePlusInterval, SplitConformalInterval
from src.models.cross_tissue_calibrator import (
    CrossTissueConfig,
    CrossTissueSubspaceCalibrator,
    ScalarScaleShiftCalibrator,
)
from src.splits.scaffold_cliffs import pearson_corr_rows


def test_cross_tissue_subspace_rotation() -> None:
    """Verify CrossTissueSubspaceCalibrator recovers rotated primary-tissue pathways from cancer priors."""
    rng = np.random.default_rng(7)
    n_drugs = 120
    n_genes = 250
    latent_r = 6

    # True latent drug-mechanism coordinates (e.g. MEK, PI3K, HDAC, Glucocorticoid, etc.)
    u_true = rng.normal(0.0, 1.0, size=(n_drugs, latent_r))

    # Cancer cell lines express drug mechanisms via gene basis B_cancer, whereas primary myeloid
    # cells express those SAME drug mechanisms via an orthogonal/rotated gene basis B_primary!
    b_cancer = rng.normal(0.0, 1.0, size=(latent_r, n_genes))
    b_primary = rng.normal(0.0, 1.0, size=(latent_r, n_genes))
    b_cancer /= np.linalg.norm(b_cancer, axis=1, keepdims=True)
    b_primary /= np.linalg.norm(b_primary, axis=1, keepdims=True)

    prior_cancer = u_true @ b_cancer + rng.normal(0.0, 0.05, size=(n_drugs, n_genes))
    y_primary = u_true @ b_primary + rng.normal(0.0, 0.05, size=(n_drugs, n_genes))

    anc_idx = np.arange(24)
    qry_idx = np.arange(24, n_drugs)

    # Zero-shot & scalar rescaling fail when tissue gene programs rotate across lineages
    zs_r = float(np.diag(pearson_corr_rows(prior_cancer[qry_idx], y_primary[qry_idx])).mean())
    sc = ScalarScaleShiftCalibrator().fit(prior_cancer[anc_idx], y_primary[anc_idx])
    sc_r = float(np.diag(pearson_corr_rows(sc.predict(prior_cancer[qry_idx]), y_primary[qry_idx])).mean())

    ct_cal = CrossTissueSubspaceCalibrator(
        CrossTissueConfig(latent_rank=8, ridge_alpha=2.0, blend_direct_prior=False)
    ).fit(prior_cancer[anc_idx], y_primary[anc_idx], prior_pool=prior_cancer)
    pred_ct, _ = ct_cal.predict(prior_cancer[qry_idx])
    ct_r = float(np.diag(pearson_corr_rows(pred_ct, y_primary[qry_idx])).mean())

    assert zs_r < 0.15
    assert sc_r < 0.15
    assert ct_r > 0.75, f"Expected cross-tissue subspace calibrator > 0.75, got {ct_r:.3f}"


def test_split_conformal_and_unattainable_alpha() -> None:
    """Verify finite-sample SplitConformalInterval exchangeability and small-n guard."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(300, 5))
    beta = np.array([1.5, -1.0, 0.5, 0.0, 0.0])
    y = x @ beta + rng.normal(0.0, 0.5, size=300)

    tr, cal, te = slice(0, 60), slice(60, 120), slice(120, 300)
    reg = Ridge(alpha=1.0).fit(x[tr], y[tr])
    # Identical mean and constant/leverage scale function used on BOTH cal and test
    cal_mu = reg.predict(x[cal])
    te_mu = reg.predict(x[te])
    cal_sc = np.sqrt(1.0 + np.sum(x[cal] ** 2, axis=1))
    te_sc = np.sqrt(1.0 + np.sum(x[te] ** 2, axis=1))

    sc_conf = SplitConformalInterval(alpha=0.10).calibrate(cal_mu, cal_sc, y[cal])
    iv = sc_conf.predict_interval(te_mu, te_sc)
    cov = float(np.mean((y[te] >= iv.lower_bound) & (y[te] <= iv.upper_bound)))
    assert cov >= 0.85, f"Expected split conformal coverage >= 0.85, got {cov:.3f}"

    # With n_cal = 10 and alpha = 0.05, ceil(11 * 0.95) = 11 > 10 -> must return infinite bounds!
    tiny_conf = SplitConformalInterval(alpha=0.05).calibrate(cal_mu[:10], cal_sc[:10], y[cal][:10])
    tiny_iv = tiny_conf.predict_interval(te_mu[:5], te_sc[:5])
    assert not np.any(tiny_iv.is_finite)


def test_jackknife_plus_coverage() -> None:
    """Verify Barber et al. (2021) Jackknife+ coverage at k = 16 without sample splitting."""
    rng = np.random.default_rng(23)
    x = rng.normal(size=(216, 6))
    w = np.array([2.0, -1.5, 0.8, 0.0, 0.0, 0.0])
    y = x @ w + rng.normal(0.0, 0.4, size=216)

    def fit_pred(tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray) -> np.ndarray:
        return Ridge(alpha=2.0).fit(tr_x, tr_y).predict(te_x)

    jk = JackknifePlusInterval(alpha=0.10).fit(x[:16], y[:16], fit_pred)
    iv = jk.predict_interval(x[16:])
    assert np.all(iv.is_finite)
    cov = float(np.mean((y[16:] >= iv.lower_bound) & (y[16:] <= iv.upper_bound)))
    assert cov >= 0.82, f"Expected Jackknife+ coverage >= 0.82, got {cov:.3f}"


def test_active_selector_runs_with_biological_prior() -> None:
    rng = np.random.default_rng(3)
    sim = np.eye(30) * 0.5 + 0.5
    bio = rng.normal(size=(30, 40))
    sel = select_anchors_joint_logdet(sim, bio, k=8, alpha_bio=0.5)
    assert len(sel) == 8 and len(set(sel)) == 8


if __name__ == "__main__":
    test_cross_tissue_subspace_rotation()
    test_split_conformal_and_unattainable_alpha()
    test_jackknife_plus_coverage()
    test_active_selector_runs_with_biological_prior()
    print("ALL PYTEST VERIFICATION CHECKS PASSED.")
