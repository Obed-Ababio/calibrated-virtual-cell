"""Unit tests for formal donor noise-ceiling and variance-decomposition diagnostics."""

import numpy as np

from src.audit.diagnostics import (
    decompose_prediction_variance,
    estimate_donor_noise_ceiling,
    holm_bonferroni,
    paired_compound_audit,
)


def test_donor_noise_ceiling_recovers_noiseless_and_noisy_regimes() -> None:
    rng = np.random.default_rng(0)
    signal = rng.normal(0.0, 1.0, size=(1, 40, 100))
    # Identical donors -> ceiling should be ~1.0
    noiseless = np.repeat(signal, 3, axis=0)
    res_clean = estimate_donor_noise_ceiling(noiseless, top_de_k=20)
    assert res_clean.r_lodo_all > 0.99
    assert res_clean.r_oracle_kdonor_all > 0.99

    # Pure independent noise across donors -> ceiling ~0.0
    pure_noise = rng.normal(0.0, 1.0, size=(3, 40, 100))
    res_noise = estimate_donor_noise_ceiling(pure_noise, top_de_k=20)
    assert abs(res_noise.r_lodo_all) < 0.08


def test_variance_decomposition_exact_energy_identity() -> None:
    rng = np.random.default_rng(7)
    shared = rng.normal(0.0, 2.0, size=(1, 80))
    resid = rng.normal(0.0, 0.5, size=(30, 80))
    pred = shared + resid
    true = -shared + rng.normal(0.0, 0.5, size=(30, 80))
    out = decompose_prediction_variance(pred, true, top_de_k=20)
    assert out["shared_energy_fraction"] > 0.85
    assert out["shared_vs_true_mean_corr"] < -0.90
    assert abs(out["drug_specific_residual_all"]) < 0.15


def test_holm_bonferroni_and_paired_audit() -> None:
    adj = holm_bonferroni([0.001, 0.02, 0.04, 0.5])
    assert np.allclose(adj, [0.004, 0.06, 0.08, 0.5])
    a = np.linspace(0.2, 0.5, 40)
    b = np.linspace(0.0, 0.1, 40)
    res = paired_compound_audit(a, b, n_boot=500, seed=1)
    assert res["mean_diff"] > 0.25
    assert res["paired_t_pvalue"] < 1e-10
