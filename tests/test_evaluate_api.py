"""Tests for the single-entry scoring API and a headline-number reproduction from shipped artifacts."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.active_selection.anchor_selector import select_anchors_random
from src.audit.evaluate import evaluate_predictions, load_benchmark
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, tanimoto_similarity_matrix

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "op3_pbmc"


@pytest.fixture(scope="module")
def op3():
    if not (BENCH / "op3_pseudobulk_lfc.npz").exists():
        pytest.skip("benchmark bundle not present")
    return load_benchmark(BENCH)


def test_oracle_and_noise_bounds(op3) -> None:
    oracle = evaluate_predictions(op3, op3.lfc)
    pooled = next(r for r in oracle["summary"] if r["slice"] == "pooled_all_lineages" and r["variant"] == "model_centered")
    assert pooled["pearson_top50"] > 0.999
    noise = evaluate_predictions(op3, np.random.default_rng(0).normal(size=op3.lfc.shape).astype(np.float32))
    pooled_n = next(r for r in noise["summary"] if r["slice"] == "pooled_all_lineages" and r["variant"] == "model_centered")
    assert abs(pooled_n["pearson_top50"]) < 0.05
    assert all(np.isfinite(r["ceiling_top50"]) for r in oracle["summary"])


def test_headline_tanimoto_knn_k64_reproduces_from_bundle(op3) -> None:
    """Re-derive the pre-specified k=64 Tanimoto k-NN reference (high-signal active slice, top-50 r ~ 0.35)
    from the shipped bundle using the same fold seeds as scripts/04_evaluate_calm_cell.py."""
    drugs = json.loads((BENCH / "splits_and_ceiling.json").read_text())
    uniq = drugs["unique_compounds"]
    fps = compute_chemical_fingerprints([drugs["compound_to_smiles"][d] for d in uniq], n_bits=1024)
    sim = tanimoto_similarity_matrix(fps)
    d2i = {d: i for i, d in enumerate(uniq)}
    cts = np.array(op3.cell_types)
    comps = np.array(op3.compounds)
    scores = []
    for ct in ("Myeloid cells", "T cells CD4+"):
        ci = np.where(cts == ct)[0]
        d2s = {comps[i]: i for i in ci}
        q75 = float(np.nanquantile(op3.activity_norm[ci], 0.75))
        for fname, spec in op3.cv_folds.items():
            cal = [d for d in spec["calibration_pool"] if d in d2s]
            te = [d for d in spec["test_compounds"] if d in d2s]
            loc = select_anchors_random(len(cal), k=64, seed=int(fname.split("_")[-1]) + 100 * 64)
            anc = np.array([d2s[cal[i]] for i in loc])
            anc_f = np.array([d2i[cal[i]] for i in loc])
            tes = np.array([d2s[d] for d in te])
            te_f = np.array([d2i[d] for d in te])
            y_anc = op3.lfc[anc]
            w = np.exp(sim[np.ix_(te_f, anc_f)] / 0.15)
            w /= w.sum(axis=1, keepdims=True)
            pred_res = w @ (y_anc - y_anc.mean(axis=0, keepdims=True))
            true_res = op3.lfc[tes] - op3.lfc[[d2s[d] for d in cal]].mean(axis=0, keepdims=True)
            active = op3.activity_norm[tes] >= q75
            for j in np.where(active)[0]:
                t = true_res[j]
                top = np.argsort(np.abs(t))[::-1][:50]
                a, b = pred_res[j][top] - pred_res[j][top].mean(), t[top] - t[top].mean()
                scores.append((te[j], float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))))
    # row-level mean (the paper's row-averaged reference is 0.350 on 74 active fold rows)
    row_mean = float(np.mean([s for _, s in scores]))
    assert 0.33 < row_mean < 0.37, row_mean
