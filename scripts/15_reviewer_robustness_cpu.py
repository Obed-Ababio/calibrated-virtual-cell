"""Reviewer-robustness audit on OP3 (CPU only; identical folds and anchor seeds to 04_evaluate_calm_cell.py).

Addresses four reviewer concerns from docs/PUBLICATION_PLAN.md:
  2.1  Fair few-shot use of CellGemma: Ridge / kernel probes from the model's own 3,000-dim
       representations (2-step logit prior, Parse-decoder LFC, Tahoe-decoder LFC) to primary-tissue
       residuals, i.e. the apples-to-apples analogue of Morgan Ridge / Tanimoto k-NN, plus a k-NN
       that uses CellGemma-prior cosine similarity in place of chemical Tanimoto similarity.
  2.4  Hyperparameter provenance: sensitivity grid over Tanimoto temperature tau and Ridge alpha,
       and nested leave-one-anchor-out selection of both (no test-fold information used).
  2.7  Metric robustness: all-gene Pearson, top-50 Pearson, all-gene Spearman, DE-recall@50
       (overlap of predicted vs. true top-50 |residual| genes) and sign accuracy on true top-50.
  2.9  Seed variance: every headline number is repeated over 20 random anchor seeds.

Outputs results/summary_op3_reviewer_robustness.json and a long-format CSV of per-row scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.active_selection.anchor_selector import select_anchors_random  # noqa: E402
from src.audit.diagnostics import paired_compound_audit, holm_bonferroni  # noqa: E402
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, tanimoto_similarity_matrix  # noqa: E402

HIGH_SIGNAL_CTS = ("Myeloid cells", "T cells CD4+")
TAU_GRID = (0.05, 0.10, 0.15, 0.30, 0.50, 1.00)
ALPHA_GRID = (1.0, 5.0, 20.0, 100.0, 500.0)
PROBE_ALPHA_GRID = (10.0, 100.0, 1000.0, 10000.0)
TOP_K = 50


# ----------------------------------------------------------------------------- metrics
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ac, bc = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(ac @ bc / den) if den > 1e-8 else 0.0


def score_rows(pred_res: np.ndarray, true_res: np.ndarray) -> Dict[str, np.ndarray]:
    n = true_res.shape[0]
    out = {m: np.zeros(n) for m in ("pearson_all", "pearson_top50", "spearman_all", "de_recall50", "sign_acc_top50")}
    for i in range(n):
        t, p = true_res[i], pred_res[i]
        out["pearson_all"][i] = _corr(p, t)
        out["spearman_all"][i] = float(stats.spearmanr(p, t).correlation) if np.std(p) > 0 else 0.0
        t_top = np.argsort(np.abs(t))[::-1][:TOP_K]
        p_top = np.argsort(np.abs(p))[::-1][:TOP_K]
        out["pearson_top50"][i] = _corr(p[t_top], t[t_top])
        out["de_recall50"][i] = len(set(t_top.tolist()) & set(p_top.tolist())) / TOP_K
        out["sign_acc_top50"][i] = float(np.mean(np.sign(p[t_top]) == np.sign(t[t_top])))
    return out


# ----------------------------------------------------------------------------- predictors
def knn_predict(sim_q_anc: np.ndarray, y_anc: np.ndarray, tau: float) -> np.ndarray:
    w = np.exp(sim_q_anc / tau)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return w @ y_anc


def ridge_predict(x_anc: np.ndarray, y_anc: np.ndarray, x_q: np.ndarray, alpha: float) -> np.ndarray:
    return Ridge(alpha=alpha).fit(x_anc, y_anc).predict(x_q)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return an @ bn.T


def nested_select(candidates: List[Tuple[str, float]], fit_pred, x_anc, y_anc, extra=None) -> Tuple[str, float]:
    """Leave-one-anchor-out selection using mean all-gene Pearson on the anchors only."""
    k = len(y_anc)
    best, best_score = candidates[0], -np.inf
    for cand in candidates:
        scores = []
        for j in range(k):
            tr = np.array([i for i in range(k) if i != j])
            pred = fit_pred(cand[1], tr, j)
            scores.append(_corr(pred, y_anc[j] - y_anc[tr].mean(axis=0)))
        s = float(np.mean(scores))
        if s > best_score:
            best, best_score = cand, s
    return best


# ----------------------------------------------------------------------------- main loop
def run(benchmark_dir: Path, priors_path: Path, k_values: List[int], n_seeds: int) -> Tuple[pd.DataFrame, Dict]:
    data = np.load(benchmark_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((benchmark_dir / "splits_and_ceiling.json").read_text())
    sample_keys = [str(s) for s in data["sample_keys"]]
    cell_types = [str(s) for s in data["sample_cell_types"]]
    compounds = [str(s) for s in data["sample_compounds"]]
    lfc_all = data["lfc_matrix"].astype(np.float32)
    d12_norm = data["sample_d12_activity_norm"].astype(np.float32)

    uniq_drugs = splits["unique_compounds"]
    drug_fps = compute_chemical_fingerprints([splits["compound_to_smiles"][d] for d in uniq_drugs], n_bits=1024)
    drug_sim = tanimoto_similarity_matrix(drug_fps)
    drug_to_idx = {d: i for i, d in enumerate(uniq_drugs)}

    p_npz = np.load(priors_path, allow_pickle=True)
    p_keys = [str(k) for k in p_npz["sample_keys"]]
    order = [p_keys.index(k) for k in sample_keys]
    raw_prob = p_npz["signed_prob_diff"][order].astype(np.float32)
    scale_p = np.maximum(np.percentile(np.abs(raw_prob), 99, axis=1, keepdims=True), 1e-6)
    comp = np.arcsinh(raw_prob / scale_p)
    logit_prior = (comp - comp.mean(axis=1, keepdims=True)) / np.maximum(comp.std(axis=1, keepdims=True), 1e-6)
    parse_lfc = p_npz["parse_rollout_lfc"][order].astype(np.float32)
    tahoe_lfc = p_npz["rollout_lfc"][order].astype(np.float32)
    reps = {"logit": logit_prior, "parse": parse_lfc, "tahoe": tahoe_lfc}

    rows: List[Dict] = []
    nested_choices: List[Dict] = []
    for ct in sorted(set(cell_types)):
        ct_idx = np.where(np.array(cell_types) == ct)[0]
        ct_drug_to_sample = {compounds[i]: i for i in ct_idx}
        norms = d12_norm[ct_idx]
        q75 = float(np.nanquantile(norms, 0.75))
        for fold_name, spec in splits["cv_folds"].items():
            cal_pool = [d for d in spec["calibration_pool"] if d in ct_drug_to_sample]
            test_drugs = [d for d in spec["test_compounds"] if d in ct_drug_to_sample]
            if len(test_drugs) < 5 or len(cal_pool) < 8:
                continue
            cal_s = np.array([ct_drug_to_sample[d] for d in cal_pool])
            te_s = np.array([ct_drug_to_sample[d] for d in test_drugs])
            cal_f = np.array([drug_to_idx[d] for d in cal_pool])
            te_f = np.array([drug_to_idx[d] for d in test_drugs])
            y_te_res = lfc_all[te_s] - lfc_all[cal_s].mean(axis=0, keepdims=True)
            te_active = d12_norm[te_s] >= q75
            for k in k_values:
                if k > len(cal_pool):
                    continue
                for seed_i in range(n_seeds):
                    # seed_i == 0 reproduces the 04 reference draw exactly; others follow 05's 20-seed recipe
                    fold_idx = int(fold_name.split("_")[-1])
                    seed = fold_idx + 100 * k if seed_i == 0 else 10000 * seed_i + 37 * fold_idx + k
                    loc = select_anchors_random(len(cal_pool), k=k, seed=seed)
                    anc_s, anc_f = cal_s[loc], cal_f[loc]
                    y_anc = lfc_all[anc_s]
                    mu = y_anc.mean(axis=0, keepdims=True)
                    y_anc_res = y_anc - mu
                    x_anc, x_te = drug_fps[anc_f], drug_fps[te_f]
                    sim_q = drug_sim[np.ix_(te_f, anc_f)]
                    sim_aa = drug_sim[np.ix_(anc_f, anc_f)]

                    preds: Dict[str, np.ndarray] = {}
                    # --- chemistry sensitivity grids
                    for tau in TAU_GRID:
                        preds[f"Tanimoto_kNN_tau{tau:g}"] = knn_predict(sim_q, y_anc_res, tau)
                    for a in ALPHA_GRID:
                        preds[f"Morgan_Ridge_alpha{a:g}"] = ridge_predict(x_anc, y_anc_res, x_te, a)
                    # --- nested selection (anchors only)
                    tau_sel = nested_select(
                        [("tau", t) for t in TAU_GRID],
                        lambda t, tr, j: knn_predict(sim_aa[j][tr][None, :], y_anc[tr] - y_anc[tr].mean(axis=0), t)[0],
                        x_anc, y_anc,
                    )[1]
                    alpha_sel = nested_select(
                        [("alpha", a) for a in ALPHA_GRID],
                        lambda a, tr, j: ridge_predict(x_anc[tr], y_anc[tr] - y_anc[tr].mean(axis=0), x_anc[j][None, :], a)[0],
                        x_anc, y_anc,
                    )[1]
                    preds["Tanimoto_kNN_nestedCV"] = knn_predict(sim_q, y_anc_res, tau_sel)
                    preds["Morgan_Ridge_nestedCV"] = ridge_predict(x_anc, y_anc_res, x_te, alpha_sel)
                    nested_choices.append({"cell_type": ct, "fold": fold_name, "k": k, "seed": seed_i, "tau": tau_sel, "alpha": alpha_sel})
                    # --- CellGemma representation probes (same k anchors, same targets)
                    for rname, R in reps.items():
                        r_anc, r_te = R[anc_s], R[te_s]
                        r_anc_c = r_anc - r_anc.mean(axis=0, keepdims=True)
                        r_te_c = r_te - r_anc.mean(axis=0, keepdims=True)
                        for a in PROBE_ALPHA_GRID:
                            preds[f"CellGemma_{rname}_RidgeProbe_alpha{a:g}"] = ridge_predict(r_anc_c, y_anc_res, r_te_c, a)
                        a_sel = nested_select(
                            [("alpha", a) for a in PROBE_ALPHA_GRID],
                            lambda a, tr, j: ridge_predict(r_anc_c[tr], y_anc[tr] - y_anc[tr].mean(axis=0), r_anc_c[j][None, :], a)[0],
                            r_anc_c, y_anc,
                        )[1]
                        preds[f"CellGemma_{rname}_RidgeProbe_nestedCV"] = ridge_predict(r_anc_c, y_anc_res, r_te_c, a_sel)
                        # k-NN with CellGemma-prior cosine similarity replacing chemical Tanimoto
                        cs = cosine_sim(r_te, r_anc)
                        preds[f"CellGemma_{rname}_CosineKNN_tau0.15"] = knn_predict(cs, y_anc_res, 0.15)
                        # Zero-shot model-centered (no anchors beyond the mean shift)
                        preds[f"CellGemma_{rname}_ZeroShotCentered"] = r_te - r_anc.mean(axis=0, keepdims=True)
                    # --- does the CellGemma representation add anything on top of chemistry? (prediction-level blend)
                    best_probe = preds["CellGemma_tahoe_RidgeProbe_alpha10"]
                    preds["Blend_kNN0.5+TahoeProbe0.5"] = 0.5 * preds["Tanimoto_kNN_tau0.15"] + 0.5 * best_probe
                    preds["Blend_kNN0.8+TahoeProbe0.2"] = 0.8 * preds["Tanimoto_kNN_tau0.15"] + 0.2 * best_probe
                    preds["Blend_kNN0.5+ParseZeroShot0.5"] = 0.5 * preds["Tanimoto_kNN_tau0.15"] + 0.5 * preds["CellGemma_parse_ZeroShotCentered"]

                    for method, pr in preds.items():
                        sc = score_rows(pr, y_te_res)
                        for qi, d in enumerate(test_drugs):
                            rows.append({"cell_type": ct, "fold": fold_name, "k_anchors": k, "seed": seed_i,
                                         "compound": d, "is_active_q4": bool(te_active[qi]), "method": method,
                                         **{m: float(v[qi]) for m, v in sc.items()}})
    return pd.DataFrame(rows), {"nested_choices": nested_choices}


def summarize(df: pd.DataFrame, extra: Dict) -> Dict:
    metrics = ["pearson_all", "pearson_top50", "spearman_all", "de_recall50", "sign_acc_top50"]
    hi = df[df["cell_type"].isin(HIGH_SIGNAL_CTS) & df["is_active_q4"]]
    out: Dict = {}
    for name, sub in (("high_signal_myeloid_cd4_active_q4", hi), ("all_6_lineages", df)):
        # compound-aggregate within seed, then mean ± sd across seeds
        comp = sub.groupby(["k_anchors", "seed", "method", "compound"])[metrics].mean().reset_index()
        per_seed = comp.groupby(["k_anchors", "seed", "method"])[metrics].mean().reset_index()
        agg = per_seed.groupby(["k_anchors", "method"])[metrics].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg["n_seeds"] = per_seed.groupby(["k_anchors", "method"]).size()
        out[name] = json.loads(agg.reset_index().round(4).to_json(orient="records"))
        # paired tests vs reference Tanimoto k-NN (tau=0.15) on seed 0, compound-level
        tests = []
        ref = comp[(comp["seed"] == 0) & (comp["method"] == "Tanimoto_kNN_tau0.15")]
        for k in sorted(comp["k_anchors"].unique()):
            rk = ref[ref["k_anchors"] == k].set_index("compound")["pearson_top50"]
            pvals, recs = [], []
            for m in sorted(comp["method"].unique()):
                if m == "Tanimoto_kNN_tau0.15":
                    continue
                mk = comp[(comp["seed"] == 0) & (comp["k_anchors"] == k) & (comp["method"] == m)].set_index("compound")["pearson_top50"]
                common = rk.index.intersection(mk.index)
                if len(common) < 10:
                    continue
                aud = paired_compound_audit(mk.loc[common].to_numpy(), rk.loc[common].to_numpy())
                recs.append({"k_anchors": int(k), "method": m, "vs": "Tanimoto_kNN_tau0.15", **aud})
                pvals.append(aud["paired_t_pvalue"])
            if recs:
                adj = holm_bonferroni(pvals)
                for r, pa in zip(recs, adj):
                    r["p_holm_within_k"] = float(pa)
                tests.extend(recs)
        out[f"{name}_paired_vs_knn_seed0"] = tests
    nc = pd.DataFrame(extra["nested_choices"])
    out["nested_cv_selection_frequency"] = {
        "tau": nc.groupby("k")["tau"].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict(orient="index"),
        "alpha": nc.groupby("k")["alpha"].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict(orient="index"),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    ap.add_argument("--priors", default="results/op3_cellgemma_bf16_priors.npz")
    ap.add_argument("--k_values", default="16,64")
    ap.add_argument("--n_seeds", type=int, default=20)
    ap.add_argument("--output_prefix", default="results/summary_op3_reviewer_robustness")
    args = ap.parse_args()
    df, extra = run(Path(args.benchmark_dir), Path(args.priors), [int(x) for x in args.k_values.split(",")], args.n_seeds)
    summary = summarize(df, extra)
    Path(args.output_prefix).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_prefix + ".json").write_text(json.dumps(summary, indent=2))
    df.to_csv(args.output_prefix + "_rows.csv.gz", index=False, compression="gzip")
    hi = pd.DataFrame(summary["high_signal_myeloid_cd4_active_q4"])
    print(hi[hi["k_anchors"] == max(hi["k_anchors"])].sort_values("pearson_top50_mean", ascending=False)
          [["method", "pearson_top50_mean", "pearson_top50_std", "pearson_all_mean", "spearman_all_mean", "de_recall50_mean", "sign_acc_top50_mean"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
