"""Stability of greedy log-det anchor designs (chem-only vs chem+CellGemma-prior) under kernel jitter.

Greedy MAP-DPP selection is chaotic under near-ties: machine-level BLAS differences changed the selected
panels between the GPU box and a laptop. To report the design comparison honestly we jitter the input
kernels with N(0, sigma^2) noise over 20 draws and report mean +/- SD of Tanimoto k-NN (k anchors) on the
high-signal active slice, alongside 20 random draws. Outputs results/summary_op3_anchor_design_stability.json.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.active_selection.anchor_selector import select_anchors_joint_logdet, select_anchors_random
from src.audit.diagnostics import rowwise_pearson_delta, paired_compound_audit
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, tanimoto_similarity_matrix

HI = ("Myeloid cells", "T cells CD4+")

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n_draws", type=int, default=20); ap.add_argument("--sigma", type=float, default=1e-4)
    ap.add_argument("--priors", default="results/op3_cellgemma_bf16_priors.npz"); ap.add_argument("--out", default="results/summary_op3_anchor_design_stability.json")
    a = ap.parse_args()
    bd = Path("benchmarks/op3_pbmc"); z = np.load(bd / "op3_pseudobulk_lfc.npz", allow_pickle=True); sp = json.loads((bd / "splits_and_ceiling.json").read_text())
    keys = [str(s) for s in z["sample_keys"]]; cts = np.array([str(s) for s in z["sample_cell_types"]]); comps = np.array([str(s) for s in z["sample_compounds"]])
    lfc = z["lfc_matrix"].astype(np.float32); act = z["sample_d12_activity_norm"].astype(np.float32)
    drugs = sp["unique_compounds"]; fps = compute_chemical_fingerprints([sp["compound_to_smiles"][d] for d in drugs], 1024); sim = tanimoto_similarity_matrix(fps); d2i = {d: i for i, d in enumerate(drugs)}
    pz = np.load(a.priors, allow_pickle=True); pk = [str(k) for k in pz["sample_keys"]]; order = [pk.index(k) for k in keys]
    raw = pz["signed_prob_diff"][order].astype(np.float32); sc = np.maximum(np.percentile(np.abs(raw), 99, axis=1, keepdims=True), 1e-6)
    cp = np.arcsinh(raw / sc); prior = (cp - cp.mean(1, keepdims=True)) / np.maximum(cp.std(1, keepdims=True), 1e-6)
    rows = []
    for ct in HI:
        ci = np.where(cts == ct)[0]; d2s = {comps[i]: i for i in ci}; q75 = float(np.nanquantile(act[ci], 0.75))
        for fname, spec in sp["cv_folds"].items():
            cal = [d for d in spec["calibration_pool"] if d in d2s]; te = [d for d in spec["test_compounds"] if d in d2s]
            cs = np.array([d2s[d] for d in cal]); ts = np.array([d2s[d] for d in te]); cf = np.array([d2i[d] for d in cal]); tf = np.array([d2i[d] for d in te])
            y_te_res = lfc[ts] - lfc[cs].mean(0, keepdims=True); active = act[ts] >= q75
            S = sim[np.ix_(cf, cf)]; P = prior[cs]
            for k in (8, 16, 32, 64):
                for draw in range(a.n_draws):
                    rng = np.random.default_rng(1000 * draw + k)
                    Sj = S + rng.normal(0, a.sigma, S.shape); Sj = 0.5 * (Sj + Sj.T); Pj = P + rng.normal(0, a.sigma, P.shape)
                    designs = {"random": select_anchors_random(len(cal), k, seed=10000 * draw + 37 * int(fname[-1]) + k),
                               "chem_only_logdet": select_anchors_joint_logdet(Sj, Sj, k, alpha_bio=0.0),
                               "chem_bio_logdet": select_anchors_joint_logdet(Sj, Pj, k, alpha_bio=0.5)}
                    for dname, loc in designs.items():
                        loc = np.array(loc); y_anc = lfc[cs[loc]]; mu = y_anc.mean(0, keepdims=True)
                        w = np.exp(sim[np.ix_(tf, cf[loc])] / 0.15); w /= w.sum(1, keepdims=True)
                        r50 = rowwise_pearson_delta(w @ (y_anc - mu), y_te_res, 50)
                        for j, d in enumerate(te):
                            if active[j]:
                                rows.append({"cell_type": ct, "fold": fname, "k": k, "draw": draw, "design": dname, "compound": d, "r50": float(r50[j])})
    df = pd.DataFrame(rows)
    per_draw = df.groupby(["k", "draw", "design", "compound"])["r50"].mean().groupby(["k", "draw", "design"]).mean().reset_index()
    summ = per_draw.groupby(["k", "design"])["r50"].agg(["mean", "std", "min", "max"]).round(4).reset_index()
    tests = []
    for k in (8, 16, 32, 64):
        cm = df[(df.k == k)].groupby(["design", "compound"])["r50"].mean().unstack(0)
        for pair in (("chem_only_logdet", "random"), ("chem_bio_logdet", "chem_only_logdet")):
            tests.append({"k": k, "a": pair[0], "b": pair[1], **paired_compound_audit(cm[pair[0]].to_numpy(), cm[pair[1]].to_numpy())})
    out = {"n_draws": a.n_draws, "kernel_jitter_sigma": a.sigma, "summary_high_signal_active_top50": json.loads(summ.to_json(orient="records")), "paired_compound_tests_mean_over_draws": tests}
    Path(a.out).write_text(json.dumps(out, indent=2)); print(summ.to_string(index=False)); print(pd.DataFrame(tests)[["k", "a", "b", "mean_diff", "ci95_low", "ci95_high", "paired_t_pvalue"]].to_string(index=False))

if __name__ == "__main__":
    main()
