"""Score LoRA-fine-tuned CellGemma rollouts on one OP3 fold against the base model and chemistry (CPU).

Mirrors scripts/04_evaluate_calm_cell.py exactly for the chosen fold and anchor budget: same calibration
pool / test split, same random anchor draw (seed = fold_idx + 100*k), fold-strict true residuals
(test LFC minus calibration-pool mean), and predictions scored as `pred - anchor_mean_shift` (04's
convention) plus a test-centered variant (prediction minus its own within-lineage mean over the test
rows, i.e. drug-specific signal only). Compares, on identical rows:
  * LoRA CellGemma (parse / tahoe decoders)      from --lora_priors
  * Base CellGemma zero-shot (parse / tahoe)      from --base_priors
  * Tanimoto k-NN (tau=0.15) and Morgan Ridge (alpha=20) on the same k anchors
Outputs a small JSON (compound-aggregated means, paired tests) and a per-row CSV.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.active_selection.anchor_selector import select_anchors_random
from src.audit.diagnostics import paired_compound_audit, rowwise_pearson_delta
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, tanimoto_similarity_matrix

HI = ("Myeloid cells", "T cells CD4+")


def load_priors(path: Path, sample_keys):
    z = np.load(path, allow_pickle=True)
    keys = [str(k) for k in z["sample_keys"]]
    idx = {k: i for i, k in enumerate(keys)}
    order = np.array([idx[k] for k in sample_keys])
    done = z["done_mask"].astype(bool)[order] if "done_mask" in z else np.ones(len(order), bool)
    return {"parse": z["parse_rollout_lfc"][order].astype(np.float32),
            "tahoe": z["rollout_lfc"][order].astype(np.float32), "done": done}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    ap.add_argument("--lora_priors", required=True)
    ap.add_argument("--base_priors", default="results/op3_cellgemma_bf16_priors.npz")
    ap.add_argument("--fold", default="fold_0"); ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--min_test_drugs", type=int, default=5)
    ap.add_argument("--out", default="results/summary_op3_lora_fold0_k64.json")
    a = ap.parse_args()
    bd = Path(a.benchmark_dir)
    z = np.load(bd / "op3_pseudobulk_lfc.npz", allow_pickle=True); sp = json.loads((bd / "splits_and_ceiling.json").read_text())
    keys = [str(s) for s in z["sample_keys"]]; cts = np.array([str(s) for s in z["sample_cell_types"]]); comps = np.array([str(s) for s in z["sample_compounds"]])
    lfc = z["lfc_matrix"].astype(np.float32); act = z["sample_d12_activity_norm"].astype(np.float32)
    drugs = sp["unique_compounds"]; fps = compute_chemical_fingerprints([sp["compound_to_smiles"][d] for d in drugs], 1024)
    sim = tanimoto_similarity_matrix(fps); d2i = {d: i for i, d in enumerate(drugs)}
    lora = load_priors(Path(a.lora_priors), keys); base = load_priors(Path(a.base_priors), keys)
    spec = sp["cv_folds"][a.fold]; fold_idx = int(a.fold.split("_")[-1])
    rows = []
    for ct in sorted(set(cts)):
        ci = np.where(cts == ct)[0]; d2s = {comps[i]: i for i in ci}; q75 = float(np.nanquantile(act[ci], 0.75))
        cal = [d for d in spec["calibration_pool"] if d in d2s]; te = [d for d in spec["test_compounds"] if d in d2s and lora["done"][d2s[d]]]
        if len(te) < a.min_test_drugs or len(cal) < 8:
            continue
        cs = np.array([d2s[d] for d in cal]); ts = np.array([d2s[d] for d in te]); cf = np.array([d2i[d] for d in cal]); tf = np.array([d2i[d] for d in te])
        loc = np.array(select_anchors_random(len(cal), k=a.k, seed=fold_idx + 100 * a.k)); anc_s, anc_f = cs[loc], cf[loc]
        y_anc = lfc[anc_s]; mu_anc = y_anc.mean(0, keepdims=True); y_te_res = lfc[ts] - lfc[cs].mean(0, keepdims=True); active = act[ts] >= q75
        preds = {}
        w = np.exp(sim[np.ix_(tf, anc_f)] / 0.15); w /= w.sum(1, keepdims=True); preds["Tanimoto_kNN_k64"] = w @ y_anc - mu_anc
        preds["Morgan_Ridge_k64"] = Ridge(alpha=20.0).fit(fps[anc_f], y_anc).predict(fps[tf]) - mu_anc
        for name, P in (("LoRA", lora), ("Base", base)):
            for dec in ("parse", "tahoe"):
                p = P[dec][ts]
                preds[f"CellGemma_{name}_{dec}_minusAnchorMean"] = p - mu_anc
                preds[f"CellGemma_{name}_{dec}_testCentered"] = p - p.mean(0, keepdims=True)
        for m, pr in preds.items():
            r_all = rowwise_pearson_delta(pr, y_te_res, 0); r50 = rowwise_pearson_delta(pr, y_te_res, 50)
            for j, d in enumerate(te):
                rows.append({"cell_type": ct, "compound": d, "is_active_q4": bool(active[j]), "method": m, "pearson_all": float(r_all[j]), "pearson_top50": float(r50[j])})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no scorable rows (are the LoRA priors for this fold complete?)")
    out = {"fold": a.fold, "k": a.k, "n_rows_per_method": int(len(df) / df["method"].nunique())}
    for label, sub in (("high_signal_myeloid_cd4_active_q4", df[df.cell_type.isin(HI) & df.is_active_q4]), ("all_lineages", df)):
        comp = sub.groupby(["method", "compound"])[["pearson_all", "pearson_top50"]].mean()
        out[label] = {m: {"n_compounds": int(len(g)), "pearson_all": round(float(g["pearson_all"].mean()), 4), "pearson_top50": round(float(g["pearson_top50"].mean()), 4)} for m, g in comp.groupby(level=0)}
        piv = comp["pearson_top50"].unstack(0)
        tests = {}
        for a_, b_ in (("CellGemma_LoRA_parse_testCentered", "CellGemma_Base_parse_testCentered"), ("CellGemma_LoRA_tahoe_testCentered", "CellGemma_Base_tahoe_testCentered"),
                       ("CellGemma_LoRA_parse_minusAnchorMean", "CellGemma_Base_parse_minusAnchorMean"), ("CellGemma_LoRA_tahoe_minusAnchorMean", "CellGemma_Base_tahoe_minusAnchorMean"),
                       ("CellGemma_LoRA_parse_testCentered", "Tanimoto_kNN_k64"), ("CellGemma_LoRA_tahoe_testCentered", "Tanimoto_kNN_k64"), ("CellGemma_LoRA_tahoe_minusAnchorMean", "Tanimoto_kNN_k64")):
            if a_ in piv and b_ in piv:
                sub2 = piv[[a_, b_]].dropna()
                if len(sub2) >= 5:
                    tests[f"{a_}__vs__{b_}"] = paired_compound_audit(sub2[a_].to_numpy(), sub2[b_].to_numpy())
        out[f"{label}_paired_tests_top50"] = tests
    Path(a.out).write_text(json.dumps(out, indent=2)); df.to_csv(str(Path(a.out).with_suffix(".rows.csv")), index=False)
    hs = out["high_signal_myeloid_cd4_active_q4"]
    print(f"{'method':48s} n   all     top50")
    for m, v in sorted(hs.items(), key=lambda kv: -kv[1]["pearson_top50"]):
        print(f"{m:48s} {v['n_compounds']:3d} {v['pearson_all']:.3f}  {v['pearson_top50']:.3f}")


if __name__ == "__main__":
    main()
