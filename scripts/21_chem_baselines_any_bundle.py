"""Matched-budget chemistry baselines (Tanimoto k-NN, Morgan Ridge) for ANY benchmark bundle, via src/audit/evaluate.

    python scripts/21_chem_baselines_any_bundle.py --bundle benchmarks/cellarity_primary [--k 8,16,32,64]
Writes results/summary_<bundle>_chem_baselines.json (per-lineage + pooled, compound-aggregated, % of ceiling).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.active_selection.anchor_selector import select_anchors_random
from src.audit.diagnostics import rowwise_pearson_delta
from src.audit.evaluate import load_benchmark
from src.splits.scaffold_cliffs import compute_chemical_fingerprints, tanimoto_similarity_matrix


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", required=True); ap.add_argument("--k", default="8,16,32,64"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); b = load_benchmark(a.bundle)
    drugs = sorted(b.smiles); fps = compute_chemical_fingerprints([b.smiles[d] for d in drugs], 1024); sim = tanimoto_similarity_matrix(fps); d2i = {d: i for i, d in enumerate(drugs)}
    cts = np.array(b.cell_types); comps = np.array(b.compounds); rows = []
    for ct in sorted(set(cts)):
        ci = np.where(cts == ct)[0]; d2s = {comps[i]: i for i in ci}; q75 = float(np.nanquantile(b.activity_norm[ci], 0.75))
        for fname, spec in b.cv_folds.items():
            cal = [d for d in spec["calibration_pool"] if d in d2s]; te = [d for d in spec["test_compounds"] if d in d2s]
            if len(te) < 3 or len(cal) < 8: continue
            cs = np.array([d2s[d] for d in cal]); ts = np.array([d2s[d] for d in te]); cf = np.array([d2i[d] for d in cal]); tf = np.array([d2i[d] for d in te])
            y_res = b.lfc[ts] - b.lfc[cs].mean(0, keepdims=True); active = b.activity_norm[ts] >= q75
            for k in [int(x) for x in a.k.split(",")]:
                if k > len(cal): continue
                loc = np.array(select_anchors_random(len(cal), k=k, seed=int(fname.split("_")[-1]) + 100 * k)); y_anc = b.lfc[cs[loc]]; mu = y_anc.mean(0, keepdims=True)
                w = np.exp(sim[np.ix_(tf, cf[loc])] / 0.15); w /= w.sum(1, keepdims=True)
                preds = {"Tanimoto_kNN": w @ (y_anc - mu), "Morgan_Ridge": Ridge(alpha=20.0).fit(fps[cf[loc]], y_anc - mu).predict(fps[tf]), "AnchorMean_only": np.zeros_like(y_res)}
                for m, p in preds.items():
                    r_all = rowwise_pearson_delta(p, y_res, 0); r50 = rowwise_pearson_delta(p, y_res, 50)
                    for j, d in enumerate(te):
                        rows.append({"cell_type": ct, "fold": fname, "k": k, "method": m, "compound": d, "is_active_q4": bool(active[j]), "pearson_all": float(r_all[j]), "pearson_top50": float(r50[j]), "ceiling_top50": b.ceiling_top50.get(ct, np.nan)})
    df = pd.DataFrame(rows); out = {"bundle": b.name, "n_rows": int(len(df))}
    def summ(sub, label):
        comp = sub.groupby(["k", "method", "compound"])[["pearson_all", "pearson_top50"]].mean().reset_index()
        g = comp.groupby(["k", "method"])[["pearson_all", "pearson_top50"]].mean().round(4).reset_index(); g["n_compounds"] = comp.groupby(["k", "method"]).size().values
        ceil = float(sub["ceiling_top50"].mean()); g["ceiling_top50"] = round(ceil, 4); g["pct_ceiling_top50"] = (100 * g["pearson_top50"] / ceil).round(1)
        out[label] = json.loads(g.to_json(orient="records"))
    summ(df, "pooled_all_lineages"); summ(df[df.is_active_q4], "pooled_active_q4")
    for ct, sub in df.groupby("cell_type"):
        summ(sub, f"lineage:{ct}"); summ(sub[sub.is_active_q4], f"lineage_active_q4:{ct}")
    outp = Path(a.out or f"results/summary_{b.name}_chem_baselines.json"); outp.write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out["pooled_active_q4"]).to_string(index=False)); print("->", outp)


if __name__ == "__main__":
    main()
