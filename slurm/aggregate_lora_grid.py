"""Aggregate per-(k, seed, fold) LoRA scoring JSONs into one grid summary (mean +/- SD across folds and seeds)."""
import argparse, glob, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--results_dir", default="results"); ap.add_argument("--out", default="results/summary_op3_lora_grid.json")
a = ap.parse_args()
cells = defaultdict(lambda: defaultdict(list))  # (k, slice, method) -> metric -> values
for f in glob.glob(f"{a.results_dir}/summary_op3_lora_k*_fold_*.json"):
    m = re.search(r"_k(\d+)(?:_seed(\d+))?_fold_(\d)\.json$", f)
    if not m:
        continue
    k = int(m.group(1)); d = json.load(open(f))
    for sl in ("high_signal_myeloid_cd4_active_q4", "all_lineages"):
        for meth, v in d.get(sl, {}).items():
            cells[(k, sl, meth)]["pearson_top50"].append(v["pearson_top50"]); cells[(k, sl, meth)]["pearson_all"].append(v["pearson_all"])
out = []
for (k, sl, meth), mets in sorted(cells.items()):
    out.append({"k": k, "slice": sl, "method": meth, "n_runs": len(mets["pearson_top50"]),
                "pearson_top50_mean": round(float(np.mean(mets["pearson_top50"])), 4), "pearson_top50_sd": round(float(np.std(mets["pearson_top50"], ddof=1)), 4) if len(mets["pearson_top50"]) > 1 else None,
                "pearson_all_mean": round(float(np.mean(mets["pearson_all"])), 4)})
Path(a.out).write_text(json.dumps(out, indent=1))
for r in out:
    if r["slice"].startswith("high") and ("LoRA" in r["method"] or "kNN" in r["method"]) and "testCentered" in r["method"] or r["method"].startswith("Tanimoto"):
        print(f"k={r['k']:3d} {r['method']:45s} n={r['n_runs']:2d} top50={r['pearson_top50_mean']:.3f} ± {r['pearson_top50_sd']}")
