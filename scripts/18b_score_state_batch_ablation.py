"""Score the ST-SE-Tahoe Batch-Covariate Ablation in Native X_state Space (CPU).

Companion to `scripts/18_state_batch_ablation.sh` (PUBLICATION_PLAN.md section 2.5): for every
covariate setting (reference batch `smp_1495`, three other Tahoe wells, and a zeroed batch
embedding) this script scores the zero-shot ST-SE-Tahoe predictions on OP3 PBMCs EXACTLY like
`scripts/08c_score_multimodel_audit.py` does for the paper run:
  - truth  = donor-averaged real SE-600M X_state deltas (op3_overlap18_real_se.h5ad minus
             donor-matched DMSO X_state means from op3_dmso_se.h5ad), per (cell_type, drug)
  - pred   = simulated X_state mean per (cell_type, Tahoe pert key) minus simulated DMSO_TF mean,
             averaged over pert keys of the same drug at the same dose
  - within-cell-type centering of both pred and truth (lineages with >= 3 conditions), then
    Pearson delta on all 2,058 dims and on the top-50 |truth| dims, for doses 0.05 / 0.5 / 5.0 uM,
    on `all_6_celltypes` and `myeloid_and_cd4` slices, plus a PER-LINEAGE table.
  - invariance: for every setting vs the reference, row-wise correlation of the centered predicted
    deltas and the max absolute change of any per-lineage score, so the paper can state that the
    results are covariate-invariant (or not).
Also re-reports the native X_state donor-noise ceiling (same `estimate_donor_noise_ceiling` call).

Output: results/summary_state_batch_ablation.json with one row per (covariate, dose, slice) in
`rows`, `per_lineage_centered_top50`, `invariance_vs_reference`, `x_state_donor_noise_ceiling`.

Usage
  python scripts/18b_score_state_batch_ablation.py                 # after 18_state_batch_ablation.sh
  python scripts/18b_score_state_batch_ablation.py --covariates smp_1495,zeroed --include_paper_run
  python scripts/18b_score_state_batch_ablation.py --dry_run       # synthetic AnnData smoke test
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.diagnostics import estimate_donor_noise_ceiling, rowwise_pearson_delta

LOG = logging.getLogger("ablate18b")
CTRL_LABEL = "[('DMSO_TF', 0.0, 'uM')]"
DOSES = (0.05, 0.5, 5.0)
HIGH_SIGNAL = ("Myeloid cells", "T cells CD4+")


def parse_tahoe_dose(pkey: str) -> float:
    m = re.search(r",\s*([0-9.]+)\s*,\s*['\"]uM['\"]", pkey)
    return float(m.group(1)) if m else -1.0


def load_truth(dmso_path: Path, real_path: Path, matched_json: Path) -> Dict:
    import anndata as ad

    dmso = ad.read_h5ad(dmso_path)
    real = ad.read_h5ad(real_path)
    X_dmso = np.asarray(dmso.obsm["X_state"], dtype=np.float32)
    X_real = np.asarray(real.obsm["X_state"], dtype=np.float32)
    donors = sorted(real.obs["donor_id"].astype(str).unique())
    cts = sorted(dmso.obs["cell_type"].astype(str).unique())
    ct_dmso_mean, ct_donor_dmso = {}, {}
    for ct in cts:
        m_ct = (dmso.obs["cell_type"].astype(str) == ct).to_numpy()
        ct_dmso_mean[ct] = X_dmso[m_ct].mean(axis=0)
        for d in donors:
            m_d = m_ct & (dmso.obs["donor_id"].astype(str) == d).to_numpy()
            ct_donor_dmso[(ct, d)] = X_dmso[m_d].mean(axis=0) if m_d.sum() > 0 else ct_dmso_mean[ct]
    real_donor_deltas: Dict[Tuple[str, str, str], np.ndarray] = {}
    obs = real.obs.reset_index(drop=True)
    for (ct, dr, d), grp in obs.groupby(["cell_type", "sm_name", "donor_id"], observed=True):
        real_donor_deltas[(str(ct), str(dr), str(d))] = X_real[grp.index.to_numpy()].mean(axis=0) - ct_donor_dmso[(str(ct), str(d))]
    matched = json.loads(matched_json.read_text())
    pk_to_drug = {pk: dr for dr, pk in matched}
    overlap = sorted({dr for dr, _ in matched})
    ceiling, real_mean = {}, {}
    for ct in cts:
        drugs_3d = [dr for dr in overlap if all((ct, dr, d) in real_donor_deltas for d in donors)]
        if len(drugs_3d) >= 5 and len(donors) >= 2:
            tensor = np.stack([np.stack([real_donor_deltas[(ct, dr, d)] for dr in drugs_3d]) for d in donors])
            c = estimate_donor_noise_ceiling(tensor, top_de_k=50)
            ceiling[ct] = {"n_drugs": len(drugs_3d), "x_state_lodo_all": c.r_lodo_all, "x_state_lodo_top50": c.r_lodo_top50, "x_state_oracle_all": c.r_oracle_kdonor_all}
        for dr in overlap:
            vecs = [real_donor_deltas[(ct, dr, d)] for d in donors if (ct, dr, d) in real_donor_deltas]
            if vecs:
                real_mean[(ct, dr)] = np.mean(vecs, axis=0)
    return {"cts": cts, "pk_to_drug": pk_to_drug, "real_mean": real_mean, "ceiling": ceiling}


def predicted_deltas(sim_path: Path, cts: List[str], pk_to_drug: Dict[str, str]) -> Dict[float, Dict[Tuple[str, str], np.ndarray]]:
    import anndata as ad

    sim = ad.read_h5ad(sim_path)
    X = np.asarray(sim.obsm["X_state"], dtype=np.float32)
    pert = sim.obs["drugname_drugconc"].astype(str).to_numpy()
    ct_col = sim.obs["cell_type"].astype(str).to_numpy()
    out: Dict[float, Dict[Tuple[str, str], List[np.ndarray]]] = {d: {} for d in DOSES}
    for ct in cts:
        ct_m = ct_col == ct
        c_m = ct_m & (pert == CTRL_LABEL)
        if c_m.sum() == 0:
            continue
        c_vec = X[c_m].mean(axis=0)
        for pk, dr in pk_to_drug.items():
            dose = parse_tahoe_dose(pk)
            p_m = ct_m & (pert == pk)
            if dose in out and p_m.sum() > 0:
                out[dose].setdefault((ct, dr), []).append(X[p_m].mean(axis=0) - c_vec)
    return {d: {k: np.mean(v, axis=0) for k, v in dd.items()} for d, dd in out.items()}


def score_setting(tag: str, pred_by_dose, truth: Dict) -> Tuple[List[Dict], Dict, Dict[float, Dict]]:
    rows, per_lineage, centered_preds = [], {}, {}
    for dose in DOSES:
        pairs = sorted(k for k in pred_by_dose[dose] if k in truth["real_mean"])
        if not pairs:
            continue
        pred = np.stack([pred_by_dose[dose][p] for p in pairs]).astype(np.float32)
        true = np.stack([truth["real_mean"][p] for p in pairs]).astype(np.float32)
        true_c, pred_c = true.copy(), pred.copy()
        lineage_scores = {}
        for ct in truth["cts"]:
            ix = [j for j, p in enumerate(pairs) if p[0] == ct]
            if len(ix) < 3:
                continue
            true_c[ix] = true[ix] - true[ix].mean(axis=0, keepdims=True)
            pred_c[ix] = pred[ix] - pred[ix].mean(axis=0, keepdims=True)
            lineage_scores[ct] = {
                "n": len(ix),
                "centered_all": round(float(rowwise_pearson_delta(pred_c[ix], true_c[ix], 0).mean()), 4),
                "centered_top50": round(float(rowwise_pearson_delta(pred_c[ix], true_c[ix], 50).mean()), 4),
                "uncentered_top50": round(float(rowwise_pearson_delta(pred[ix], true_c[ix], 50).mean()), 4),
            }
        per_lineage[f"{dose:g}uM"] = lineage_scores
        centered_preds[dose] = {p: pred_c[j] for j, p in enumerate(pairs)}
        for sl_name, keep in (("all_6_celltypes", lambda c: True), ("myeloid_and_cd4", lambda c: c in HIGH_SIGNAL)):
            ix = [j for j, p in enumerate(pairs) if keep(p[0])]
            if not ix:
                continue
            rows.append({
                "covariate": tag, "dose_uM": dose, "slice": sl_name, "n_conditions": len(ix),
                "n_unique_drugs": len({pairs[j][1] for j in ix}),
                "STATE_native_Xstate_uncentered_all": round(float(rowwise_pearson_delta(pred[ix], true_c[ix], 0).mean()), 4),
                "STATE_native_Xstate_centered_all": round(float(rowwise_pearson_delta(pred_c[ix], true_c[ix], 0).mean()), 4),
                "STATE_native_Xstate_uncentered_top50": round(float(rowwise_pearson_delta(pred[ix], true_c[ix], 50).mean()), 4),
                "STATE_native_Xstate_centered_top50": round(float(rowwise_pearson_delta(pred_c[ix], true_c[ix], 50).mean()), 4),
                "pred_delta_rms": round(float(np.sqrt(np.mean(pred[ix] ** 2))), 5),
            })
    return rows, per_lineage, centered_preds


def invariance(ref: Dict[float, Dict], other: Dict[float, Dict], ref_lin: Dict, oth_lin: Dict) -> Dict:
    out = {}
    for dose in DOSES:
        common = sorted(set(ref.get(dose, {})) & set(other.get(dose, {})))
        if not common:
            continue
        a = np.stack([ref[dose][p] for p in common])
        b = np.stack([other[dose][p] for p in common])
        rowr = rowwise_pearson_delta(a, b, 0)
        flat_r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.size > 1 else float("nan")
        key = f"{dose:g}uM"
        deltas = [abs(oth_lin[key][ct]["centered_top50"] - ref_lin[key][ct]["centered_top50"]) for ct in ref_lin.get(key, {}) if ct in oth_lin.get(key, {})]
        out[key] = {"n_conditions": len(common), "mean_rowwise_r_centered_pred_vs_reference": round(float(rowr.mean()), 4),
                    "flattened_r_centered_pred_vs_reference": round(flat_r, 4),
                    "max_abs_change_per_lineage_centered_top50": round(float(max(deltas)), 4) if deltas else None}
    return out


def make_synthetic(tmp: Path, tags: List[str]) -> Dict[str, Path]:
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(0)
    cts = ["Myeloid cells", "T cells CD4+", "B cells"]
    donors = ["Donor 1", "Donor 2", "Donor 3"]
    drugs = ["Belinostat", "Trametinib", "Flutamide", "Sunitinib", "Decitabine", "Topotecan"]
    D = 16
    pks = [(dr, f"[('{dr}', {dose}, 'uM')]") for dr in drugs for dose in DOSES]
    (tmp / "matched_perts.json").write_text(json.dumps(pks))
    rows_d, X_d = [], []
    for ct in cts:
        for d in donors:
            for _ in range(4):
                rows_d.append({"cell_type": ct, "donor_id": d, "drugname_drugconc": CTRL_LABEL}); X_d.append(rng.normal(size=D))
    dmso = ad.AnnData(X=np.zeros((len(rows_d), 1), dtype=np.float32), obs=pd.DataFrame(rows_d)); dmso.obsm["X_state"] = np.array(X_d, dtype=np.float32)
    dmso.write_h5ad(tmp / "op3_dmso_se.h5ad")
    rows_r, X_r = [], []
    effects = {(ct, dr): rng.normal(size=D) for ct in cts for dr in drugs}
    for ct in cts:
        for dr in drugs:
            for d in donors:
                rows_r.append({"cell_type": ct, "sm_name": dr, "donor_id": d}); X_r.append(effects[(ct, dr)] + rng.normal(scale=0.5, size=D))
    real = ad.AnnData(X=np.zeros((len(rows_r), 1), dtype=np.float32), obs=pd.DataFrame(rows_r)); real.obsm["X_state"] = np.array(X_r, dtype=np.float32)
    real.write_h5ad(tmp / "op3_overlap18_real_se.h5ad")
    paths = {}
    base_noise = {k: rng.normal(size=D) for k in [(ct, pk) for ct in cts for _, pk in pks]}
    for t_i, tag in enumerate(tags):
        rows_s, X_s = [], []
        for ct in cts:
            for _ in range(6):
                rows_s.append({"cell_type": ct, "drugname_drugconc": CTRL_LABEL, "sample": tag}); X_s.append(rng.normal(size=D))
            for dr, pk in pks:
                for _ in range(6):
                    rows_s.append({"cell_type": ct, "drugname_drugconc": pk, "sample": tag})
                    X_s.append(0.3 * effects[(ct, dr)] + base_noise[(ct, pk)] + 0.05 * t_i * rng.normal(size=D))
        sim = ad.AnnData(X=np.zeros((len(rows_s), 1), dtype=np.float32), obs=pd.DataFrame(rows_s)); sim.obsm["X_state"] = np.array(X_s, dtype=np.float32)
        p = tmp / f"op3_state_zeroshot_{tag}.h5ad"; sim.write_h5ad(p); paths[tag] = p
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description="Score ST-SE-Tahoe batch-covariate ablation in native X_state.")
    p.add_argument("--ablation_dir", default="data/state_cache/batch_ablation")
    p.add_argument("--pattern", default="op3_state_zeroshot_{tag}.h5ad")
    p.add_argument("--covariates", default="smp_1495,smp_1589,smp_2069,smp_2837,zeroed", help="First entry is the reference.")
    p.add_argument("--include_paper_run", action="store_true", help="Also score data/state_cache/op3_state_zeroshot.h5ad as 'paper_smp_1495'.")
    p.add_argument("--dmso_se", default="data/state_cache/op3_dmso_se.h5ad")
    p.add_argument("--real_se", default="data/state_cache/op3_overlap18_real_se.h5ad")
    p.add_argument("--matched_perts", default="data/state_cache/matched_perts.json")
    p.add_argument("--output", default="results/summary_state_batch_ablation.json")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    tags = [t.strip() for t in args.covariates.split(",") if t.strip()]
    sim_paths: Dict[str, Path] = {}
    if args.dry_run:
        tmp = Path(tempfile.mkdtemp(prefix="ablate18b_dry_"))
        LOG.info("DRY RUN with synthetic AnnData under %s", tmp)
        tags = tags[:3]
        sim_paths = make_synthetic(tmp, tags)
        args.dmso_se, args.real_se, args.matched_perts = str(tmp / "op3_dmso_se.h5ad"), str(tmp / "op3_overlap18_real_se.h5ad"), str(tmp / "matched_perts.json")
        args.output = str(tmp / "summary_state_batch_ablation.json")
    else:
        for t in tags:
            sim_paths[t] = Path(args.ablation_dir) / args.pattern.format(tag=t)
        if args.include_paper_run and Path("data/state_cache/op3_state_zeroshot.h5ad").exists():
            sim_paths["paper_smp_1495"] = Path("data/state_cache/op3_state_zeroshot.h5ad")
    missing = {t: str(pth) for t, pth in sim_paths.items() if not pth.exists()}
    if missing:
        raise FileNotFoundError(f"Missing simulated AnnData for covariates {missing}; run scripts/18_state_batch_ablation.sh first.")

    truth = load_truth(Path(args.dmso_se), Path(args.real_se), Path(args.matched_perts))
    LOG.info("Truth: %d (cell_type, drug) real X_state deltas; ceilings for %d lineages", len(truth["real_mean"]), len(truth["ceiling"]))

    all_rows, per_lineage, centered = [], {}, {}
    for tag, pth in sim_paths.items():
        pred = predicted_deltas(pth, truth["cts"], truth["pk_to_drug"])
        rows, lin, cen = score_setting(tag, pred, truth)
        all_rows.extend(rows); per_lineage[tag] = lin; centered[tag] = cen
        LOG.info("[%s] %s", tag, "; ".join(f"{r['dose_uM']:g}uM/{r['slice']}: c50={r['STATE_native_Xstate_centered_top50']:+.3f}" for r in rows))
    ref = tags[0]
    inv = {t: invariance(centered[ref], centered[t], per_lineage[ref], per_lineage[t]) for t in sim_paths if t != ref}
    spread = {}
    for dose in DOSES:
        key = f"{dose:g}uM"
        vals = [r["STATE_native_Xstate_centered_top50"] for r in all_rows if r["dose_uM"] == dose and r["slice"] == "all_6_celltypes"]
        if vals:
            spread[key] = {"min_centered_top50": min(vals), "max_centered_top50": max(vals), "range": round(max(vals) - min(vals), 4)}
    out = {
        "reference_covariate": ref, "covariate_settings": list(sim_paths.keys()),
        "note": "zeroed = batch_encoder.weight row of the reference well set to 0 in a copied checkpoint (model forward requires a batch index); "
                "unknown labels fall back to index 0 == smp_1495 in arc-state tx infer",
        "rows": all_rows, "per_lineage_centered_top50": per_lineage, "invariance_vs_reference": inv,
        "centered_top50_spread_across_covariates_all6": spread, "x_state_donor_noise_ceiling": truth["ceiling"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    import pandas as pd

    print(pd.DataFrame(all_rows).to_string(index=False))
    print("\nInvariance vs reference:", json.dumps(inv, indent=1))
    LOG.info("Saved %s", args.output)


if __name__ == "__main__":
    main()
