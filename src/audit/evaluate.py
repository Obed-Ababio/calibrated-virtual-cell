"""Single-entry-point scoring for the primary-tissue perturbation benchmarks.

    from src.audit.evaluate import load_benchmark, evaluate_predictions

    bench = load_benchmark("benchmarks/op3_pbmc")              # or gdpx2_primary / gdpx1_a549
    pred = my_model(bench.sample_keys)                          # (N, 3000) predicted LFC vs DMSO
    report = evaluate_predictions(bench, pred, mode="zero_shot")
    print(report["summary"])                                    # per-lineage + pooled, ceiling-anchored

Modes
  zero_shot  : predictions scored as-is and after model-centering (subtract the model's mean prediction
               within each lineage) against the true residual (true LFC minus lineage mean LFC).
  few_shot   : caller supplies predictions made with access to the fold's anchor compounds only;
               scoring is identical, but the report records k_anchors and fold ids for the leaderboard.
Every score row carries the lineage's LODO donor (or replicate) ceiling so "% of ceiling" is explicit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.audit.diagnostics import decompose_prediction_variance, paired_compound_audit, rowwise_pearson_delta

_LFC_FILES = {"op3_pbmc": "op3_pseudobulk_lfc.npz", "gdpx2_primary": "gdpx2_lfc.npz", "gdpx1_a549": "gdpx1_a549_lfc.npz"}


@dataclass
class Benchmark:
    name: str
    sample_keys: List[str]
    cell_types: List[str]
    compounds: List[str]
    smiles: Dict[str, str]
    lfc: np.ndarray                      # (N, G) log-fold change vs vehicle
    genes: List[str]
    ctrl_expr: Dict[str, np.ndarray]     # lineage -> (G,) log1p control expression
    activity_norm: np.ndarray            # held-out-donor/replicate activity used for the active-Q4 slice
    ceiling_top50: Dict[str, float]      # lineage -> LODO ceiling on top-50 DEGs
    ceiling_all: Dict[str, float]
    cv_folds: Dict[str, Dict[str, List[str]]]


def load_benchmark(path: str | Path) -> Benchmark:
    path = Path(path)
    name = path.name
    lfc_file = path / _LFC_FILES.get(name, f"{name}_lfc.npz")
    if not lfc_file.exists():
        cands = sorted(path.glob("*_lfc.npz")) or sorted(path.glob("*.npz"))
        if not cands:
            raise FileNotFoundError(f"no *_lfc.npz bundle in {path}")
        lfc_file = cands[0]
    z = np.load(lfc_file, allow_pickle=True)
    meta = json.loads((path / "splits_and_ceiling.json").read_text())
    genes = json.loads((path / "genes.json").read_text()) if (path / "genes.json").exists() else [str(g) for g in z["gene_names"]]
    cts = [str(c) for c in z["cell_types"]]
    ctrl = {ct: z["ctrl_expr"][i].astype(np.float32) for i, ct in enumerate(cts)}
    if "donor_noise_ceiling_by_cell_type" in meta:
        c = meta["donor_noise_ceiling_by_cell_type"]
        c50 = {ct: float(c[ct]["donor_2v1_pearson_delta_top50"]) for ct in c}
        call = {ct: float(c[ct]["donor_2v1_pearson_delta_all"]) for ct in c}
    else:
        c = meta["replicate_noise_ceiling"]
        pick = lambda d, keys: next((float(d[k]) for k in keys if k in d), float("nan"))
        c50 = {ct: pick(c[ct], ("lodo_top50", "replicate_2v1_pearson_delta_top50", "r12_top50", "loro_top50")) for ct in c}
        call = {ct: pick(c[ct], ("lodo_all", "lodo_all_3k", "replicate_2v1_pearson_delta_all", "r12_all", "loro_all_3k")) for ct in c}
    act_key = "sample_d12_activity_norm" if "sample_d12_activity_norm" in z else "sample_r12_activity_norm"
    return Benchmark(
        name=name,
        sample_keys=[str(s) for s in z["sample_keys"]],
        cell_types=[str(s) for s in z["sample_cell_types"]],
        compounds=[str(s) for s in z["sample_compounds"]],
        smiles=dict(meta["compound_to_smiles"]),
        lfc=z["lfc_matrix"].astype(np.float32),
        genes=genes,
        ctrl_expr=ctrl,
        activity_norm=z[act_key].astype(np.float32),
        ceiling_top50=c50,
        ceiling_all=call,
        cv_folds=meta.get("cv_folds", {}),
    )


def evaluate_predictions(
    bench: Benchmark,
    pred_lfc: np.ndarray,
    mode: str = "zero_shot",
    k_anchors: Optional[int] = None,
    fold: Optional[str] = None,
    sample_mask: Optional[np.ndarray] = None,
    reference_pred_lfc: Optional[np.ndarray] = None,
    top_de_k: int = 50,
) -> Dict:
    """Score (N, G) predictions. Rows with sample_mask False (or NaN predictions) are skipped."""
    assert pred_lfc.shape == bench.lfc.shape, f"expected {bench.lfc.shape}, got {pred_lfc.shape}"
    mask = np.ones(len(bench.sample_keys), dtype=bool) if sample_mask is None else sample_mask.astype(bool)
    mask &= np.isfinite(pred_lfc).all(axis=1)
    cts = np.array(bench.cell_types)
    rows: List[Dict] = []
    decomp: Dict[str, Dict] = {}
    for ct in sorted(set(cts[mask])):
        idx = np.where(mask & (cts == ct))[0]
        if len(idx) < 5:
            continue
        true_res = bench.lfc[idx] - bench.lfc[idx].mean(axis=0, keepdims=True)
        p = pred_lfc[idx]
        p_centered = p - p.mean(axis=0, keepdims=True)
        act = bench.activity_norm[idx]
        q75 = float(np.nanquantile(act, 0.75)) if np.isfinite(act).any() else np.inf
        variants = {"uncentered": p - bench.lfc[idx].mean(axis=0, keepdims=True), "model_centered": p_centered}
        for vname, pr in variants.items():
            r_all = rowwise_pearson_delta(pr, true_res, 0)
            r_50 = rowwise_pearson_delta(pr, true_res, top_de_k)
            for j, i in enumerate(idx):
                rows.append({"cell_type": ct, "compound": bench.compounds[i], "sample_key": bench.sample_keys[i],
                             "variant": vname, "is_active_q4": bool(act[j] >= q75),
                             "pearson_all": float(r_all[j]), "pearson_top50": float(r_50[j]),
                             "ceiling_top50": bench.ceiling_top50.get(ct, np.nan), "ceiling_all": bench.ceiling_all.get(ct, np.nan)})
        d = decompose_prediction_variance(p, bench.lfc[idx], top_de_k=top_de_k)
        decomp[ct] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in (d.__dict__ if hasattr(d, "__dict__") else dict(d)).items()}
    df = pd.DataFrame(rows)
    out: Dict = {"benchmark": bench.name, "mode": mode, "k_anchors": k_anchors, "fold": fold, "n_rows": int(len(df)),
                 "variance_decomposition_by_lineage": decomp}
    if df.empty:
        out["summary"] = []
        return out
    # compound-aggregate (independent unit) then lineage/pooled means, with % of ceiling
    def _summ(sub: pd.DataFrame, label: str) -> List[Dict]:
        recs = []
        for v, g in sub.groupby("variant"):
            by_c = g.groupby("compound")[["pearson_all", "pearson_top50"]].mean()
            ceil50 = float(g["ceiling_top50"].mean())
            recs.append({"slice": label, "variant": v, "n_compounds": int(len(by_c)),
                         "pearson_all": round(float(by_c["pearson_all"].mean()), 4),
                         "pearson_top50": round(float(by_c["pearson_top50"].mean()), 4),
                         "ceiling_top50": round(ceil50, 4),
                         "pct_of_ceiling_top50": round(100 * float(by_c["pearson_top50"].mean()) / ceil50, 1) if ceil50 > 0 else None})
        return recs
    summary = _summ(df, "pooled_all_lineages")
    for ct, g in df.groupby("cell_type"):
        summary += _summ(g, f"lineage:{ct}")
    hi = df[df["cell_type"].isin(["Myeloid cells", "T cells CD4+"]) & df["is_active_q4"]]
    if len(hi):
        summary += _summ(hi, "high_signal_myeloid_cd4_active_q4")
    out["summary"] = summary
    if reference_pred_lfc is not None:
        ref = evaluate_predictions(bench, reference_pred_lfc, mode=mode, sample_mask=mask, top_de_k=top_de_k)
        a = df[df["variant"] == "model_centered"].groupby("compound")["pearson_top50"].mean()
        b = pd.DataFrame(ref["_rows"]).query("variant == 'model_centered'").groupby("compound")["pearson_top50"].mean()
        common = a.index.intersection(b.index)
        out["paired_vs_reference_model_centered_top50"] = paired_compound_audit(a.loc[common].to_numpy(), b.loc[common].to_numpy())
    out["_rows"] = rows
    return out
