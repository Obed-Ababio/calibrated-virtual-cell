"""Cross-Architecture Virtual Cell Audit Scorer (OP3 Primary Human PBMCs).

Evaluates 3 distinct virtual-cell model families on donor-matched OP3 primary human PBMCs:
  1. Model Family 1 (Gene-Native Perturbation LLM): `google/cellgemma-e4b` (DeepMind, bf16)
  2. Model Family 2 (Continuous Set-Transformer): `arcinstitute/STATE` (`SE-600M` + `ST-SE-Tahoe`)
  3. Model Family 3 (SMILES-Conditioned Compositional AE): `ChemCPA` (multi-lineage PyTorch)
  vs. 2D Chemical Fingerprints (`Tanimoto k-NN`, `Morgan Ridge`) and Empirical Human Donor Ceiling.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.diagnostics import (
    decompose_prediction_variance,
    estimate_donor_noise_ceiling,
    paired_compound_audit,
    rowwise_pearson_delta,
)


def compute_morgan_fps(smiles_list: List[str], n_bits: int = 1024) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fps[i] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return fps


def agg_by_compound(scores_a: np.ndarray, scores_b: np.ndarray, comp_ids: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"c": comp_ids, "a": scores_a, "b": scores_b}).groupby("c", sort=True).mean()
    return df["a"].to_numpy(dtype=np.float64), df["b"].to_numpy(dtype=np.float64)


def tanimoto_knn_predict(
    tr_fps: np.ndarray,
    tr_y: np.ndarray,
    te_fps: np.ndarray,
    k_nn: int = 5,
    temp: float = 0.15,
) -> np.ndarray:
    inter = te_fps @ tr_fps.T
    a_sum = te_fps.sum(axis=1, keepdims=True)
    b_sum = tr_fps.sum(axis=1, keepdims=True).T
    sim = inter / np.maximum(a_sum + b_sum - inter, 1e-8)
    k_eff = min(k_nn, tr_fps.shape[0])
    out = np.zeros((te_fps.shape[0], tr_y.shape[1]), dtype=np.float32)
    for i in range(te_fps.shape[0]):
        top_idx = np.argsort(sim[i])[::-1][:k_eff]
        w = np.exp((sim[i, top_idx] - sim[i, top_idx].max()) / temp)
        w = w / np.maximum(w.sum(), 1e-8)
        out[i] = (w[:, None] * tr_y[top_idx]).sum(axis=0)
    return out


def parse_tahoe_dose(pkey: str) -> float:
    m = re.search(r",\s*([0-9.]+)\s*,\s*['\"]uM['\"]", pkey)
    return float(m.group(1)) if m else -1.0


def main() -> None:
    bench_dir = Path("benchmarks/op3_pbmc")
    res_dir = Path("results")
    st_cache = Path("data/state_cache")

    # 1. Load real OP3 DMSO & 18-drug treated SE-600M embeddings (2,058-dim native X_state)
    dmso_se = ad.read_h5ad(st_cache / "op3_dmso_se.h5ad")
    real_se = ad.read_h5ad(st_cache / "op3_overlap18_real_se.h5ad")
    sim_st = ad.read_h5ad(st_cache / "op3_state_zeroshot.h5ad")

    X_dmso = np.asarray(dmso_se.obsm["X_state"], dtype=np.float32)
    X_real = np.asarray(real_se.obsm["X_state"], dtype=np.float32)
    X_sim_state = np.asarray(sim_st.obsm["X_state"], dtype=np.float32)
    X_sim_hvg = np.asarray(sim_st.obsm["X_hvg"], dtype=np.float32)

    donors = sorted(real_se.obs["donor_id"].astype(str).unique())
    cts = sorted(dmso_se.obs["cell_type"].astype(str).unique())

    # Donor-matched real X_state deltas per (cell_type, drug, donor)
    ct_donor_dmso: Dict[Tuple[str, str], np.ndarray] = {}
    ct_dmso_mean: Dict[str, np.ndarray] = {}
    for ct in cts:
        m_ct = (dmso_se.obs["cell_type"].astype(str) == ct).to_numpy()
        ct_dmso_mean[ct] = X_dmso[m_ct].mean(axis=0)
        for d in donors:
            m_d = m_ct & (dmso_se.obs["donor_id"].astype(str) == d).to_numpy()
            ct_donor_dmso[(ct, d)] = X_dmso[m_d].mean(axis=0) if m_d.sum() > 0 else ct_dmso_mean[ct]

    real_donor_deltas: Dict[Tuple[str, str, str], np.ndarray] = {}
    for (ct, dr, d), grp in real_se.obs.reset_index(drop=True).groupby(["cell_type", "sm_name", "donor_id"], observed=True):
        idxs = grp.index.to_numpy()
        real_donor_deltas[(str(ct), str(dr), str(d))] = X_real[idxs].mean(axis=0) - ct_donor_dmso[(str(ct), str(d))]

    matched_pairs = json.loads((st_cache / "matched_perts.json").read_text())
    pk_to_drug = {pk: dr for dr, pk in matched_pairs}
    overlap_drugs = sorted({dr for dr, _ in matched_pairs})

    # Compute empirical Human Donor Noise Ceiling in native X_state (2,058-dim) space!
    state_donor_ceiling = {}
    real_mean_delta_state: Dict[Tuple[str, str], np.ndarray] = {}
    for ct in cts:
        drugs_3d = [
            dr for dr in overlap_drugs
            if all((ct, dr, d) in real_donor_deltas for d in donors)
        ]
        if len(drugs_3d) >= 5:
            tensor = np.stack(
                [np.stack([real_donor_deltas[(ct, dr, d)] for dr in drugs_3d], axis=0) for d in donors],
                axis=0,
            )
            ceil = estimate_donor_noise_ceiling(tensor, top_de_k=50)
            state_donor_ceiling[ct] = {
                "n_drugs": len(drugs_3d),
                "x_state_lodo_all": ceil.r_lodo_all,
                "x_state_lodo_top50": ceil.r_lodo_top50,
                "x_state_oracle_all": ceil.r_oracle_kdonor_all,
            }
        for dr in overlap_drugs:
            vecs = [real_donor_deltas[(ct, dr, d)] for d in donors if (ct, dr, d) in real_donor_deltas]
            if vecs:
                real_mean_delta_state[(ct, dr)] = np.mean(vecs, axis=0)

    # Extract ST-SE-Tahoe predicted deltas in X_state (2,058) and X_hvg (2,000) by dose
    ctrl_label = "[('DMSO_TF', 0.0, 'uM')]"
    sim_by_dose_state: Dict[float, Dict[Tuple[str, str], List[np.ndarray]]] = {0.05: {}, 0.5: {}, 5.0: {}}
    sim_by_dose_hvg: Dict[float, Dict[Tuple[str, str], List[np.ndarray]]] = {0.05: {}, 0.5: {}, 5.0: {}}

    for ct in cts:
        ct_m = (sim_st.obs["cell_type"].astype(str) == ct).to_numpy()
        c_m = ct_m & (sim_st.obs["drugname_drugconc"].astype(str) == ctrl_label).to_numpy()
        if c_m.sum() == 0:
            continue
        c_state = X_sim_state[c_m].mean(axis=0)
        c_hvg = X_sim_hvg[c_m].mean(axis=0)
        for pk, dr in pk_to_drug.items():
            dose = parse_tahoe_dose(pk)
            if dose not in sim_by_dose_state:
                continue
            p_m = ct_m & (sim_st.obs["drugname_drugconc"].astype(str) == pk).to_numpy()
            if p_m.sum() == 0:
                continue
            sim_by_dose_state[dose].setdefault((ct, dr), []).append(X_sim_state[p_m].mean(axis=0) - c_state)
            sim_by_dose_hvg[dose].setdefault((ct, dr), []).append(X_sim_hvg[p_m].mean(axis=0) - c_hvg)

    # Load OP3 3,000-gene benchmark + CellGemma bf16 for direct gene-space comparison on same 18 drugs
    op3_npz = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    op3_keys = [str(s) for s in op3_npz["sample_keys"]]
    op3_kmap = {k: i for i, k in enumerate(op3_keys)}
    op3_cts = [str(s) for s in op3_npz["sample_cell_types"]]
    op3_lfc = op3_npz["lfc_matrix"].astype(np.float32)
    ct_op3_mean = {ct: op3_lfc[[i for i, c in enumerate(op3_cts) if c == ct]].mean(axis=0) for ct in cts}
    splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())

    # Precompute Morgan fingerprints per compound
    all_unique_drugs = splits["unique_compounds"]
    all_fps_arr = compute_morgan_fps([splits["compound_to_smiles"][d] for d in all_unique_drugs], n_bits=1024)
    drug_to_fp = {d: all_fps_arr[i] for i, d in enumerate(all_unique_drugs)}

    # 5-fold CV Tanimoto k-NN (k=64) and Morgan Ridge (k=64) predictions in 3,000-gene space across all OP3 drugs
    knn_3k_pred: Dict[Tuple[str, str], np.ndarray] = {}
    ridge_3k_pred: Dict[Tuple[str, str], np.ndarray] = {}
    fold_means_by_ct_fold: Dict[Tuple[str, str], np.ndarray] = {}
    for fold_name, fold_info in sorted(splits["cv_folds"].items()):
        fold_idx = int(fold_name.split("_")[-1])
        cal_pool_set = fold_info["calibration_pool"]
        test_set = fold_info["test_compounds"]
        for ct in cts:
            tr_drugs = [d for d in cal_pool_set if f"{ct}__{d}" in op3_kmap]
            te_drugs = [d for d in test_set if f"{ct}__{d}" in op3_kmap]
            if not tr_drugs or not te_drugs:
                continue
            cal_all_y = np.stack([op3_lfc[op3_kmap[f"{ct}__{d}"]] for d in tr_drugs], axis=0)
            fold_means_by_ct_fold[(ct, fold_name)] = cal_all_y.mean(axis=0)
            rng = np.random.default_rng(fold_idx + 100 * 64)
            anc_idx = np.sort(rng.choice(len(tr_drugs), size=min(64, len(tr_drugs)), replace=False))
            anc_drugs = [tr_drugs[i] for i in anc_idx]
            tr_fps = np.stack([drug_to_fp[d] for d in anc_drugs], axis=0)
            tr_y = np.stack([op3_lfc[op3_kmap[f"{ct}__{d}"]] for d in anc_drugs], axis=0)
            tr_mean = tr_y.mean(axis=0, keepdims=True)
            tr_res = tr_y - tr_mean

            te_fps = np.stack([drug_to_fp[d] for d in te_drugs], axis=0)
            p_knn = tanimoto_knn_predict(tr_fps, tr_res, te_fps, k_nn=5, temp=0.15)
            p_ridge = Ridge(alpha=50.0, fit_intercept=False).fit(tr_fps, tr_res).predict(te_fps)
            for j, d in enumerate(te_drugs):
                knn_3k_pred[(ct, d)] = p_knn[j]
                ridge_3k_pred[(ct, d)] = p_ridge[j]

    cg_npz = np.load(res_dir / "op3_cellgemma_bf16_priors.npz", allow_pickle=True)
    cg_kmap = {str(k): i for i, k in enumerate(cg_npz["sample_keys"])}
    cg_tahoe = cg_npz["rollout_lfc"].astype(np.float32)
    cg_parse = cg_npz["parse_rollout_lfc"].astype(np.float32)

    dose_results = []
    state_var_decomp_rows = []
    hvg_shared_energy_by_ct = {}
    paired_audits = {}

    for dose in [0.05, 0.5, 5.0]:
        pairs = sorted(k for k in sim_by_dose_state[dose].keys() if k in real_mean_delta_state and f"{k[0]}__{k[1]}" in op3_kmap)
        pred_s = np.asarray([np.mean(sim_by_dose_state[dose][p], axis=0) for p in pairs], dtype=np.float32)
        pred_h = np.asarray([np.mean(sim_by_dose_hvg[dose][p], axis=0) for p in pairs], dtype=np.float32)
        true_s = np.asarray([real_mean_delta_state[p] for p in pairs], dtype=np.float32)

        # Within-cell-type centering for residuals & variance decomposition
        true_s_res = true_s.copy()
        pred_s_c = pred_s.copy()
        knn_s_pred = np.zeros_like(true_s)
        ridge_s_pred = np.zeros_like(true_s)
        decoded_gene_pred = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)
        true_gene_res = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)
        knn_gene_pred = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)
        ridge_gene_pred = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)
        cg_t_c = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)
        cg_p_c = np.zeros((len(pairs), op3_lfc.shape[1]), dtype=np.float32)

        for ct in cts:
            ix = [j for j, p in enumerate(pairs) if p[0] == ct]
            if len(ix) < 3:
                continue
            true_s_res[ix] = true_s[ix] - true_s[ix].mean(axis=0, keepdims=True)
            pred_s_c[ix] = pred_s[ix] - pred_s[ix].mean(axis=0, keepdims=True)

            # LODO Tanimoto k-NN & Morgan Ridge directly in native X_state (2,058-dim) space
            ct_fps = np.stack([drug_to_fp[pairs[j][1]] for j in ix], axis=0)
            for local_i, global_j in enumerate(ix):
                tr_mask = [m for m in range(len(ix)) if m != local_i]
                tr_f = ct_fps[tr_mask]
                tr_y_s = true_s_res[[ix[m] for m in tr_mask]]
                knn_s_pred[global_j] = tanimoto_knn_predict(tr_f, tr_y_s, ct_fps[local_i : local_i + 1], k_nn=5, temp=0.15)[0]
                ridge_s_pred[global_j] = Ridge(alpha=50.0, fit_intercept=False).fit(tr_f, tr_y_s).predict(ct_fps[local_i : local_i + 1])[0]

            if dose == 0.5:
                vd = decompose_prediction_variance(pred_s[ix], true_s[ix], top_de_k=50)
                vd["cell_type"] = ct
                vd["space"] = "X_state_2058"
                # Also compute X_hvg shared energy fraction
                mu_h = pred_h[ix].mean(axis=0, keepdims=True)
                e_sh_h = float(np.sum(np.repeat(mu_h, len(ix), axis=0) ** 2))
                e_tot_h = float(np.sum(pred_h[ix] ** 2))
                vd["x_hvg_shared_energy_fraction"] = round(e_sh_h / max(e_tot_h, 1e-12), 4)
                state_var_decomp_rows.append(vd)
                hvg_shared_energy_by_ct[ct] = vd["x_hvg_shared_energy_fraction"]

            # Gene-space arrays & Leave-One-Drug-Out Ridge decoder (X_state -> 3000 OP3 genes)
            g_true_ct = np.asarray([op3_lfc[op3_kmap[f"{pairs[j][0]}__{pairs[j][1]}"]] - ct_op3_mean[ct] for j in ix], dtype=np.float32)
            cg_t_ct = np.asarray([cg_tahoe[cg_kmap[f"{pairs[j][0]}__{pairs[j][1]}"]] for j in ix], dtype=np.float32)
            cg_p_ct = np.asarray([cg_parse[cg_kmap[f"{pairs[j][0]}__{pairs[j][1]}"]] for j in ix], dtype=np.float32)
            cg_t_c[ix] = cg_t_ct - cg_t_ct.mean(axis=0, keepdims=True)
            cg_p_c[ix] = cg_p_ct - cg_p_ct.mean(axis=0, keepdims=True)
            for j in ix:
                knn_gene_pred[j] = knn_3k_pred[pairs[j]]
                ridge_gene_pred[j] = ridge_3k_pred[pairs[j]]

            # LODO linear decoder (fit_intercept=False on centered 17-drug residuals so zero mean-shift leakage!)
            g_true_ct_centered = g_true_ct - g_true_ct.mean(axis=0, keepdims=True)
            true_gene_res[ix] = g_true_ct_centered
            for local_i, global_j in enumerate(ix):
                tr_mask = [m for m in range(len(ix)) if m != local_i]
                tr_x = true_s_res[[ix[m] for m in tr_mask]]
                tr_y = g_true_ct_centered[tr_mask]
                dec_reg = Ridge(alpha=50.0, fit_intercept=False).fit(tr_x, tr_y)
                decoded_gene_pred[global_j] = dec_reg.predict(pred_s_c[global_j : global_j + 1])[0]

        for sl_name, keep_fn in [
            ("all_6_celltypes", lambda c: True),
            ("myeloid_and_cd4", lambda c: c in ("Myeloid cells", "T cells CD4+")),
        ]:
            ix = [j for j, p in enumerate(pairs) if keep_fn(p[0])]
            r_st_un_all = rowwise_pearson_delta(pred_s[ix], true_s_res[ix], 0)
            r_st_c_all = rowwise_pearson_delta(pred_s_c[ix], true_s_res[ix], 0)
            r_st_un_50 = rowwise_pearson_delta(pred_s[ix], true_s_res[ix], 50)
            r_st_c_50 = rowwise_pearson_delta(pred_s_c[ix], true_s_res[ix], 50)
            r_knn_s_all = rowwise_pearson_delta(knn_s_pred[ix], true_s_res[ix], 0)
            r_knn_s_50 = rowwise_pearson_delta(knn_s_pred[ix], true_s_res[ix], 50)
            r_dec_all = rowwise_pearson_delta(decoded_gene_pred[ix], true_gene_res[ix], 0)
            r_dec_50 = rowwise_pearson_delta(decoded_gene_pred[ix], true_gene_res[ix], 50)
            r_cg_t_50 = rowwise_pearson_delta(cg_t_c[ix], true_gene_res[ix], 50)
            r_cg_p_50 = rowwise_pearson_delta(cg_p_c[ix], true_gene_res[ix], 50)
            r_knn_3k_50 = rowwise_pearson_delta(knn_gene_pred[ix], true_gene_res[ix], 50)
            r_ridge_3k_50 = rowwise_pearson_delta(ridge_gene_pred[ix], true_gene_res[ix], 50)

            dose_results.append({
                "dose_uM": dose,
                "slice": sl_name,
                "n_conditions": len(ix),
                "n_unique_drugs": len(set(pairs[j][1] for j in ix)),
                "STATE_native_Xstate_uncentered_all": round(float(r_st_un_all.mean()), 4),
                "STATE_native_Xstate_centered_all": round(float(r_st_c_all.mean()), 4),
                "STATE_native_Xstate_uncentered_top50": round(float(r_st_un_50.mean()), 4),
                "STATE_native_Xstate_centered_top50": round(float(r_st_c_50.mean()), 4),
                "Tanimoto_kNN_LODO_Xstate_all": round(float(r_knn_s_all.mean()), 4),
                "Tanimoto_kNN_LODO_Xstate_top50": round(float(r_knn_s_50.mean()), 4),
                "STATE_decoded_3000gene_all": round(float(r_dec_all.mean()), 4),
                "STATE_decoded_3000gene_top50": round(float(r_dec_50.mean()), 4),
                "CellGemma_Tahoe_centered_top50": round(float(r_cg_t_50.mean()), 4),
                "CellGemma_Parse_centered_top50": round(float(r_cg_p_50.mean()), 4),
                "Tanimoto_kNN_k64_3000gene_top50": round(float(r_knn_3k_50.mean()), 4),
                "Morgan_Ridge_k64_3000gene_top50": round(float(r_ridge_3k_50.mean()), 4),
            })

            if dose == 0.5 and sl_name == "myeloid_and_cd4":
                comp_ids = [pairs[j][1] for j in ix]
                paired_audits["knn_k64_vs_STATE_decoded_3k_overlap18"] = paired_compound_audit(
                    *agg_by_compound(r_knn_3k_50, r_dec_50, comp_ids)
                )
                paired_audits["knn_LODO_vs_STATE_native_Xstate_top50_overlap18"] = paired_compound_audit(
                    *agg_by_compound(r_knn_s_50, r_st_c_50, comp_ids)
                )
                paired_audits["CellGemma_Parse_vs_STATE_decoded_3k_overlap18"] = paired_compound_audit(
                    *agg_by_compound(r_cg_p_50, r_dec_50, comp_ids)
                )

    # Paired compound audit for ChemCPA (k=64) vs Tanimoto k-NN (k=64) on all 52 high-signal active compounds
    if (res_dir / "summary_op3_chemcpa.json").exists():
        cpa = json.loads((res_dir / "summary_op3_chemcpa.json").read_text())
        cpa_rows = [
            r for r in cpa["per_row_scores"]
            if r["k_anchors"] == 64 and r["is_active_q4"] and r["cell_type"] in ("Myeloid cells", "T cells CD4+")
        ]
        cpa_scores = np.array([r["pearson_top50"] for r in cpa_rows], dtype=np.float64)
        knn_matched_scores = np.zeros(len(cpa_rows), dtype=np.float64)
        ridge_matched_scores = np.zeros(len(cpa_rows), dtype=np.float64)
        cpa_comps = []
        for idx_r, r in enumerate(cpa_rows):
            ct, dr = r["cell_type"], r["compound"]
            cpa_comps.append(dr)
            true_res = op3_lfc[op3_kmap[f"{ct}__{dr}"]] - fold_means_by_ct_fold[(ct, r["fold"])]
            knn_matched_scores[idx_r] = rowwise_pearson_delta(
                knn_3k_pred[(ct, dr)][None, :], true_res[None, :], 50
            )[0]
            ridge_matched_scores[idx_r] = rowwise_pearson_delta(
                ridge_3k_pred[(ct, dr)][None, :], true_res[None, :], 50
            )[0]
        paired_audits["knn_k64_vs_ChemCPA_k64_high_signal_n52"] = paired_compound_audit(
            *agg_by_compound(knn_matched_scores, cpa_scores, cpa_comps)
        )
        paired_audits["ridge_k64_vs_ChemCPA_k64_high_signal_n52"] = paired_compound_audit(
            *agg_by_compound(ridge_matched_scores, cpa_scores, cpa_comps)
        )

    # Save compact STATE X_state predictions too
    np.savez_compressed(
        res_dir / "op3_state_tahoe_zeroshot_xstate.npz",
        donor_ceiling_json=np.array([json.dumps(state_donor_ceiling)], dtype=object),
    )

    out = {
        "n_overlapping_tahoe_op3_drugs": len(overlap_drugs),
        "overlapping_drugs": overlap_drugs,
        "x_state_donor_noise_ceiling": state_donor_ceiling,
        "state_vs_cellgemma_by_dose": dose_results,
        "state_variance_decomposition_05uM": state_var_decomp_rows,
        "paired_compound_audits": paired_audits,
    }
    if (res_dir / "summary_op3_chemcpa.json").exists():
        cpa = json.loads((res_dir / "summary_op3_chemcpa.json").read_text())
        out["chemcpa_summary"] = {
            "overall_by_k": cpa["overall_by_k"],
            "high_signal_active_by_k": cpa["high_signal_active_by_k"],
            "high_signal_k64_compound_mean_all": cpa["high_signal_k64_compound_mean_all"],
            "high_signal_k64_compound_mean_top50": cpa["high_signal_k64_compound_mean_top50"],
        }

    out_path = res_dir / "summary_op3_multimodel_audit.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("\n=== 1. HUMAN DONOR NOISE CEILING IN NATIVE X_state (2,058-dim) SPACE ===")
    print(pd.DataFrame.from_dict(state_donor_ceiling, orient="index").to_string())

    print("\n=== 2. ARC STATE (ST-SE-Tahoe) vs CELLGEMMA vs CHEMISTRY ON 18 OVERLAPPING DRUGS ===")
    print(pd.DataFrame(dose_results).to_string(index=False))

    print("\n=== 3. ARC STATE VARIANCE DECOMPOSITION (0.5 uM, X_state & X_hvg) ===")
    print(pd.DataFrame(state_var_decomp_rows).to_string(index=False))

    print("\n=== 4. PAIRED COMPOUND-LEVEL SIGNIFICANCE AUDITS ===")
    for k, v in paired_audits.items():
        print(f"  {k}: n={v['n_independent_compounds']}, A={v['mean_a']:.4f}, B={v['mean_b']:.4f}, diff={v['mean_diff']:+.4f}, 95%CI=[{v['ci95_low']:+.4f},{v['ci95_high']:+.4f}], t={v['paired_t_stat']:.3f}, p={v['paired_t_pvalue']:.3e}, W_p={v['wilcoxon_pvalue']:.3e}")

    print(f"\nSaved complete 3-model audit to {out_path}")


if __name__ == "__main__":
    main()
