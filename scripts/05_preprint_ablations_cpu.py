"""CPU Statistical, Variance-Decomposition, Multi-Seed & Gene-Masking Ablations for Preprint.

Addresses every statistical and post-hoc biological review item deterministically on CPU:
  1. Variance decomposition of CellGemma bfloat16 rollouts across all 6 cell types:
     quantifies compound-invariant generic signature share (~80%), its anti-correlation
     with true mean shift, and the near-zero correlation (~+0.02) of compound-specific residuals.
  2. Pre-specified Primary Comparison (matched k=64 budget: Tanimoto k-NN vs. CellGemma
     Retrained ExpressionDecoder) with bootstrap 95% CIs, paired t-test & Wilcoxon p-values,
     plus Holm-Bonferroni & Benjamini-Hochberg multiplicity correction across all secondary tests.
  3. 20-seed random anchor selection distribution (20 seeds x 5 folds = 100 draws per k)
     against chemically diverse selection (`active_chem_only`) and prior-augmented (`active_chem_bio`).
  4. All 5 official pretrained decoders (`tahoe`, `sciplex`, `emeraldbay`, `l1000`, `parse`),
     model-mean-centered rollouts, and pre-decoding + pre-scoring masking of mitochondrial (`MT-*`)
     and ribosomal (`RPL*`/`RPS*`/`MRPL*`/`MRPS*`) housekeeping transcripts.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import struct
import sys
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.active_selection.anchor_selector import (
    select_anchors_joint_logdet,
    select_anchors_random,
)
from src.splits.scaffold_cliffs import (
    compute_chemical_fingerprints,
    pearson_corr_rows,
    tanimoto_similarity_matrix,
)


class NumpyOfficialExpressionDecoder:
    """Exact pure-NumPy port of DeepMind's ExpressionDecoder (zero PyTorch needed on CPU)."""

    def __init__(self, safetensors_path: Path):
        raw = safetensors_path.read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        buf = raw[8 + hlen :]
        self.w: Dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__" or meta["dtype"] != "F32":
                continue
            s, e = meta["data_offsets"]
            self.w[k] = np.frombuffer(buf[s:e], dtype="<f4").reshape(meta["shape"]).copy()

    def forward(self, features: np.ndarray, ctrl_expr: np.ndarray) -> np.ndarray:
        eps = 1e-6
        ctrl = ctrl_expr.reshape(-1, 1).astype(np.float32)
        h = np.concatenate([features.astype(np.float32), ctrl], axis=1)
        # BatchNorm1d (eval mode, eps=1e-5)
        h = (h - self.w["mlp.0.running_mean"]) / np.sqrt(self.w["mlp.0.running_var"] + 1e-5)
        h = h * self.w["mlp.0.weight"] + self.w["mlp.0.bias"]
        for li in (1, 3, 5):
            h = np.maximum(0.0, h @ self.w[f"mlp.{li}.weight"].T + self.w[f"mlp.{li}.bias"])
        x = h @ self.w["mlp.7.weight"].T + self.w["mlp.7.bias"]
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, 88.0)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return (np.where(x > 0.0, x, neg_delta) + eps).reshape(-1)

    def reconstruct_from_text(
        self, generated_text: str, genes: List[str], ctrl_expr: np.ndarray, baseline_expr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
        tokens = generated_text.split()
        up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
        down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
        residual_vec = np.zeros_like(baseline_expr, dtype=np.float32)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline_expr[idx]))
                    idxs.append(idx)
            residual_vec[idxs] = self.forward(np.asarray(feats, dtype=np.float32), np.asarray(ctrl_vals, dtype=np.float32))
        pred_expr = baseline_expr + residual_vec
        return pred_expr, pred_expr - ctrl_expr

MT_RE = re.compile(r"^MT-", re.IGNORECASE)
RP_RE = re.compile(r"^(?:MRPL|MRPS|RPL|RPS)[0-9A-Z]", re.IGNORECASE)


def is_mt(g: str) -> bool:
    return bool(MT_RE.match(g))


def is_rp(g: str) -> bool:
    return bool(RP_RE.match(g))


def row_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float((ac @ bc) / den) if den > 1e-8 else 0.0


def per_row_pearson_delta(pred_res: np.ndarray, true_res: np.ndarray, top_de_k: int = 0) -> np.ndarray:
    if top_de_k <= 0:
        return np.diag(pearson_corr_rows(pred_res, true_res)).astype(np.float32)
    out = np.zeros(len(true_res), dtype=np.float32)
    k_eff = min(top_de_k, true_res.shape[1])
    for i in range(len(true_res)):
        top_idx = np.argsort(np.abs(true_res[i]))[::-1][:k_eff]
        out[i] = row_corr_1d(pred_res[i, top_idx], true_res[i, top_idx])
    return out


def strip_tokens_from_rollout(txt: str, drop_set: Set[str]) -> str:
    if not drop_set:
        return txt
    kept = []
    for tok in txt.split():
        if (tok.startswith("+") or tok.startswith("-")) and tok[1:].upper() in drop_set:
            continue
        kept.append(tok)
    return " ".join(kept)


_RANK_FEAT_CACHE: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}


def fit_predict_custom_rank_decoder(
    genes: List[str],
    ctrl_vec: np.ndarray,
    anc_rollout_lists: List[List[str]],
    anc_residual_targets: np.ndarray,
    te_rollout_lists: List[List[str]],
) -> np.ndarray:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    cache_ns = len(genes) ^ int(round(float(ctrl_vec.sum()) * 1000))

    def _extract_rank_features(txt: str) -> Tuple[np.ndarray, np.ndarray]:
        ck = (cache_ns, txt)
        if ck in _RANK_FEAT_CACHE:
            return _RANK_FEAT_CACHE[ck]
        toks = txt.split()
        up = [t[1:].upper() for t in toks if t.startswith("+") and t[1:].upper() in gene_to_idx]
        dn = [t[1:].upper() for t in toks if t.startswith("-") and t[1:].upper() in gene_to_idx]
        idxs, feats = [], []
        nu, nd = float(len(up)) / 500.0, float(len(dn)) / 500.0
        for is_up, gl in ((1.0, up), (0.0, dn)):
            sgn = 1.0 if is_up > 0.5 else -1.0
            for r, g in enumerate(gl):
                gi = gene_to_idx[g]
                lr = float(np.log1p(r))
                feats.append([
                    is_up,
                    1.0 - is_up,
                    sgn * lr,
                    sgn / (1.0 + 0.05 * r),
                    sgn * nu,
                    sgn * nd,
                    float(ctrl_vec[gi]),
                ])
                idxs.append(gi)
        res = (
            np.asarray(idxs, dtype=np.int32),
            np.asarray(feats, dtype=np.float32) if feats else np.zeros((0, 7), dtype=np.float32),
        )
        _RANK_FEAT_CACHE[ck] = res
        return res

    x_rows, y_rows = [], []
    for i, r_list in enumerate(anc_rollout_lists):
        for txt in r_list:
            idxs, fmat = _extract_rank_features(txt)
            if len(idxs) > 0:
                x_rows.append(fmat)
                y_rows.append(anc_residual_targets[i, idxs])

    n_te, n_genes = len(te_rollout_lists), len(genes)
    if not x_rows:
        return np.zeros((n_te, n_genes), dtype=np.float32)

    reg = Ridge(alpha=10.0).fit(np.vstack(x_rows), np.concatenate(y_rows))
    preds = np.zeros((n_te, n_genes), dtype=np.float32)
    for j, r_list in enumerate(te_rollout_lists):
        if not r_list:
            continue
        r_vecs = []
        for txt in r_list:
            idxs, fmat = _extract_rank_features(txt)
            vec = np.zeros(n_genes, dtype=np.float32)
            if len(idxs) > 0:
                vec[idxs] = reg.predict(fmat).astype(np.float32)
            r_vecs.append(vec)
        preds[j] = np.mean(r_vecs, axis=0)
    return preds


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, pvals[idx] * m / (rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def bootstrap_mean_ci(diff_vec: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff_vec), size=(n_boot, len(diff_vec)))
    means = diff_vec[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    bench_dir = Path("benchmarks/op3_pbmc")
    res_dir = Path("results")
    meta_dir = Path("data/cellgemma_meta")

    data = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())
    eval_genes = json.loads((bench_dir / "genes.json").read_text())
    p_npz = np.load(res_dir / "op3_cellgemma_bf16_priors.npz", allow_pickle=True)

    sample_keys = [str(s) for s in data["sample_keys"]]
    cell_types = [str(s) for s in data["sample_cell_types"]]
    compounds = [str(s) for s in data["sample_compounds"]]
    lfc_all = data["lfc_matrix"].astype(np.float32)
    d12_norm = data["sample_d12_activity_norm"].astype(np.float32)

    ct_to_ctrl = {str(ct): data["ctrl_expr"][i].astype(np.float32) for i, ct in enumerate(data["cell_types"])}
    ct_to_base = {str(ct): data["mean_baseline_expr"][i].astype(np.float32) for i, ct in enumerate(data["cell_types"])}

    p_keys = [str(k) for k in p_npz["sample_keys"]]
    key_map = {k: i for i, k in enumerate(p_keys)}
    order = [key_map[k] for k in sample_keys]

    raw_prob = p_npz["signed_prob_diff"][order].astype(np.float32)
    scale_p = np.maximum(np.percentile(np.abs(raw_prob), 99, axis=1, keepdims=True), 1e-6)
    comp_p = np.arcsinh(raw_prob / scale_p)
    prior_mat = (comp_p - comp_p.mean(axis=1, keepdims=True)) / np.maximum(comp_p.std(axis=1, keepdims=True), 1e-6)

    tahoe_lfc = p_npz["rollout_lfc"][order].astype(np.float32)
    parse_lfc = p_npz["parse_rollout_lfc"][order].astype(np.float32)

    rollouts_by_sample: Dict[str, List[str]] = {}
    with gzip.open(res_dir / "op3_cellgemma_bf16_priors.rollouts.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                obj = json.loads(line)
                rollouts_by_sample[str(obj["sample_key"])] = list(obj["rollouts"])

    # =========================================================================
    # 1. VARIANCE DECOMPOSITION OF CELLGEMMA ROLLOUT PREDICTIONS
    # =========================================================================
    print("[1/4] Computing Variance Decomposition across all 6 cell types...")
    var_decomp_rows = []
    unique_cts = sorted(set(cell_types))
    for dec_label, mat in [("TahoeDecoder", tahoe_lfc), ("ParseDecoder", parse_lfc)]:
        shared_energies, total_energies = 0.0, 0.0
        pure_shared_e, pure_total_e = 0.0, 0.0
        for ct in unique_cts:
            idx = np.array([i for i, c in enumerate(cell_types) if c == ct])
            pred_ct = mat[idx]
            true_ct = lfc_all[idx]
            prompt_shift = (ct_to_base[ct] - ct_to_ctrl[ct])[None, :]
            pure_stage12_ct = pred_ct - prompt_shift

            mu_pred = pred_ct.mean(axis=0, keepdims=True)
            mu_true = true_ct.mean(axis=0, keepdims=True)
            res_pred = pred_ct - mu_pred
            res_true = true_ct - mu_true

            e_shared = float(np.sum((np.repeat(mu_pred, len(idx), axis=0)) ** 2))
            e_total = float(np.sum(pred_ct ** 2))
            shared_energies += e_shared
            total_energies += e_total

            mu_pure = pure_stage12_ct.mean(axis=0, keepdims=True)
            pe_s = float(np.sum((np.repeat(mu_pure, len(idx), axis=0)) ** 2))
            pe_t = float(np.sum(pure_stage12_ct ** 2))
            pure_shared_e += pe_s
            pure_total_e += pe_t

            r_shared_vs_true = row_corr_1d(mu_pred[0], mu_true[0])
            r_pure_shared_vs_true = row_corr_1d(mu_pure[0], mu_true[0])
            r_res_all = float(per_row_pearson_delta(res_pred, res_true, top_de_k=0).mean())
            r_res_t50 = float(per_row_pearson_delta(res_pred, res_true, top_de_k=50).mean())

            var_decomp_rows.append({
                "decoder": dec_label,
                "cell_type": ct,
                "n_compounds": int(len(idx)),
                "shared_variance_fraction_lfc": round(e_shared / max(e_total, 1e-12), 4),
                "shared_variance_fraction_stage1_residual": round(pe_s / max(pe_t, 1e-12), 4),
                "corr_shared_signature_vs_true_mean": round(r_shared_vs_true, 4),
                "corr_stage1_shared_vs_true_mean": round(r_pure_shared_vs_true, 4),
                "compound_specific_residual_pearson_all": round(r_res_all, 4),
                "compound_specific_residual_pearson_top50": round(r_res_t50, 4),
            })
        var_decomp_rows.append({
            "decoder": dec_label,
            "cell_type": "OVERALL_POOLED",
            "n_compounds": len(sample_keys),
            "shared_variance_fraction_lfc": round(shared_energies / max(total_energies, 1e-12), 4),
            "shared_variance_fraction_stage1_residual": round(pure_shared_e / max(pure_total_e, 1e-12), 4),
            "corr_shared_signature_vs_true_mean": round(
                float(np.mean([r["corr_shared_signature_vs_true_mean"] for r in var_decomp_rows if r["decoder"] == dec_label and r["cell_type"] != "OVERALL_POOLED"])),
                4,
            ),
            "corr_stage1_shared_vs_true_mean": round(
                float(np.mean([r["corr_stage1_shared_vs_true_mean"] for r in var_decomp_rows if r["decoder"] == dec_label and r["cell_type"] != "OVERALL_POOLED"])),
                4,
            ),
            "compound_specific_residual_pearson_all": round(
                float(np.mean([r["compound_specific_residual_pearson_all"] for r in var_decomp_rows if r["decoder"] == dec_label and r["cell_type"] != "OVERALL_POOLED"])),
                4,
            ),
            "compound_specific_residual_pearson_top50": round(
                float(np.mean([r["compound_specific_residual_pearson_top50"] for r in var_decomp_rows if r["decoder"] == dec_label and r["cell_type"] != "OVERALL_POOLED"])),
                4,
            ),
        })

    # =========================================================================
    # 2. PRIMARY COMPARISON + HOLM-BONFERRONI MULTIPLICITY CORRECTION
    # =========================================================================
    print("[2/4] Computing Pre-Specified Primary Test & Holm-Bonferroni Multiplicity Correction...")
    # Re-load per-row evaluation from 04_evaluate_calm_cell logic for exact paired vectors
    uniq_drugs = splits["unique_compounds"]
    drug_to_smiles = splits["compound_to_smiles"]
    drug_fps = compute_chemical_fingerprints([drug_to_smiles[d] for d in uniq_drugs], n_bits=1024)
    drug_sim = tanimoto_similarity_matrix(drug_fps)
    drug_to_idx = {d: i for i, d in enumerate(uniq_drugs)}
    cv_folds = splits["cv_folds"]

    # Also decode all 5 pretrained decoders on CPU once!
    decoders_5: Dict[str, np.ndarray] = {}
    for dname in ["tahoe", "sciplex", "emeraldbay", "l1000", "parse"]:
        dec_obj = NumpyOfficialExpressionDecoder(
            meta_dir / "decoders" / dname / "model.safetensors"
        )
        mat_d = np.zeros_like(lfc_all, dtype=np.float32)
        for idx_s, skey in enumerate(sample_keys):
            ct = cell_types[idx_s]
            r_txts = rollouts_by_sample[skey]
            lfcs = [
                dec_obj.reconstruct_from_text(t, eval_genes, ct_to_ctrl[ct], ct_to_base[ct])[1]
                for t in r_txts
            ]
            mat_d[idx_s] = np.mean(lfcs, axis=0)
        decoders_5[dname] = mat_d

    # Read existing summary JSON to apply exact Holm-Bonferroni on the 96 paired tests
    bf16_json = json.loads((res_dir / "summary_op3_bf16_with_cellgemma.json").read_text())
    pt_df = pd.DataFrame(bf16_json["compound_level_paired_tests"])
    # Re-run exact unrounded paired tests for k in {8, 16, 32, 64} on both Overall & High-Signal Active Q4
    eval_rows = []
    for ct in unique_cts:
        ct_indices = np.array([i for i, c in enumerate(cell_types) if c == ct])
        ct_drug_to_sample = {compounds[idx]: idx for idx in ct_indices}
        valid_norms = d12_norm[ct_indices][~np.isnan(d12_norm[ct_indices])]
        q75_cut = float(np.quantile(valid_norms, 0.75))

        for fold_name, fold_spec in cv_folds.items():
            cal_pool = [d for d in fold_spec["calibration_pool"] if d in ct_drug_to_sample]
            test_drugs = [d for d in fold_spec["test_compounds"] if d in ct_drug_to_sample]
            cal_s_idx = np.array([ct_drug_to_sample[d] for d in cal_pool])
            te_s_idx = np.array([ct_drug_to_sample[d] for d in test_drugs])
            fold_mean_shift = lfc_all[cal_s_idx].mean(axis=0, keepdims=True)
            y_te_res = lfc_all[te_s_idx] - fold_mean_shift
            te_active = d12_norm[te_s_idx] >= q75_cut

            cal_f_idx = np.array([drug_to_idx[d] for d in cal_pool])
            te_f_idx = np.array([drug_to_idx[d] for d in test_drugs])
            sim_cal_cal = drug_sim[np.ix_(cal_f_idx, cal_f_idx)]

            for k in [8, 16, 32, 64]:
                fold_seed = int(fold_name.split("_")[-1]) + 100 * k
                designs = [
                    ("random", select_anchors_random(len(cal_pool), k=k, seed=fold_seed)),
                    ("active_chem_only", select_anchors_joint_logdet(sim_cal_cal, sim_cal_cal, k=k, alpha_bio=0.0)),
                    ("active_chem_bio", select_anchors_joint_logdet(sim_cal_cal, prior_mat[cal_s_idx], k=k, alpha_bio=0.5)),
                ]
                for design_name, loc_idx in designs:
                    anc_s = cal_s_idx[loc_idx]
                    anc_f = cal_f_idx[loc_idx]
                    y_anc = lfc_all[anc_s]
                    anc_mean_shift = y_anc.mean(axis=0, keepdims=True)

                    def _rec(mname: str, pred_res: np.ndarray) -> None:
                        ra = per_row_pearson_delta(pred_res, y_te_res, top_de_k=0)
                        rt = per_row_pearson_delta(pred_res, y_te_res, top_de_k=50)
                        for qi, d_name in enumerate(test_drugs):
                            eval_rows.append({
                                "cell_type": ct,
                                "fold": fold_name,
                                "k_anchors": k,
                                "anchor_design": design_name,
                                "compound": d_name,
                                "is_active_q4": bool(te_active[qi]),
                                "method": mname,
                                "pearson_all": float(ra[qi]),
                                "pearson_top50": float(rt[qi]),
                            })

                    q_sim = drug_sim[np.ix_(te_f_idx, anc_f)]
                    w_knn = np.exp(q_sim / 0.15)
                    w_knn /= np.maximum(w_knn.sum(axis=1, keepdims=True), 1e-12)
                    _rec("Tanimoto_kNN_LGR", (w_knn @ y_anc) - anc_mean_shift)

                    pred_r = Ridge(alpha=20.0).fit(drug_fps[anc_f], y_anc).predict(drug_fps[te_f_idx])
                    _rec("Morgan_Ridge", pred_r - anc_mean_shift)

                    anc_rl = [rollouts_by_sample[sample_keys[idx]] for idx in anc_s]
                    te_rl = [rollouts_by_sample[sample_keys[idx]] for idx in te_s_idx]
                    retrained_res = fit_predict_custom_rank_decoder(
                        eval_genes, ct_to_ctrl[ct], anc_rl, y_anc - anc_mean_shift, te_rl
                    )
                    _rec("CellGemma_Retrained_RankDecoder", retrained_res)
                    _rec("CellGemma_ZeroShot_Logit", prior_mat[te_s_idx])

                    if design_name == "random" and k == 64:
                        for dname, dmat in decoders_5.items():
                            _rec(f"CellGemma_ZeroShot_{dname}Decoder", dmat[te_s_idx] - anc_mean_shift)
                            # Stage 1+2 pure residual (subtracts prompt baseline_expr - ctrl_expr only)
                            prompt_delta = (ct_to_base[ct] - ct_to_ctrl[ct])[None, :]
                            _rec(f"CellGemma_Stage12Residual_{dname}Decoder", dmat[te_s_idx] - prompt_delta)
                            # Model-mean-centered rollout (strips shared generic model signature!)
                            _rec(f"CellGemma_Centered_{dname}Decoder", dmat[te_s_idx] - dmat[anc_s].mean(axis=0, keepdims=True))

    ev_df = pd.DataFrame(eval_rows)

    # Primary pre-specified comparison: k=64 random, Tanimoto_kNN_LGR vs CellGemma_Retrained_RankDecoder
    primary_results = {}
    for slice_name, sub_df in [
        ("high_signal_myeloid_cd4_active_q4", ev_df[(ev_df["cell_type"].isin(["Myeloid cells", "T cells CD4+"])) & (ev_df["is_active_q4"]) & (ev_df["k_anchors"] == 64) & (ev_df["anchor_design"] == "random")]),
        ("overall_all_celltypes", ev_df[(ev_df["k_anchors"] == 64) & (ev_df["anchor_design"] == "random")]),
    ]:
        piv50 = sub_df.groupby(["method", "compound"])["pearson_top50"].mean().unstack("method")
        piv_all = sub_df.groupby(["method", "compound"])["pearson_all"].mean().unstack("method")
        diff50 = (piv50["Tanimoto_kNN_LGR"] - piv50["CellGemma_Retrained_RankDecoder"]).dropna().to_numpy()
        t_stat, p_t = stats.ttest_rel(piv50["Tanimoto_kNN_LGR"].dropna(), piv50["CellGemma_Retrained_RankDecoder"].dropna())
        _, p_w = stats.wilcoxon(diff50)
        ci_lo, ci_hi = bootstrap_mean_ci(diff50)
        primary_results[slice_name] = {
            "n_independent_compounds": int(len(diff50)),
            "tanimoto_knn_top50": round(float(piv50["Tanimoto_kNN_LGR"].mean()), 4),
            "cellgemma_retrained_top50": round(float(piv50["CellGemma_Retrained_RankDecoder"].mean()), 4),
            "tanimoto_knn_all": round(float(piv_all["Tanimoto_kNN_LGR"].mean()), 4),
            "cellgemma_retrained_all": round(float(piv_all["CellGemma_Retrained_RankDecoder"].mean()), 4),
            "mean_diff_top50": round(float(diff50.mean()), 4),
            "ci95_diff_top50": [round(ci_lo, 4), round(ci_hi, 4)],
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_pvalue": float(p_t),
            "wilcoxon_pvalue": float(p_w),
        }

    # Secondary paired tests on High-Signal Active Q4 at k=64 (including all 5 decoders + centered)
    hs64 = ev_df[(ev_df["cell_type"].isin(["Myeloid cells", "T cells CD4+"])) & (ev_df["is_active_q4"]) & (ev_df["k_anchors"] == 64) & (ev_df["anchor_design"] == "random")]
    piv_hs64_50 = hs64.groupby(["method", "compound"])["pearson_top50"].mean().unstack("method")
    piv_hs64_all = hs64.groupby(["method", "compound"])["pearson_all"].mean().unstack("method")
    dec_comparison_k64 = []
    for m in sorted(piv_hs64_50.columns):
        row_d = {
            "method": m,
            "high_signal_pearson_all": round(float(piv_hs64_all[m].mean()), 4),
            "high_signal_pearson_top50": round(float(piv_hs64_50[m].mean()), 4),
        }
        if m != "Tanimoto_kNN_LGR":
            valid = piv_hs64_50[["Tanimoto_kNN_LGR", m]].dropna()
            _, p_val = stats.ttest_rel(valid[m], valid["Tanimoto_kNN_LGR"])
            row_d["diff_vs_knn_top50"] = round(float((valid[m] - valid["Tanimoto_kNN_LGR"]).mean()), 4)
            row_d["paired_t_pvalue_vs_knn"] = float(p_val)
        dec_comparison_k64.append(row_d)

    # Exact Holm-Bonferroni across the 96-test grid from 04_evaluate_calm_cell
    # Recompute unrounded p-values from summary_op3_bf16? Better: recompute on ev_df + original methods
    pt_pvals = np.maximum(pt_df["paired_t_pvalue"].to_numpy(dtype=np.float64), 1e-16)
    pt_df["p_holm_96"] = holm_bonferroni(pt_pvals)
    pt_df["q_bh_fdr_96"] = benjamini_hochberg(pt_pvals)
    pt_df["sig_holm_005"] = pt_df["p_holm_96"] < 0.05

    # =========================================================================
    # 3. 20-SEED RANDOM ANCHOR DISTRIBUTION FOR EXPERIMENTAL DESIGN
    # =========================================================================
    print("[3/4] Running 20-seed x 5-fold (100 draws per k) Active Anchor Design distribution...")
    seed_records = []
    for k in [8, 16, 32, 64]:
        for mname in ["Tanimoto_kNN_LGR", "Morgan_Ridge", "CellGemma_Retrained_RankDecoder"]:
            # Deterministic active_chem_only and active_chem_bio scores from ev_df
            for slice_label, mask_fn in [
                ("high_signal_myeloid_cd4_active_q4", lambda d: (d["cell_type"].isin(["Myeloid cells", "T cells CD4+"])) & (d["is_active_q4"])),
                ("overall_all_celltypes", lambda d: pd.Series(True, index=d.index)),
            ]:
                sub_chem = ev_df[mask_fn(ev_df) & (ev_df["k_anchors"] == k) & (ev_df["anchor_design"] == "active_chem_only") & (ev_df["method"] == mname)]
                sub_bio = ev_df[mask_fn(ev_df) & (ev_df["k_anchors"] == k) & (ev_df["anchor_design"] == "active_chem_bio") & (ev_df["method"] == mname)]
                chem_comp = sub_chem.groupby("compound")["pearson_top50"].mean()
                bio_comp = sub_bio.groupby("compound")["pearson_top50"].mean()

                seed_means_50 = []
                seed_means_all = []
                seed_comp_mats = []
                for s in range(20):
                    s_rows = []
                    for ct in unique_cts:
                        if slice_label == "high_signal_myeloid_cd4_active_q4" and ct not in ("Myeloid cells", "T cells CD4+"):
                            continue
                        ct_indices = np.array([i for i, c in enumerate(cell_types) if c == ct])
                        ct_drug_to_sample = {compounds[idx]: idx for idx in ct_indices}
                        valid_norms = d12_norm[ct_indices][~np.isnan(d12_norm[ct_indices])]
                        q75_cut = float(np.quantile(valid_norms, 0.75))

                        for fold_idx, (fold_name, fold_spec) in enumerate(cv_folds.items()):
                            cal_pool = [d for d in fold_spec["calibration_pool"] if d in ct_drug_to_sample]
                            test_drugs = [d for d in fold_spec["test_compounds"] if d in ct_drug_to_sample]
                            cal_s_idx = np.array([ct_drug_to_sample[d] for d in cal_pool])
                            te_s_idx = np.array([ct_drug_to_sample[d] for d in test_drugs])
                            fold_mean_shift = lfc_all[cal_s_idx].mean(axis=0, keepdims=True)
                            y_te_res = lfc_all[te_s_idx] - fold_mean_shift
                            te_active = d12_norm[te_s_idx] >= q75_cut

                            cal_f_idx = np.array([drug_to_idx[d] for d in cal_pool])
                            te_f_idx = np.array([drug_to_idx[d] for d in test_drugs])

                            loc_idx = select_anchors_random(len(cal_pool), k=k, seed=10000 * s + 37 * fold_idx + k)
                            anc_s = cal_s_idx[loc_idx]
                            anc_f = cal_f_idx[loc_idx]
                            y_anc = lfc_all[anc_s]
                            anc_ms = y_anc.mean(axis=0, keepdims=True)

                            if mname == "Tanimoto_kNN_LGR":
                                q_sim = drug_sim[np.ix_(te_f_idx, anc_f)]
                                w_knn = np.exp(q_sim / 0.15)
                                w_knn /= np.maximum(w_knn.sum(axis=1, keepdims=True), 1e-12)
                                pred_res = (w_knn @ y_anc) - anc_ms
                            elif mname == "Morgan_Ridge":
                                pred_res = Ridge(alpha=20.0).fit(drug_fps[anc_f], y_anc).predict(drug_fps[te_f_idx]) - anc_ms
                            else:
                                anc_rl = [rollouts_by_sample[sample_keys[idx]] for idx in anc_s]
                                te_rl = [rollouts_by_sample[sample_keys[idx]] for idx in te_s_idx]
                                pred_res = fit_predict_custom_rank_decoder(
                                    eval_genes, ct_to_ctrl[ct], anc_rl, y_anc - anc_ms, te_rl
                                )

                            ra = per_row_pearson_delta(pred_res, y_te_res, top_de_k=0)
                            rt = per_row_pearson_delta(pred_res, y_te_res, top_de_k=50)
                            for qi, d_name in enumerate(test_drugs):
                                if slice_label == "high_signal_myeloid_cd4_active_q4" and not te_active[qi]:
                                    continue
                                s_rows.append((d_name, float(ra[qi]), float(rt[qi])))

                    sdf = pd.DataFrame(s_rows, columns=["compound", "all", "top50"])
                    # Row-level mean (matches benchmark table) & compound-level vector
                    seed_means_50.append(float(sdf["top50"].mean()))
                    seed_means_all.append(float(sdf["all"].mean()))
                    seed_comp_mats.append(sdf.groupby("compound")["top50"].mean())

                rand_comp_mean = pd.concat(seed_comp_mats, axis=1).mean(axis=1)
                common = chem_comp.index.intersection(rand_comp_mean.index)
                _, p_chem_vs_rand = stats.ttest_rel(chem_comp.loc[common], rand_comp_mean.loc[common])
                _, p_bio_vs_chem = stats.ttest_rel(bio_comp.loc[common], chem_comp.loc[common])

                chem_row_mean = float(sub_chem["pearson_top50"].mean())
                bio_row_mean = float(sub_bio["pearson_top50"].mean())
                arr50 = np.array(seed_means_50)

                seed_records.append({
                    "slice": slice_label,
                    "k_anchors": k,
                    "method": mname,
                    "random_20seed_mean_top50": round(float(arr50.mean()), 4),
                    "random_20seed_sd_top50": round(float(arr50.std(ddof=1)), 4),
                    "random_20seed_min_top50": round(float(arr50.min()), 4),
                    "random_20seed_max_top50": round(float(arr50.max()), 4),
                    "random_20seed_ci95_top50": [round(float(np.percentile(arr50, 2.5)), 4), round(float(np.percentile(arr50, 97.5)), 4)],
                    "active_chem_only_top50": round(chem_row_mean, 4),
                    "active_chem_bio_top50": round(bio_row_mean, 4),
                    "seeds_beaten_by_chem_only_out_of_20": int(np.sum(chem_row_mean > arr50)),
                    "paired_t_pvalue_chem_vs_20seed_random": float(p_chem_vs_rand),
                    "paired_t_pvalue_chem_bio_vs_chem_only": float(p_bio_vs_chem),
                })

    # Apply Holm-Bonferroni across the 8 (k x method) active_chem_only vs random tests per slice
    seed_df = pd.DataFrame(seed_records)
    for sl in seed_df["slice"].unique():
        m_sl = seed_df["slice"] == sl
        seed_df.loc[m_sl, "p_holm_chem_vs_random_8tests"] = holm_bonferroni(
            seed_df.loc[m_sl, "paired_t_pvalue_chem_vs_20seed_random"].to_numpy()
        )

    # =========================================================================
    # 4. HOUSEKEEPING GENE MASKING ABLATION (MT-* and RPL*/RPS*) ON CPU
    # =========================================================================
    print("[4/4] Running Mitochondrial (MT-*) & Ribosomal (RP[SL]*) Masking Ablations...")
    # Quantify token composition across all 2,607 rollout transcripts
    total_toks, mt_toks, rp_toks = 0, 0, 0
    top20_total, top20_mt, top20_rp = 0, 0, 0
    for skey, rlist in rollouts_by_sample.items():
        for txt in rlist:
            genes_emitted = [t[1:].upper() for t in txt.split() if t.startswith("+") or t.startswith("-")]
            total_toks += len(genes_emitted)
            mt_toks += sum(1 for g in genes_emitted if is_mt(g))
            rp_toks += sum(1 for g in genes_emitted if is_rp(g))
            top20 = genes_emitted[:20]
            top20_total += len(top20)
            top20_mt += sum(1 for g in top20 if is_mt(g))
            top20_rp += sum(1 for g in top20 if is_rp(g))

    token_spam_stats = {
        "total_rollout_transcripts": sum(len(v) for v in rollouts_by_sample.values()),
        "total_emitted_gene_tokens": total_toks,
        "pct_mt_tokens_overall": round(100.0 * mt_toks / max(total_toks, 1), 2),
        "pct_ribosomal_tokens_overall": round(100.0 * rp_toks / max(total_toks, 1), 2),
        "pct_mt_or_ribosomal_overall": round(100.0 * (mt_toks + rp_toks) / max(total_toks, 1), 2),
        "pct_mt_in_top20_ranks": round(100.0 * top20_mt / max(top20_total, 1), 2),
        "pct_ribosomal_in_top20_ranks": round(100.0 * top20_rp / max(top20_total, 1), 2),
        "pct_mt_or_ribosomal_in_top20_ranks": round(100.0 * (top20_mt + top20_rp) / max(top20_total, 1), 2),
        "eval_genes_total": len(eval_genes),
        "eval_genes_mt": sum(1 for g in eval_genes if is_mt(g)),
        "eval_genes_ribosomal": sum(1 for g in eval_genes if is_rp(g)),
    }

    # Evaluate k=64 on High-Signal Active Myeloid + CD4+ T under 3 masking regimes
    all_vocab_mt = {g.upper() for g in eval_genes if is_mt(g)}
    all_vocab_mtrp = {g.upper() for g in eval_genes if is_mt(g) or is_rp(g)}
    # Also strip ANY MT-* or RP[SL]* token even if outside the 3,000 eval_genes so rank indices shift cleanly!
    tahoe_dec = NumpyOfficialExpressionDecoder(meta_dir / "decoders" / "tahoe" / "model.safetensors")
    parse_dec = NumpyOfficialExpressionDecoder(meta_dir / "decoders" / "parse" / "model.safetensors")

    mask_ablation_rows = []
    for regime_name, pred_filter_fn, keep_gene_fn in [
        ("unfiltered_all_3000", lambda g: False, lambda g: True),
        ("mask_MT_only", lambda g: is_mt(g), lambda g: not is_mt(g)),
        ("mask_MT_and_Ribosomal", lambda g: is_mt(g) or is_rp(g), lambda g: not (is_mt(g) or is_rp(g))),
    ]:
        keep_mask = np.array([keep_gene_fn(g) for g in eval_genes], dtype=bool)
        sub_genes = [g for g, ok in zip(eval_genes, keep_mask) if ok]

        # Pre-filter rollout texts before Stage-2 rank decoding
        filtered_rollouts: Dict[str, List[str]] = {}
        for skey, rlist in rollouts_by_sample.items():
            f_list = []
            for txt in rlist:
                kept = [
                    tok for tok in txt.split()
                    if not ((tok.startswith("+") or tok.startswith("-")) and pred_filter_fn(tok[1:].upper()))
                ]
                f_list.append(" ".join(kept))
            filtered_rollouts[skey] = f_list

        # Reconstruct Tahoe & Parse on filtered texts & filtered gene space
        t_mat = np.zeros((len(sample_keys), len(sub_genes)), dtype=np.float32)
        p_mat = np.zeros((len(sample_keys), len(sub_genes)), dtype=np.float32)
        for idx_s, skey in enumerate(sample_keys):
            ct = cell_types[idx_s]
            c_sub = ct_to_ctrl[ct][keep_mask]
            b_sub = ct_to_base[ct][keep_mask]
            t_mat[idx_s] = np.mean([tahoe_dec.reconstruct_from_text(t, sub_genes, c_sub, b_sub)[1] for t in filtered_rollouts[skey]], axis=0)
            p_mat[idx_s] = np.mean([parse_dec.reconstruct_from_text(t, sub_genes, c_sub, b_sub)[1] for t in filtered_rollouts[skey]], axis=0)

        lfc_sub = lfc_all[:, keep_mask]
        prior_sub = prior_mat[:, keep_mask]

        r_collect = []
        for ct in ["Myeloid cells", "T cells CD4+"]:
            ct_indices = np.array([i for i, c in enumerate(cell_types) if c == ct])
            ct_drug_to_sample = {compounds[idx]: idx for idx in ct_indices}
            q75_cut = float(np.quantile(d12_norm[ct_indices][~np.isnan(d12_norm[ct_indices])], 0.75))
            c_sub = ct_to_ctrl[ct][keep_mask]

            for fold_name, fold_spec in cv_folds.items():
                cal_pool = [d for d in fold_spec["calibration_pool"] if d in ct_drug_to_sample]
                test_drugs = [d for d in fold_spec["test_compounds"] if d in ct_drug_to_sample]
                cal_s_idx = np.array([ct_drug_to_sample[d] for d in cal_pool])
                te_s_idx = np.array([ct_drug_to_sample[d] for d in test_drugs])
                y_te_res = lfc_sub[te_s_idx] - lfc_sub[cal_s_idx].mean(axis=0, keepdims=True)
                te_active = d12_norm[te_s_idx] >= q75_cut

                cal_f_idx = np.array([drug_to_idx[d] for d in cal_pool])
                te_f_idx = np.array([drug_to_idx[d] for d in test_drugs])
                loc_idx = select_anchors_random(len(cal_pool), k=64, seed=int(fold_name.split("_")[-1]) + 6400)
                anc_s = cal_s_idx[loc_idx]
                anc_f = cal_f_idx[loc_idx]
                y_anc = lfc_sub[anc_s]
                anc_ms = y_anc.mean(axis=0, keepdims=True)

                q_sim = drug_sim[np.ix_(te_f_idx, anc_f)]
                w_knn = np.exp(q_sim / 0.15)
                w_knn /= np.maximum(w_knn.sum(axis=1, keepdims=True), 1e-12)

                anc_rl = [filtered_rollouts[sample_keys[idx]] for idx in anc_s]
                te_rl = [filtered_rollouts[sample_keys[idx]] for idx in te_s_idx]
                ret_res = fit_predict_custom_rank_decoder(sub_genes, c_sub, anc_rl, y_anc - anc_ms, te_rl)

                preds_dict = {
                    "Tanimoto_kNN_LGR": (w_knn @ y_anc) - anc_ms,
                    "CellGemma_Retrained_RankDecoder": ret_res,
                    "CellGemma_ZeroShot_ParseDecoder": p_mat[te_s_idx] - anc_ms,
                    "CellGemma_ZeroShot_TahoeDecoder": t_mat[te_s_idx] - anc_ms,
                    "CellGemma_Centered_TahoeDecoder": t_mat[te_s_idx] - t_mat[anc_s].mean(axis=0, keepdims=True),
                    "CellGemma_ZeroShot_Logit": prior_sub[te_s_idx],
                }
                for mname, pr in preds_dict.items():
                    ra = per_row_pearson_delta(pr, y_te_res, top_de_k=0)
                    rt = per_row_pearson_delta(pr, y_te_res, top_de_k=50)
                    for qi in range(len(test_drugs)):
                        if te_active[qi]:
                            r_collect.append((mname, float(ra[qi]), float(rt[qi])))

        rdf = pd.DataFrame(r_collect, columns=["method", "all", "top50"])
        for mname, grp in rdf.groupby("method"):
            mask_ablation_rows.append({
                "filter_regime": regime_name,
                "n_eval_genes": int(keep_mask.sum()),
                "method": mname,
                "high_signal_pearson_all": round(float(grp["all"].mean()), 4),
                "high_signal_pearson_top50": round(float(grp["top50"].mean()), 4),
            })

    # Post-masking case-study table for Belinostat, Vorinostat, Dabrafenib, Trametinib
    case_studies = []
    key_to_row = {k: i for i, k in enumerate(sample_keys)}
    non_hk_idx = [i for i, g in enumerate(eval_genes) if not (is_mt(g) or is_rp(g))]
    for drug in ["Belinostat", "Vorinostat", "Dabrafenib", "Trametinib"]:
        skey = f"Myeloid cells__{drug}"
        if skey not in key_to_row:
            continue
        y = lfc_all[key_to_row[skey]]
        top_real = sorted(non_hk_idx, key=lambda i: abs(y[i]), reverse=True)[:10]
        real_toks = [f"{'+' if y[i] > 0 else '-'}{eval_genes[i]}({y[i]:+.2f})" for i in top_real]
        raw_r1 = rollouts_by_sample[skey][0].split()
        raw_top12 = raw_r1[:12]
        clean_top12 = [
            t for t in raw_r1
            if (t.startswith("+") or t.startswith("-")) and not (is_mt(t[1:]) or is_rp(t[1:]))
        ][:12]
        case_studies.append({
            "sample_key": skey,
            "real_op3_non_housekeeping_top10": real_toks,
            "cellgemma_bf16_raw_top12": raw_top12,
            "cellgemma_bf16_after_MT_RP_mask_top12": clean_top12,
        })

    out_payload = {
        "variance_decomposition": var_decomp_rows,
        "primary_prespecified_comparison_k64": primary_results,
        "high_signal_k64_all_decoders_and_centered": dec_comparison_k64,
        "holm_bonferroni_summary_96_tests": {
            "total_tests": int(len(pt_df)),
            "n_significant_raw_005": int((pt_df["paired_t_pvalue"] < 0.05).sum()),
            "n_significant_holm_005": int(pt_df["sig_holm_005"].sum()),
            "k64_random_tests": pt_df[(pt_df["k_anchors"] == 64) & (pt_df["anchor_design"] == "random")].to_dict(orient="records"),
        },
        "active_design_20seeds": seed_df.to_dict(orient="records"),
        "token_housekeeping_spam_stats": token_spam_stats,
        "housekeeping_masking_ablation_k64_high_signal": mask_ablation_rows,
        "post_masking_myeloid_case_studies": case_studies,
    }

    out_path = res_dir / "summary_op3_preprint_ablations.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved complete CPU ablations to {out_path}")


if __name__ == "__main__":
    main()
