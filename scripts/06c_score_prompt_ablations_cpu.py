"""Score All 6 Input-Prompt & Preprocessing Ablations on Active OP3 Myeloid & CD4+ T Drugs.

Compares on the exact same 71 top-quartile active primary human immune conditions:
  0. `baseline_parse_1uM` (original 869-prompt bfloat16 run: Parse mean_delta_global, 1 uM, raw Source)
  1. `tahoe_matched` (Tahoe mean_delta_global + Tahoe decoder, 1 uM, raw Source)
  2. `sciplex_matched` (SciPlex mean_delta_global + SciPlex decoder, 1 uM, raw Source)
  3. `op3_fold_mean_global` (Out-of-fold empirical OP3 drug mean_delta_global, 1 uM, raw Source)
  4. `clean_source_no_mt_rp` (MT-* and RP[SL]* stripped from Source & Mean Global, 1 uM)
  5. `high_dose_10uM` (Concentration: 10 uM + Tahoe mean_delta_global + Tahoe decoder)
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import struct
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.splits.scaffold_cliffs import pearson_corr_rows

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
    for i in range(len(true_res)):
        top_idx = np.argsort(np.abs(true_res[i]))[::-1][:top_de_k]
        out[i] = row_corr_1d(pred_res[i, top_idx], true_res[i, top_idx])
    return out


class NumpyOfficialExpressionDecoder:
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
        h = (h - self.w["mlp.0.running_mean"]) / np.sqrt(self.w["mlp.0.running_var"] + 1e-5)
        h = h * self.w["mlp.0.weight"] + self.w["mlp.0.bias"]
        for li in (1, 3, 5):
            h = np.maximum(0.0, h @ self.w[f"mlp.{li}.weight"].T + self.w[f"mlp.{li}.bias"])
        x = h @ self.w["mlp.7.weight"].T + self.w["mlp.7.bias"]
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, 88.0)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return (np.where(x > 0.0, x, neg_delta) + eps).reshape(-1)

    def reconstruct_residual_only(
        self, generated_text: str, genes: List[str], baseline_expr: np.ndarray
    ) -> np.ndarray:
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
        return residual_vec


def main() -> None:
    bench_dir = Path("benchmarks/op3_pbmc")
    res_dir = Path("results")
    meta_dir = Path("data/cellgemma_meta")

    data = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())
    eval_genes = json.loads((bench_dir / "genes.json").read_text())

    sample_keys = [str(s) for s in data["sample_keys"]]
    key_to_idx = {k: i for i, k in enumerate(sample_keys)}
    cell_types = [str(s) for s in data["sample_cell_types"]]
    compounds = [str(s) for s in data["sample_compounds"]]
    lfc_all = data["lfc_matrix"].astype(np.float32)
    ct_to_ctrl = {str(ct): data["ctrl_expr"][i].astype(np.float32) for i, ct in enumerate(data["cell_types"])}

    # Out-of-fold true residual y_te_res for every condition
    comp_to_cal_pool: Dict[str, list] = {}
    for _, fspec in splits["cv_folds"].items():
        for td in fspec["test_compounds"]:
            comp_to_cal_pool[td] = fspec["calibration_pool"]

    ct_drug_to_idx = {(cell_types[i], compounds[i]): i for i in range(len(sample_keys))}
    true_oof_res: Dict[str, np.ndarray] = {}
    oof_mean_shift_by_key: Dict[str, np.ndarray] = {}
    for skey in sample_keys:
        i = key_to_idx[skey]
        ct, dr = cell_types[i], compounds[i]
        cal_idxs = [ct_drug_to_idx[(ct, cd)] for cd in comp_to_cal_pool[dr] if (ct, cd) in ct_drug_to_idx]
        ms = lfc_all[cal_idxs].mean(axis=0)
        oof_mean_shift_by_key[skey] = ms
        true_oof_res[skey] = lfc_all[i] - ms

    # Load baseline bfloat16 priors & rollouts
    base_npz = np.load(res_dir / "op3_cellgemma_bf16_priors.npz", allow_pickle=True)
    base_kmap = {str(k): i for i, k in enumerate(base_npz["sample_keys"])}
    base_rollouts: Dict[str, List[str]] = {}
    with gzip.open(res_dir / "op3_cellgemma_bf16_priors.rollouts.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                o = json.loads(line)
                base_rollouts[str(o["sample_key"])] = list(o["rollouts"])

    # Load new 5-variant prompt ablations
    abl_npz = np.load(res_dir / "op3_prompt_ablations_bf16.npz", allow_pickle=True)
    abl_rollouts: Dict[Tuple[str, str], List[str]] = {}
    active_skeys_ordered: List[str] = []
    with gzip.open(res_dir / "op3_prompt_ablations_bf16.rollouts.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                o = json.loads(line)
                abl_rollouts[(str(o["variant"]), str(o["sample_key"]))] = list(o["rollouts"])
                if o["variant"] == "tahoe_matched":
                    active_skeys_ordered.append(str(o["sample_key"]))

    abl_prob_map: Dict[Tuple[str, str], np.ndarray] = {}
    for i in range(len(abl_npz["ablation_ids"])):
        abl_prob_map[(str(abl_npz["variants"][i]), str(abl_npz["sample_keys"][i]))] = abl_npz["signed_prob_diff"][i].astype(np.float32)

    # Decoders & matched mean_delta_global vectors on the 3,000 eval genes
    dec_tahoe = NumpyOfficialExpressionDecoder(meta_dir / "decoders/tahoe/model.safetensors")
    dec_sciplex = NumpyOfficialExpressionDecoder(meta_dir / "decoders/sciplex/model.safetensors")
    dec_parse = NumpyOfficialExpressionDecoder(meta_dir / "decoders/parse/model.safetensors")

    md_vecs = {}
    for dname in ["parse", "tahoe", "sciplex"]:
        md = {k.upper(): float(v) for k, v in json.loads((meta_dir / f"decoders/{dname}/mean_delta_global.json").read_text()).items()}
        md_vecs[dname] = np.array([md.get(g.upper(), 0.0) for g in eval_genes], dtype=np.float32)

    variant_specs = [
        ("baseline_parse_1uM", dec_parse, "parse"),
        ("tahoe_matched", dec_tahoe, "tahoe"),
        ("sciplex_matched", dec_sciplex, "sciplex"),
        ("op3_fold_mean_global", dec_tahoe, "op3_oof"),
        ("clean_source_no_mt_rp", dec_tahoe, "op3_oof"),
        ("high_dose_10uM", dec_tahoe, "tahoe"),
    ]

    summary_rows = []
    belinostat_table = []

    y_true_mat = np.asarray([true_oof_res[sk] for sk in active_skeys_ordered], dtype=np.float32)

    for vname, dec_obj, md_kind in variant_specs:
        raw_probs = []
        raw_lfc_preds = []
        pure_stage12_res = []
        mt_top20, rp_top20, tot_top20 = 0, 0, 0

        for sk in active_skeys_ordered:
            ct = cell_types[key_to_idx[sk]]
            ctrl_v = ct_to_ctrl[ct]
            if md_kind == "op3_oof":
                md_v = oof_mean_shift_by_key[sk]
            else:
                md_v = md_vecs[md_kind]
            base_v = np.maximum(0.0, ctrl_v + md_v)

            if vname == "baseline_parse_1uM":
                p_vec = base_npz["signed_prob_diff"][base_kmap[sk]].astype(np.float32)
                r_txts = base_rollouts[sk]
            else:
                p_vec = abl_prob_map[(vname, sk)]
                r_txts = abl_rollouts[(vname, sk)]

            raw_probs.append(p_vec)
            res_vecs = [dec_obj.reconstruct_residual_only(t, eval_genes, base_v) for t in r_txts]
            mean_res = np.mean(res_vecs, axis=0)
            pure_stage12_res.append(mean_res)
            raw_lfc_preds.append((base_v - ctrl_v) + mean_res - oof_mean_shift_by_key[sk])

            for t in r_txts:
                g20 = [tok[1:].upper() for tok in t.split() if tok.startswith("+") or tok.startswith("-")][:20]
                tot_top20 += len(g20)
                mt_top20 += sum(1 for g in g20 if is_mt(g))
                rp_top20 += sum(1 for g in g20 if is_rp(g))

        prob_mat = np.asarray(raw_probs, dtype=np.float32)
        sc = np.maximum(np.percentile(np.abs(prob_mat), 99, axis=1, keepdims=True), 1e-6)
        cp = np.arcsinh(prob_mat / sc)
        logit_prior = (cp - cp.mean(axis=1, keepdims=True)) / np.maximum(cp.std(axis=1, keepdims=True), 1e-6)

        lfc_pred_mat = np.asarray(raw_lfc_preds, dtype=np.float32)
        stage12_mat = np.asarray(pure_stage12_res, dtype=np.float32)

        # Center within each cell type across the active set to measure pure drug-specific signal
        centered_mat = stage12_mat.copy()
        for ct in ["Myeloid cells", "T cells CD4+"]:
            m_ct = [j for j, sk in enumerate(active_skeys_ordered) if cell_types[key_to_idx[sk]] == ct]
            centered_mat[m_ct] -= centered_mat[m_ct].mean(axis=0, keepdims=True)

        summary_rows.append({
            "prompt_variant": vname,
            "n_active_conditions": len(active_skeys_ordered),
            "logit_2step_pearson_all": round(float(per_row_pearson_delta(logit_prior, y_true_mat, 0).mean()), 4),
            "logit_2step_pearson_top50": round(float(per_row_pearson_delta(logit_prior, y_true_mat, 50).mean()), 4),
            "matched_decoder_uncentered_all": round(float(per_row_pearson_delta(lfc_pred_mat, y_true_mat, 0).mean()), 4),
            "matched_decoder_uncentered_top50": round(float(per_row_pearson_delta(lfc_pred_mat, y_true_mat, 50).mean()), 4),
            "stage12_residual_only_all": round(float(per_row_pearson_delta(stage12_mat, y_true_mat, 0).mean()), 4),
            "stage12_residual_only_top50": round(float(per_row_pearson_delta(stage12_mat, y_true_mat, 50).mean()), 4),
            "model_centered_drug_specific_all": round(float(per_row_pearson_delta(centered_mat, y_true_mat, 0).mean()), 4),
            "model_centered_drug_specific_top50": round(float(per_row_pearson_delta(centered_mat, y_true_mat, 50).mean()), 4),
            "pct_MT_in_top20_emitted": round(100.0 * mt_top20 / max(tot_top20, 1), 2),
            "pct_Ribosomal_in_top20_emitted": round(100.0 * rp_top20 / max(tot_top20, 1), 2),
        })

        for drug in ["Belinostat", "Vorinostat", "Dabrafenib", "Trametinib"]:
            sk = f"Myeloid cells__{drug}"
            if sk in active_skeys_ordered:
                r_txts = base_rollouts[sk] if vname == "baseline_parse_1uM" else abl_rollouts[(vname, sk)]
                belinostat_table.append({
                    "drug": drug,
                    "prompt_variant": vname,
                    "rollout1_top12_tokens": r_txts[0].split()[:12],
                })

    out = {
        "prompt_ablation_summary": summary_rows,
        "myeloid_case_studies_across_variants": belinostat_table,
    }
    out_path = res_dir / "summary_op3_prompt_ablations_bf16.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved prompt-ablation summary to {out_path}")


if __name__ == "__main__":
    main()
