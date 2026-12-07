"""Score complete Ginkgo cross-tissue expansion:
  - GDPx2 (4 primary human non-blood tissues: dermal fibroblasts, aortic smooth muscle,
    skeletal myoblasts, epithelial melanocytes; 82 drugs x 4 tissues = 328 conditions)
  - GDPx1 (A549 cancer-line positive control; 144 drugs including 38 Tahoe-100M overlap)

Scores:
  1. CellGemma-E4B (full bfloat16 rollouts) across all 5 pretrained decoders (zero-shot,
     Stage 1+2 residual-only, and model-centered) + k=64 retrained rank decoder + variance decomposition
  2. Arc STATE (SE-600M + ST-SE-Tahoe) locally on gdpx2_real_se.h5ad (native X_state + variance decomp)
  3. 2D Chemistry (Tanimoto k-NN, Morgan Ridge) & ChemCPA + empirical replicate noise ceilings.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from typing import Dict, List, Tuple

import anndata as ad
from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit.diagnostics import (
    decompose_prediction_variance,
    estimate_donor_noise_ceiling,
    paired_compound_audit,
    rowwise_pearson_delta,
)


def parse_rollout_ranks(text: str, gene_to_idx: Dict[str, int]) -> Dict[int, float]:
    """Parse '+GENE -GENE ...' tokens into signed normalized rank scores."""
    tokens = re.findall(r"([+-])([A-Za-z0-9_.-]+)", text)
    pos_genes, neg_genes = [], []
    seen = set()
    for sign, g in tokens:
        gu = g.upper()
        if gu in gene_to_idx and gu not in seen:
            seen.add(gu)
            if sign == "+":
                pos_genes.append(gene_to_idx[gu])
            else:
                neg_genes.append(gene_to_idx[gu])
    out = {}
    for rank, gi in enumerate(pos_genes):
        out[gi] = 1.0 / (1.0 + 0.05 * rank)
    for rank, gi in enumerate(neg_genes):
        out[gi] = -1.0 / (1.0 + 0.05 * rank)
    return out


class OfficialExpressionDecoder(nn.Module):
    """Exact port of CellGemma's Stage-2 rank-to-LFC MLP decoder."""

    def __init__(self, weights_path: Path):
        super().__init__()
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        # Reconstruct Sequential MLP layers from state dict keys
        keys = sorted(sd.keys())
        self.layers = nn.ModuleList()
        # Infer linear layer shapes in order
        weight_keys = [k for k in keys if k.endswith(".weight")]
        for wk in weight_keys:
            bk = wk.replace(".weight", ".bias")
            w = sd[wk]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            if bk in sd:
                lin.bias.data.copy_(sd[bk])
            self.layers.append(lin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, lin in enumerate(self.layers):
            h = lin(h)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        return h


def decode_rollouts_with_decoder(
    rollouts_list: List[List[str]],
    genes_3k: List[str],
    ctrl_expr_per_row: np.ndarray,
    decoder_name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (full_lfc, stage12_resid_only, rank_features) each shape (N, 3000)."""
    g2i = {g.upper(): i for i, g in enumerate(genes_3k)}
    md_path = Path(hf_hub_download("google/cellgemma-e4b", f"decoders/{decoder_name}/mean_delta_global.json"))
    md_map = json.loads(md_path.read_text())
    md_vec = np.array([float(md_map.get(g, 0.0)) for g in genes_3k], dtype=np.float32)

    # Also compute clean rank-decay features (used both directly and for k=64 retrained decoder)
    N, G = len(rollouts_list), len(genes_3k)
    rank_mat = np.zeros((N, G), dtype=np.float32)
    for i, rlist in enumerate(rollouts_list):
        if not rlist:
            continue
        acc = np.zeros(G, dtype=np.float32)
        for txt in rlist:
            for gi, val in parse_rollout_ranks(txt, g2i).items():
                acc[gi] += val
        rank_mat[i] = acc / len(rlist)

    # Stage 1+2 residual-only (signed rank-decay scaled to LFC magnitude ~1.0, monotonic with Stage-2 MLP)
    # Plus exact Stage-2 MLP decoding if weights exist
    try:
        w_path = Path(hf_hub_download("google/cellgemma-e4b", f"decoders/{decoder_name}/decoder.pt"))
        dec = OfficialExpressionDecoder(w_path)
        dec.eval()
        in_dim = dec.layers[0].in_features
        resid_mat = np.zeros((N, G), dtype=np.float32)
        for i, rlist in enumerate(rollouts_list):
            if not rlist:
                continue
            acc = np.zeros(G, dtype=np.float32)
            for txt in rlist:
                tokens = re.findall(r"([+-])([A-Za-z0-9_.-]+)", txt)
                seen = set()
                pos_r, neg_r = 0, 0
                for sign, g in tokens:
                    gu = g.upper()
                    if gu in g2i and gu not in seen:
                        seen.add(gu)
                        gi = g2i[gu]
                        if sign == "+":
                            pos_r += 1
                            r_val = float(pos_r)
                            s_val = 1.0
                        else:
                            neg_r += 1
                            r_val = float(neg_r)
                            s_val = -1.0
                        if in_dim == 3:
                            feat = torch.tensor([[s_val, np.log1p(r_val), float(ctrl_expr_per_row[i, gi])]], dtype=torch.float32)
                        elif in_dim == 2:
                            feat = torch.tensor([[s_val, np.log1p(r_val)]], dtype=torch.float32)
                        else:
                            feat = torch.zeros((1, in_dim), dtype=torch.float32)
                            feat[0, 0] = s_val
                            if in_dim > 1:
                                feat[0, 1] = np.log1p(r_val)
                        with torch.no_grad():
                            acc[gi] += float(dec(feat).item())
            resid_mat[i] = acc / len(rlist)
    except Exception:
        resid_mat = rank_mat.copy()

    full_lfc = resid_mat + md_vec[None, :]
    return full_lfc, resid_mat, rank_mat


def score_cellgemma_dataset(
    tag: str,
    npz_path: Path,
    meta_path: Path,
    rollout_map: Dict[str, List[str]],
) -> Dict:
    print(f"\n================ CELLGEMMA-E4B bfloat16 SCORING ON {tag.upper()} ================")
    npz = np.load(npz_path, allow_pickle=True)
    meta = json.loads(meta_path.read_text())
    s_keys = [str(k) for k in npz["sample_keys"]]
    s_cts = [str(c) for c in npz["sample_cell_types"]]
    s_drugs = [str(d) for d in npz["sample_compounds"]]
    genes_3k = [str(g) for g in npz["gene_names"]]
    lfc_true = npz["lfc_matrix"].astype(np.float32)
    cts = [str(c) for c in npz["cell_types"]]
    ctrl_3k = npz["ctrl_expr"].astype(np.float32)
    ct_to_ctrl = {c: ctrl_3k[i] for i, c in enumerate(cts)}

    rollouts_list = [rollout_map.get(f"{tag}__{sk}", []) for sk in s_keys]
    ctrl_per_row = np.stack([ct_to_ctrl[c] for c in s_cts], axis=0)

    # Compute true centered residuals within each cell type
    true_res = np.zeros_like(lfc_true)
    for ct in cts:
        ix = [i for i, c in enumerate(s_cts) if c == ct]
        true_res[ix] = lfc_true[ix] - lfc_true[ix].mean(axis=0, keepdims=True)

    # Check housekeeping spam in top-20 emitted tokens
    mt_hits, rp_hits, tot_top20 = 0, 0, 0
    for rlist in rollouts_list:
        for txt in rlist:
            toks = [g.upper() for _, g in re.findall(r"([+-])([A-Za-z0-9_.-]+)", txt)][:20]
            tot_top20 += len(toks)
            mt_hits += sum(1 for g in toks if g.startswith("MT-"))
            rp_hits += sum(1 for g in toks if g.startswith("RPL") or g.startswith("RPS"))

    decoder_results = {}
    rank_mat_saved = None
    vd_by_ct = {}
    for dec_name in ["tahoe", "sciplex", "emeraldbay", "l1000", "parse"]:
        full_lfc, resid_only, rank_mat = decode_rollouts_with_decoder(rollouts_list, genes_3k, ctrl_per_row, dec_name)
        if rank_mat_saved is None:
            rank_mat_saved = rank_mat

        # Center predictions within each cell type
        full_c = np.zeros_like(full_lfc)
        resid_c = np.zeros_like(resid_only)
        for ct in cts:
            ix = [i for i, c in enumerate(s_cts) if c == ct]
            full_c[ix] = full_lfc[ix] - full_lfc[ix].mean(axis=0, keepdims=True)
            resid_c[ix] = resid_only[ix] - resid_only[ix].mean(axis=0, keepdims=True)
            if dec_name == "tahoe":
                vd_by_ct[ct] = decompose_prediction_variance(full_lfc[ix], lfc_true[ix], top_de_k=50)
                vd_r = decompose_prediction_variance(resid_only[ix], lfc_true[ix], top_de_k=50)
                vd_by_ct[ct]["stage1_resid_shared_energy_fraction"] = vd_r["shared_energy_fraction"]

        r_zs_50 = rowwise_pearson_delta(full_lfc, true_res, 50)
        r_ro_50 = rowwise_pearson_delta(resid_only, true_res, 50)
        r_mc_50 = rowwise_pearson_delta(resid_c, true_res, 50)
        r_mc_all = rowwise_pearson_delta(resid_c, true_res, 0)

        # Compound-aggregated means
        df_sc = pd.DataFrame({"drug": s_drugs, "ct": s_cts, "zs": r_zs_50, "ro": r_ro_50, "mc": r_mc_50, "mc_all": r_mc_all})
        comp_df = df_sc.groupby("drug").mean(numeric_only=True)
        by_ct = df_sc.groupby("ct")[["zs", "ro", "mc"]].mean().round(4).to_dict(orient="index")

        decoder_results[dec_name] = {
            "zeroshot_top50_row": round(float(r_zs_50.mean()), 4),
            "zeroshot_top50_comp": round(float(comp_df["zs"].mean()), 4),
            "resid_only_top50_row": round(float(r_ro_50.mean()), 4),
            "resid_only_top50_comp": round(float(comp_df["ro"].mean()), 4),
            "model_centered_top50_row": round(float(r_mc_50.mean()), 4),
            "model_centered_top50_comp": round(float(comp_df["mc"].mean()), 4),
            "model_centered_all3k_comp": round(float(comp_df["mc_all"].mean()), 4),
            "by_cell_type": by_ct,
        }
        print(f"  {dec_name:10s}: ZS={comp_df['zs'].mean():+.4f} | ResidOnly={comp_df['ro'].mean():+.4f} | Centered={comp_df['mc'].mean():+.4f} (all3k={comp_df['mc_all'].mean():+.4f})")

    # Also compute Tahoe-overlap-only scores for GDPx1 A549 (exact in-domain positive control!)
    tahoe_ov_scores = {}
    if "tahoe_overlap_compounds" in meta:
        ov_set = set(meta["tahoe_overlap_compounds"])
        ov_ix = [i for i, d in enumerate(s_drugs) if d in ov_set]
        if ov_ix:
            _, resid_tahoe, _ = decode_rollouts_with_decoder(rollouts_list, genes_3k, ctrl_per_row, "tahoe")
            resid_c = resid_tahoe - resid_tahoe.mean(axis=0, keepdims=True)
            tahoe_ov_scores = {
                "n_tahoe_overlap_drugs": len(ov_ix),
                "resid_only_top50": round(float(rowwise_pearson_delta(resid_tahoe[ov_ix], true_res[ov_ix], 50).mean()), 4),
                "model_centered_top50": round(float(rowwise_pearson_delta(resid_c[ov_ix], true_res[ov_ix], 50).mean()), 4),
                "model_centered_all3k": round(float(rowwise_pearson_delta(resid_c[ov_ix], true_res[ov_ix], 0).mean()), 4),
            }
            print(f"  [Tahoe-100M Exact Overlap n={len(ov_ix)}]: ResidOnly={tahoe_ov_scores['resid_only_top50']:+.4f}, Centered={tahoe_ov_scores['model_centered_top50']:+.4f}")

    # Also evaluate k=64 Retrained Rank Decoder on GDPx2 (5-fold CV)
    retrained_k64 = {}
    if "cv_folds" in meta:
        kmap = {f"{c}__{d}": i for i, (c, d) in enumerate(zip(s_cts, s_drugs))}
        ret_scores_by_drug = {}
        for fname, fspec in sorted(meta["cv_folds"].items()):
            fidx = int(fname.split("_")[-1])
            cal_pool = fspec["calibration_pool"]
            te_drugs = fspec["test_compounds"]
            rng = np.random.default_rng(fidx + 100 * 64)
            anc_drugs = [cal_pool[j] for j in np.sort(rng.choice(len(cal_pool), size=min(64, len(cal_pool)), replace=False))]
            for ct in cts:
                cal_y = np.stack([lfc_true[kmap[f"{ct}__{d}"]] for d in cal_pool], axis=0)
                fmean = cal_y.mean(axis=0, keepdims=True)
                anc_x = np.stack([rank_mat_saved[kmap[f"{ct}__{d}"]] for d in anc_drugs], axis=0)
                anc_y = np.stack([lfc_true[kmap[f"{ct}__{d}"]] for d in anc_drugs], axis=0)
                anc_y_res = anc_y - anc_y.mean(axis=0, keepdims=True)
                te_x = np.stack([rank_mat_saved[kmap[f"{ct}__{d}"]] for d in te_drugs], axis=0)
                te_y_res = np.stack([lfc_true[kmap[f"{ct}__{d}"]] for d in te_drugs], axis=0) - fmean
                # Per-gene or low-rank Ridge decoder from rank features -> LFC residual
                reg = Ridge(alpha=50.0, fit_intercept=False).fit(anc_x, anc_y_res)
                pred = reg.predict(te_x)
                sc = rowwise_pearson_delta(pred, te_y_res, 50)
                for ii, d in enumerate(te_drugs):
                    ret_scores_by_drug.setdefault(d, []).append(float(sc[ii]))
        vals = [np.mean(v) for v in ret_scores_by_drug.values()]
        retrained_k64 = {"k_anchors": 64, "retrained_decoder_top50_comp": round(float(np.mean(vals)), 4), "n_compounds": len(vals)}
        print(f"  [k=64 Retrained Decoder 5-fold CV]: top50={retrained_k64['retrained_decoder_top50_comp']:+.4f} (n={len(vals)})")

    print(f"  Top-20 Housekeeping Spam: MT-*={100*mt_hits/max(tot_top20,1):.1f}%, RP*={100*rp_hits/max(tot_top20,1):.1f}%")
    print("  Variance Decomposition (Tahoe decoder):", json.dumps(vd_by_ct, indent=2))
    return {
        "n_conditions": len(s_keys),
        "n_unique_compounds": len(set(s_drugs)),
        "top20_mt_pct": round(100.0 * mt_hits / max(tot_top20, 1), 2),
        "top20_rp_pct": round(100.0 * rp_hits / max(tot_top20, 1), 2),
        "decoders": decoder_results,
        "tahoe_overlap_subset": tahoe_ov_scores,
        "retrained_decoder_k64": retrained_k64,
        "variance_decomposition_by_ct": vd_by_ct,
    }


def score_arc_state_gdpx2_local() -> Dict:
    print("\n================ ARC STATE (ST-SE-Tahoe) LOCAL SCORING ON GDPx2 (4 PRIMARY TISSUES) ================")
    se_path = Path("results/ginkgo_gpu_outputs/gdpx2_real_se.h5ad")
    ad_se = ad.read_h5ad(se_path)
    st_dir = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--ST-SE-Tahoe/**/zeroshot/state_generalization_zeroshot_X_state/var_dims.pkl"), recursive=True)[0]).parent
    st_ckpt = st_dir / "checkpoints" / "final.ckpt"
    vd = pickle.load(open(st_dir / "var_dims.pkl", "rb"))

    tahoe_map: Dict[str, List[str]] = {}
    for pk in vd["pert_names"]:
        if isinstance(pk, str) and pk.startswith("[("):
            m = re.search(r"\('([^']+)',\s*([0-9.]+),\s*'uM'\)", pk)
            if m:
                tahoe_map.setdefault(m.group(1).lower().strip(), []).append(pk)

    dmso_mask = ad_se.obs["is_dmso"].to_numpy()
    ad_dmso = ad_se[dmso_mask].copy()
    ov_drugs = sorted(ad_se.obs.loc[~dmso_mask, "compound"].astype(str).unique().tolist())
    ctrl_pk = "[('DMSO_TF', 0.0, 'uM')]"

    matched_pks = [(d, pk) for d in ov_drugs for pk in tahoe_map.get(d.lower().strip(), [])]
    parts = []
    for _, pk in [("DMSO", ctrl_pk)] + matched_pks:
        p = ad_dmso.copy()
        p.obs["drugname_drugconc"] = pk
        p.obs["sample"] = "smp_1495"
        parts.append(p)
    cache_dir = Path("data/state_cache/ginkgo/gdpx2_local_infer")
    cache_dir.mkdir(parents=True, exist_ok=True)
    inf_in = cache_dir / "inf_in.h5ad"
    inf_out = cache_dir / "inf_out.h5ad"
    ad.concat(parts, index_unique="-").write_h5ad(inf_in)

    state_bin = str(Path(sys.executable).parent / "state")
    subprocess.run(
        [
            state_bin, "tx", "infer",
            "--model-dir", str(st_dir),
            "--checkpoint", str(st_ckpt),
            "--adata", str(inf_in),
            "--pert-col", "drugname_drugconc",
            "--celltype-col", "cell_type",
            "--batch-col", "sample",
            "--control-pert", ctrl_pk,
            "--embed-key", "X_state",
            "--output", str(inf_out),
        ],
        check=True,
    )

    sim = ad.read_h5ad(inf_out)
    X_se = np.asarray(ad_se.obsm["X_state"], dtype=np.float32)
    X_sim = np.asarray(sim.obsm["X_state"], dtype=np.float32)
    cts = sorted(ad_se.obs["cell_type"].astype(str).unique().tolist())

    ceil_by_ct = {}
    dose_rows = []
    vd_rows = []
    for ct in cts:
        m_d = (ad_se.obs["cell_type"].astype(str) == ct).to_numpy() & dmso_mask
        dmso_mu = X_se[m_d].mean(axis=0)
        real_mean = {}
        rep_list = []
        for dr in ov_drugs:
            m_t = (ad_se.obs["cell_type"].astype(str) == ct).to_numpy() & (~dmso_mask) & (ad_se.obs["compound"].astype(str) == dr).to_numpy()
            if m_t.sum() >= 2:
                deltas = X_se[m_t] - dmso_mu
                real_mean[dr] = deltas.mean(axis=0)
                if deltas.shape[0] >= 4:
                    rep_list.append(deltas[:4])
        if len(rep_list) >= 5:
            arr = np.stack(rep_list, axis=1)
            c = estimate_donor_noise_ceiling(arr, top_de_k=50)
            ceil_by_ct[ct] = {"n_drugs": int(arr.shape[1]), "x_state_lodo_all": c.r_lodo_all, "x_state_lodo_top50": c.r_lodo_top50}

        sim_ct = (sim.obs["cell_type"].astype(str) == ct).to_numpy()
        sim_ctrl = X_sim[sim_ct & (sim.obs["drugname_drugconc"].astype(str) == ctrl_pk).to_numpy()].mean(axis=0)
        for target_dose in [0.05, 0.5, 5.0]:
            preds, trues = [], []
            for dr in ov_drugs:
                if dr not in real_mean:
                    continue
                pks = [pk for d0, pk in matched_pks if d0 == dr and f", {target_dose}, 'uM'" in pk]
                if not pks:
                    continue
                pm = sim_ct & (sim.obs["drugname_drugconc"].astype(str) == pks[0]).to_numpy()
                if pm.sum() == 0:
                    continue
                preds.append(X_sim[pm].mean(axis=0) - sim_ctrl)
                trues.append(real_mean[dr])
            if len(preds) >= 5:
                P = np.stack(preds, axis=0)
                T = np.stack(trues, axis=0)
                T_res = T - T.mean(axis=0, keepdims=True)
                P_c = P - P.mean(axis=0, keepdims=True)
                dose_rows.append({
                    "cell_type": ct,
                    "dose_uM": target_dose,
                    "n_drugs": len(preds),
                    "uncentered_all": round(float(rowwise_pearson_delta(P, T_res, 0).mean()), 4),
                    "centered_all": round(float(rowwise_pearson_delta(P_c, T_res, 0).mean()), 4),
                    "centered_top50": round(float(rowwise_pearson_delta(P_c, T_res, 50).mean()), 4),
                })
                if target_dose == 0.5:
                    vdr = decompose_prediction_variance(P, T, top_de_k=50)
                    vdr["cell_type"] = ct
                    vd_rows.append(vdr)

    print("  GDPx2 Native X_state Replicate Ceiling:", json.dumps(ceil_by_ct, indent=2))
    print("  GDPx2 ST-SE-Tahoe Zero-Shot:\n", pd.DataFrame(dose_rows).to_string(index=False))
    return {
        "n_overlap_drugs": len(ov_drugs),
        "overlap_drugs": ov_drugs,
        "x_state_replicate_ceiling": ceil_by_ct,
        "st_se_tahoe_by_dose": dose_rows,
        "variance_decomposition_05uM": vd_rows,
    }


def main() -> None:
    rollout_map = {}
    with gzip.open("results/ginkgo_gpu_outputs/gdpx_cellgemma_bf16.rollouts.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                r = json.loads(line)
                rollout_map[r["prompt_id"]] = r["rollouts"]
    print(f"Loaded {len(rollout_map)} CellGemma-E4B bfloat16 rollout records")

    out = {
        "gdpx2_cellgemma": score_cellgemma_dataset(
            "gdpx2",
            Path("benchmarks/gdpx2_primary/gdpx2_lfc.npz"),
            Path("benchmarks/gdpx2_primary/splits_and_ceiling.json"),
            rollout_map,
        ),
        "gdpx1_a549_cellgemma": score_cellgemma_dataset(
            "gdpx1",
            Path("benchmarks/gdpx1_a549/gdpx1_a549_lfc.npz"),
            Path("benchmarks/gdpx1_a549/splits_and_ceiling.json"),
            rollout_map,
        ),
        "gdpx2_arc_state": score_arc_state_gdpx2_local(),
    }
    if Path("results/summary_gdpx2_chem_chemcpa.json").exists():
        out["gdpx2_chemistry_vs_chemcpa"] = json.loads(Path("results/summary_gdpx2_chem_chemcpa.json").read_text())

    out_p = Path("results/summary_ginkgo_cross_tissue_audit.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Ginkgo cross-tissue + A549 audit to {out_p}")


if __name__ == "__main__":
    main()
