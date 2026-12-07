"""Run local baselines (Tanimoto k-NN, Morgan Ridge, ChemCPA) and prepare/score Arc STATE
on BOTH GDPx2 (4 primary non-blood human tissues) and GDPx1 (A549 cancer positive control).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time
from typing import Dict, List

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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


def tanimoto_knn(tr_fps: np.ndarray, tr_y: np.ndarray, te_fps: np.ndarray, k_nn: int = 5, temp: float = 0.15) -> np.ndarray:
    inter = te_fps @ tr_fps.T
    a_sum = te_fps.sum(axis=1, keepdims=True)
    b_sum = tr_fps.sum(axis=1, keepdims=True).T
    sim = inter / np.maximum(a_sum + b_sum - inter, 1e-8)
    k_eff = min(k_nn, tr_fps.shape[0])
    out = np.zeros((te_fps.shape[0], tr_y.shape[1]), dtype=np.float32)
    for i in range(te_fps.shape[0]):
        idx = np.argsort(sim[i])[::-1][:k_eff]
        w = np.exp((sim[i, idx] - sim[i, idx].max()) / temp)
        w = w / np.maximum(w.sum(), 1e-8)
        out[i] = (w[:, None] * tr_y[idx]).sum(axis=0)
    return out


class ChemCPAModel(nn.Module):
    def __init__(self, n_genes: int, n_fp: int = 1024, latent_dim: int = 128):
        super().__init__()
        self.basal_enc = nn.Sequential(nn.Linear(n_genes, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, latent_dim))
        self.drug_enc = nn.Sequential(nn.Linear(n_fp, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.25), nn.Linear(256, latent_dim), nn.LayerNorm(latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, n_genes))

    def forward(self, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.basal_enc(b) + self.drug_enc(f))


def run_gdpx2_chemistry_and_chemcpa() -> Dict:
    print("\n=== 1. GDPx2 (4 PRIMARY NON-BLOOD TISSUES): 2D CHEMISTRY vs ChemCPA (5-FOLD CV) ===")
    bdir = Path("benchmarks/gdpx2_primary")
    npz = np.load(bdir / "gdpx2_lfc.npz", allow_pickle=True)
    meta = json.loads((bdir / "splits_and_ceiling.json").read_text())

    cts = [str(c) for c in npz["cell_types"]]
    s_cts = [str(c) for c in npz["sample_cell_types"]]
    s_drugs = [str(d) for d in npz["sample_compounds"]]
    lfc = npz["lfc_matrix"].astype(np.float32)
    ctrl_3k = npz["ctrl_expr"].astype(np.float32)
    ct_to_ctrl = {ct: ctrl_3k[i] for i, ct in enumerate(cts)}
    kmap = {f"{c}__{d}": i for i, (c, d) in enumerate(zip(s_cts, s_drugs))}

    uniq_drugs = meta["unique_compounds"]
    fps_arr = compute_morgan_fps([meta["compound_to_smiles"][d] for d in uniq_drugs])
    d2fp = {d: fps_arr[i] for i, d in enumerate(uniq_drugs)}

    summary_by_k = []
    k64_comp_scores = {"knn": {}, "ridge": {}, "chemcpa": {}}

    for k in [8, 16, 32, 64]:
        knn_r, ridge_r, cpa_r = [], [], []
        for fname, fspec in sorted(meta["cv_folds"].items()):
            fidx = int(fname.split("_")[-1])
            cal_pool = fspec["calibration_pool"]
            te_drugs = fspec["test_compounds"]
            k_eff = min(k, len(cal_pool))
            rng = np.random.default_rng(fidx + 100 * k)
            anc_drugs = [cal_pool[j] for j in np.sort(rng.choice(len(cal_pool), size=k_eff, replace=False))]

            # Joint multi-tissue ChemCPA training
            tr_b, tr_f, tr_y = [], [], []
            fold_means = {}
            for ct in cts:
                cal_y = np.stack([lfc[kmap[f"{ct}__{d}"]] for d in cal_pool], axis=0)
                fold_means[ct] = cal_y.mean(axis=0, keepdims=True)
                anc_y = np.stack([lfc[kmap[f"{ct}__{d}"]] for d in anc_drugs], axis=0)
                anc_res = anc_y - anc_y.mean(axis=0, keepdims=True)
                for ii, d in enumerate(anc_drugs):
                    tr_b.append(ct_to_ctrl[ct])
                    tr_f.append(d2fp[d])
                    tr_y.append(anc_res[ii])

            torch.manual_seed(42 + fidx + 100 * k)
            model = ChemCPAModel(lfc.shape[1])
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
            xb = torch.tensor(np.asarray(tr_b), dtype=torch.float32)
            xf = torch.tensor(np.asarray(tr_f), dtype=torch.float32)
            yt = torch.tensor(np.asarray(tr_y), dtype=torch.float32)
            model.train()
            for _ in range(160):
                opt.zero_grad()
                nn.functional.mse_loss(model(xb, xf), yt).backward()
                opt.step()
            model.eval()

            tr_fps = np.stack([d2fp[d] for d in anc_drugs], axis=0)
            te_fps = np.stack([d2fp[d] for d in te_drugs], axis=0)
            for ct in cts:
                anc_y = np.stack([lfc[kmap[f"{ct}__{d}"]] for d in anc_drugs], axis=0)
                anc_res = anc_y - anc_y.mean(axis=0, keepdims=True)
                te_y = np.stack([lfc[kmap[f"{ct}__{d}"]] for d in te_drugs], axis=0) - fold_means[ct]

                p_knn = tanimoto_knn(tr_fps, anc_res, te_fps, k_nn=5, temp=0.15)
                p_ridge = Ridge(alpha=50.0, fit_intercept=False).fit(tr_fps, anc_res).predict(te_fps)
                with torch.no_grad():
                    p_cpa = model(
                        torch.tensor(np.repeat(ct_to_ctrl[ct][None, :], len(te_drugs), axis=0), dtype=torch.float32),
                        torch.tensor(te_fps, dtype=torch.float32),
                    ).numpy()

                rk = rowwise_pearson_delta(p_knn, te_y, 50)
                rr = rowwise_pearson_delta(p_ridge, te_y, 50)
                rc = rowwise_pearson_delta(p_cpa, te_y, 50)
                knn_r.extend(rk.tolist())
                ridge_r.extend(rr.tolist())
                cpa_r.extend(rc.tolist())
                if k == 64:
                    for ii, d in enumerate(te_drugs):
                        k64_comp_scores["knn"].setdefault(d, []).append(float(rk[ii]))
                        k64_comp_scores["ridge"].setdefault(d, []).append(float(rr[ii]))
                        k64_comp_scores["chemcpa"].setdefault(d, []).append(float(rc[ii]))

        summary_by_k.append({
            "k_anchors": k,
            "tanimoto_knn_top50": round(float(np.mean(knn_r)), 4),
            "morgan_ridge_top50": round(float(np.mean(ridge_r)), 4),
            "chemcpa_top50": round(float(np.mean(cpa_r)), 4),
        })
        print(f"  k={k:2d}: Tanimoto k-NN={np.mean(knn_r):+.4f}, Morgan Ridge={np.mean(ridge_r):+.4f}, ChemCPA={np.mean(cpa_r):+.4f}")

    # Compound-level paired audit at k=64 across all 82 GDPx2 compounds
    drugs_sorted = sorted(k64_comp_scores["knn"].keys())
    a_knn = np.array([np.mean(k64_comp_scores["knn"][d]) for d in drugs_sorted])
    a_ridge = np.array([np.mean(k64_comp_scores["ridge"][d]) for d in drugs_sorted])
    a_cpa = np.array([np.mean(k64_comp_scores["chemcpa"][d]) for d in drugs_sorted])
    pa_knn_cpa = paired_compound_audit(a_knn, a_cpa)
    pa_ridge_cpa = paired_compound_audit(a_ridge, a_cpa)
    print(f"  Paired k=64 (n={len(drugs_sorted)}): k-NN vs ChemCPA diff={pa_knn_cpa['mean_diff']:+.4f} (p={pa_knn_cpa['paired_t_pvalue']:.3e}) | Ridge vs ChemCPA diff={pa_ridge_cpa['mean_diff']:+.4f} (p={pa_ridge_cpa['paired_t_pvalue']:.3e})")
    return {
        "by_k": summary_by_k,
        "paired_k64_knn_vs_chemcpa": pa_knn_cpa,
        "paired_k64_ridge_vs_chemcpa": pa_ridge_cpa,
    }


def run_state_on_ginkgo_dataset(name: str, data_dir: Path, dose_nM: float, is_gdpx1: bool) -> Dict:
    print(f"\n=== ARC STATE (SE-600M + ST-SE-Tahoe) ON {name} ===")
    cache_dir = Path("data/state_cache/ginkgo") / name.lower()
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Locate cached SE-600M & ST-SE-Tahoe checkpoints
    se_ckpt = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--SE-600M/**/se600m_epoch16.ckpt"), recursive=True)[0]
    se_cfg = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--SE-600M/**/config.yaml"), recursive=True)[0]
    st_dir = str(Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--ST-SE-Tahoe/**/var_dims.pkl"), recursive=True)[0]).parent)
    st_ckpt = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--ST-SE-Tahoe/**/final.ckpt"), recursive=True)[0]
    vd = pickle.load(open(Path(st_dir) / "var_dims.pkl", "rb"))

    # Map Tahoe drug names -> exact Tahoe pert keys at 0.5 uM (closest to 900/1000 nM) and 5.0 uM
    tahoe_map: Dict[str, List[str]] = {}
    for pk in vd["pert_names"]:
        if isinstance(pk, str) and pk.startswith("[("):
            m = re.search(r"\('([^']+)',\s*([0-9.]+),\s*'uM'\)", pk)
            if m:
                tahoe_map.setdefault(m.group(1).lower().strip(), []).append(pk)

    meta = pd.read_csv(data_dir / "metadata.csv", low_memory=False)
    id_col = "sample_id" if "sample_id" in meta.columns else "sequenced_id"
    meta["sid"] = meta[id_col].astype(str)

    # Select DMSO wells (up to 48 per cell line) + all overlapping Tahoe drug wells at dose_nM
    dmso_rows = meta[meta["sample_type"] == "Ginkgo Neg Control - DMSO"].groupby("cell_line", group_keys=False).head(48)
    trt_all = meta[(meta["sample_type"] != "Ginkgo Neg Control - DMSO") & (meta["compound_concentration"] == dose_nM)].copy()
    trt_all["drug_lc"] = trt_all["compound"].astype(str).str.lower().str.strip()
    trt_ov = trt_all[trt_all["drug_lc"].isin(tahoe_map)].copy()
    ov_drugs = sorted(trt_ov["compound"].unique().tolist())
    print(f"  {name}: {len(ov_drugs)} overlapping Tahoe drugs, {len(dmso_rows)} DMSO wells, {len(trt_ov)} treated wells")

    keep_df = pd.concat([dmso_rows, trt_ov], ignore_index=True)
    gene_col = "gene_name" if is_gdpx1 else "gene"
    cols = keep_df["sid"].tolist() + [gene_col]
    tbl = pq.read_table(data_dir / "gene_counts.parquet", columns=cols)
    df_c = tbl.to_pandas()
    if not is_gdpx1:
        df_c = df_c.set_index("gene")
    df_c.index = df_c.index.astype(str)
    df_c = df_c[~df_c.index.duplicated(keep="first")]

    # Build AnnData for SE-600M embedding
    X_raw = df_c[keep_df["sid"].tolist()].to_numpy(dtype=np.float32).T
    ad_in = ad.AnnData(X=X_raw)
    ad_in.var_names = df_c.index.astype(str)
    ad_in.obs["cell_type"] = keep_df["cell_line"].astype(str).to_numpy()
    ad_in.obs["compound"] = keep_df["compound"].astype(str).to_numpy()
    ad_in.obs["is_dmso"] = (keep_df["sample_type"] == "Ginkgo Neg Control - DMSO").to_numpy()
    ad_in.obs["sample"] = "smp_1495"

    in_h5 = cache_dir / "real_in.h5ad"
    se_h5 = cache_dir / "real_se.h5ad"
    ad_in.write_h5ad(in_h5)

    state_bin = str(Path(sys.executable).parent / "state")
    if not se_h5.exists():
        subprocess.run(
            [state_bin, "emb", "transform", "--model-folder", str(Path(se_ckpt).parent), "--checkpoint", se_ckpt, "--config", se_cfg, "--input", str(in_h5), "--output", str(se_h5)],
            check=True,
        )

    ad_se = ad.read_h5ad(se_h5)
    X_se = np.asarray(ad_se.obsm["X_state"], dtype=np.float32)

    # Build inference AnnData: replicate DMSO SE-600M embeddings for each Tahoe drug-dose + DMSO_TF control
    dmso_mask = ad_se.obs["is_dmso"].to_numpy()
    ad_dmso = ad_se[dmso_mask].copy()
    matched_pks = []
    for d in ov_drugs:
        for pk in tahoe_map[d.lower().strip()]:
            matched_pks.append((d, pk))

    ctrl_pk = "[('DMSO_TF', 0.0, 'uM')]"
    infer_parts = []
    # Keep 8 DMSO templates per cell line for fast, low-variance inference
    dmso_sub_idx = ad_dmso.obs.groupby("cell_type", observed=True).head(8).index
    ad_tpl = ad_dmso[dmso_sub_idx].copy()
    for _, pk in [("DMSO", ctrl_pk)] + matched_pks:
        part = ad_tpl.copy()
        part.obs["drugname_drugconc"] = pk
        part.obs["sample"] = "smp_1495"
        infer_parts.append(part)
    ad_infer_in = ad.concat(infer_parts, ignore_index=True)
    inf_in_h5 = cache_dir / "state_infer_in.h5ad"
    inf_out_h5 = cache_dir / "state_infer_out.h5ad"
    ad_infer_in.write_h5ad(inf_in_h5)

    if not inf_out_h5.exists():
        subprocess.run(
            [
                state_bin, "tx", "infer",
                "--model-dir", st_dir,
                "--checkpoint", st_ckpt,
                "--adata", str(inf_in_h5),
                "--pert-col", "drugname_drugconc",
                "--celltype-col", "cell_type",
                "--batch-col", "sample",
                "--control-pert", ctrl_pk,
                "--embed-key", "X_state",
                "--output", str(inf_out_h5),
            ],
            check=True,
        )

    sim = ad.read_h5ad(inf_out_h5)
    X_sim = np.asarray(sim.obsm["X_state"], dtype=np.float32)
    cts = sorted(ad_se.obs["cell_type"].astype(str).unique().tolist())

    # Score in native X_state (2,058-dim): replicate noise ceiling + ST-SE-Tahoe zero-shot by dose!
    ceil_by_ct = {}
    dose_scores = []
    var_decomp = []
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
            arr = np.stack(rep_list, axis=1)  # (4, N, 2058)
            c = estimate_donor_noise_ceiling(arr, top_de_k=50)
            ceil_by_ct[ct] = {"n_drugs": int(arr.shape[1]), "x_state_lodo_all": c.r_lodo_all, "x_state_lodo_top50": c.r_lodo_top50}

        # ST-SE-Tahoe predicted deltas per dose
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
                dose_scores.append({
                    "cell_type": ct,
                    "dose_uM": target_dose,
                    "n_drugs": len(preds),
                    "uncentered_all": round(float(rowwise_pearson_delta(P, T_res, 0).mean()), 4),
                    "centered_all": round(float(rowwise_pearson_delta(P_c, T_res, 0).mean()), 4),
                    "centered_top50": round(float(rowwise_pearson_delta(P_c, T_res, 50).mean()), 4),
                })
                if target_dose == 0.5:
                    vd_r = decompose_prediction_variance(P, T, top_de_k=50)
                    vd_r["cell_type"] = ct
                    var_decomp.append(vd_r)

    print("  Native X_state Replicate Noise Ceiling:", json.dumps(ceil_by_ct, indent=2))
    print("  ST-SE-Tahoe Zero-Shot Scores:\n", pd.DataFrame(dose_scores).to_string(index=False))
    return {
        "n_overlap_drugs": len(ov_drugs),
        "overlap_drugs": ov_drugs,
        "x_state_replicate_ceiling": ceil_by_ct,
        "st_se_tahoe_by_dose": dose_scores,
        "variance_decomposition_05uM": var_decomp,
    }


def main() -> None:
    t0 = time.time()
    out = {
        "gdpx2_chemistry_vs_chemcpa": run_gdpx2_chemistry_and_chemcpa(),
        "gdpx2_arc_state": run_state_on_ginkgo_dataset("GDPx2_Primary", Path("data/ginkgo/gdpx2"), dose_nM=900.0, is_gdpx1=False),
        "gdpx1_a549_arc_state": run_state_on_ginkgo_dataset("GDPx1_A549", Path("data/ginkgo/gdpx1"), dose_nM=1000.0, is_gdpx1=True),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = Path("results/summary_ginkgo_local_models.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete local Ginkgo audit to {out_p} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
