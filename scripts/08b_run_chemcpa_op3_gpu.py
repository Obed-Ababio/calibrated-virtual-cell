"""Model #3: SMILES-Conditioned Compositional Perturbation Autoencoder (ChemCPA-style) on OP3.

Implements a faithful PyTorch compositional perturbation encoder-decoder (Lotfollahi et al., 2023):
  - Basal cell-state encoder E_basal(ctrl_expr) -> z_basal
  - Chemical SMILES encoder E_drug(Morgan_1024(smiles)) -> z_drug
  - Compositional latent addition z_pert = z_basal + z_drug
  - Residual decoder D(z_pert) -> predicted LFC across all 3,000 OP3 genes

Evaluated across the exact same 5-fold compound cross-validation and k in {8, 16, 32, 64}
calibration budgets as CellGemma-E4B, Tanimoto k-NN, and Morgan Ridge.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch
from torch import nn


def row_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float((ac @ bc) / den) if den > 1e-8 else 0.0


def per_row_pearson(pred: np.ndarray, true: np.ndarray, top_k: int = 0) -> np.ndarray:
    out = np.zeros(len(true), dtype=np.float32)
    for i in range(len(true)):
        if top_k > 0:
            idx = np.argsort(np.abs(true[i]))[::-1][:top_k]
            out[i] = row_corr_1d(pred[i, idx], true[i, idx])
        else:
            out[i] = row_corr_1d(pred[i], true[i])
    return out


class ChemCPAModel(nn.Module):
    def __init__(self, n_genes: int, n_fp: int = 1024, latent_dim: int = 128):
        super().__init__()
        self.basal_enc = nn.Sequential(
            nn.Linear(n_genes, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, latent_dim),
        )
        self.drug_enc = nn.Sequential(
            nn.Linear(n_fp, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, n_genes),
        )

    def forward(self, basal_x: torch.Tensor, drug_fp: torch.Tensor) -> torch.Tensor:
        z = self.basal_enc(basal_x) + self.drug_enc(drug_fp)
        return self.decoder(z)


def compute_morgan_fps(smiles_list: List[str], n_bits: int = 1024) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
            fps[i] = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
    return fps


def select_anchors_random(n_pool: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_pool, size=k, replace=False))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ChemCPA 5-fold CV on device={device}")
    t0 = time.time()

    bench_dir = Path("benchmarks/op3_pbmc")
    data = np.load(bench_dir / "op3_pseudobulk_lfc.npz", allow_pickle=True)
    splits = json.loads((bench_dir / "splits_and_ceiling.json").read_text())

    sample_cts = [str(s) for s in data["sample_cell_types"]]
    sample_drugs = [str(s) for s in data["sample_compounds"]]
    lfc_all = data["lfc_matrix"].astype(np.float32)
    d12_norm = data["sample_d12_activity_norm"].astype(np.float32)
    ct_to_ctrl = {str(ct): data["ctrl_expr"][i].astype(np.float32) for i, ct in enumerate(data["cell_types"])}

    uniq_drugs = splits["unique_compounds"]
    drug_to_idx = {d: i for i, d in enumerate(uniq_drugs)}
    drug_fps = compute_morgan_fps([splits["compound_to_smiles"][d] for d in uniq_drugs], n_bits=1024)

    cv_folds = splits["cv_folds"]
    unique_cts = sorted(set(sample_cts))
    n_genes = lfc_all.shape[1]

    # Precompute active Q4 cutoffs per cell type
    ct_q75 = {}
    ct_drug_map = {}
    for ct in unique_cts:
        idxs = np.array([i for i, c in enumerate(sample_cts) if c == ct])
        ct_drug_map[ct] = {sample_drugs[i]: i for i in idxs}
        v = d12_norm[idxs][~np.isnan(d12_norm[idxs])]
        ct_q75[ct] = float(np.quantile(v, 0.75))

    rows = []
    for k in [8, 16, 32, 64]:
        for fold_name, fspec in cv_folds.items():
            fold_idx = int(fold_name.split("_")[-1])
            # Train ONE multi-cell-type ChemCPA per (k, fold) across all 6 lineages jointly!
            tr_basal, tr_fp, tr_y = [], [], []
            anc_means_by_ct: Dict[str, np.ndarray] = {}
            fold_means_by_ct: Dict[str, np.ndarray] = {}

            for ct in unique_cts:
                cal_pool = [d for d in fspec["calibration_pool"] if d in ct_drug_map[ct]]
                cal_s = np.array([ct_drug_map[ct][d] for d in cal_pool])
                fold_means_by_ct[ct] = lfc_all[cal_s].mean(axis=0, keepdims=True)
                loc = select_anchors_random(len(cal_pool), k=k, seed=fold_idx + 100 * k)
                anc_drugs = [cal_pool[j] for j in loc]
                anc_s = np.array([ct_drug_map[ct][d] for d in anc_drugs])
                anc_means_by_ct[ct] = lfc_all[anc_s].mean(axis=0, keepdims=True)
                y_anc_res = lfc_all[anc_s] - anc_means_by_ct[ct]
                for ii, dr in enumerate(anc_drugs):
                    tr_basal.append(ct_to_ctrl[ct])
                    tr_fp.append(drug_fps[drug_to_idx[dr]])
                    tr_y.append(y_anc_res[ii])

            xb = torch.tensor(np.asarray(tr_basal), dtype=torch.float32, device=device)
            xf = torch.tensor(np.asarray(tr_fp), dtype=torch.float32, device=device)
            yt = torch.tensor(np.asarray(tr_y), dtype=torch.float32, device=device)

            torch.manual_seed(42 + fold_idx + 100 * k)
            model = ChemCPAModel(n_genes=n_genes, n_fp=1024, latent_dim=128).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
            model.train()
            for _ in range(180):
                opt.zero_grad()
                pred = model(xb, xf)
                loss = nn.functional.mse_loss(pred, yt)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                for ct in unique_cts:
                    test_drugs = [d for d in fspec["test_compounds"] if d in ct_drug_map[ct]]
                    te_s = np.array([ct_drug_map[ct][d] for d in test_drugs])
                    te_b = torch.tensor(np.repeat(ct_to_ctrl[ct][None, :], len(test_drugs), axis=0), dtype=torch.float32, device=device)
                    te_f = torch.tensor(drug_fps[[drug_to_idx[d] for d in test_drugs]], dtype=torch.float32, device=device)
                    pred_res = model(te_b, te_f).cpu().numpy()
                    true_res = lfc_all[te_s] - fold_means_by_ct[ct]
                    ra = per_row_pearson(pred_res, true_res, top_k=0)
                    rt = per_row_pearson(pred_res, true_res, top_k=50)
                    for qi, dr in enumerate(test_drugs):
                        rows.append({
                            "cell_type": ct,
                            "fold": fold_name,
                            "k_anchors": k,
                            "compound": dr,
                            "is_active_q4": bool(d12_norm[te_s[qi]] >= ct_q75[ct]),
                            "pearson_all": float(ra[qi]),
                            "pearson_top50": float(rt[qi]),
                        })

    import pandas as pd

    df = pd.DataFrame(rows)
    ov = df.groupby("k_anchors")[["pearson_all", "pearson_top50"]].mean().reset_index().to_dict(orient="records")
    hs = df[(df["cell_type"].isin(["Myeloid cells", "T cells CD4+"])) & (df["is_active_q4"])].groupby("k_anchors")[["pearson_all", "pearson_top50"]].mean().reset_index().to_dict(orient="records")
    hs_comp64 = df[(df["cell_type"].isin(["Myeloid cells", "T cells CD4+"])) & (df["is_active_q4"]) & (df["k_anchors"] == 64)].groupby("compound")[["pearson_all", "pearson_top50"]].mean()

    out = {
        "model": "ChemCPA_MultiLineage_CompositionalAE",
        "elapsed_sec": round(time.time() - t0, 2),
        "overall_by_k": ov,
        "high_signal_active_by_k": hs,
        "high_signal_k64_compound_mean_all": round(float(hs_comp64["pearson_all"].mean()), 4),
        "high_signal_k64_compound_mean_top50": round(float(hs_comp64["pearson_top50"].mean()), 4),
        "per_row_scores": rows,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/summary_op3_chemcpa.json").write_text(json.dumps(out, indent=2))
    print("ChemCPA DONE in", out["elapsed_sec"], "s")
    print("High-signal active by k:", hs)
    print("High-signal k=64 compound-grouped top50:", out["high_signal_k64_compound_mean_top50"])


if __name__ == "__main__":
    main()
