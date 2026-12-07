"""Save GDPx2/GDPx1 chemistry + ChemCPA local results and build compact AnnData inputs
for GPU Arc STATE + CellGemma-E4B execution on GDPx2 (4 primary tissues) and GDPx1 (A549).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import pickle
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_state_h5ad(name: str, data_dir: Path, dose_nM: float, is_gdpx1: bool, out_path: Path) -> None:
    st_dir = str(Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--arcinstitute--ST-SE-Tahoe/**/var_dims.pkl"), recursive=True)[0]).parent)
    vd = pickle.load(open(Path(st_dir) / "var_dims.pkl", "rb"))
    tahoe_drugs = set()
    for pk in vd["pert_names"]:
        if isinstance(pk, str) and pk.startswith("[("):
            m = re.search(r"\('([^']+)',\s*([0-9.]+),\s*'uM'\)", pk)
            if m:
                tahoe_drugs.add(m.group(1).lower().strip())

    meta = pd.read_csv(data_dir / "metadata.csv", low_memory=False)
    id_col = "sample_id" if "sample_id" in meta.columns else "sequenced_id"
    meta["sid"] = meta[id_col].astype(str)

    # 8 DMSO wells per cell line + all 4-rep treated wells for overlapping Tahoe drugs at dose_nM
    dmso_rows = meta[meta["sample_type"] == "Ginkgo Neg Control - DMSO"].groupby("cell_line", group_keys=False).head(8)
    trt_all = meta[(meta["sample_type"] != "Ginkgo Neg Control - DMSO") & (meta["compound_concentration"] == dose_nM)].copy()
    trt_all["drug_lc"] = trt_all["compound"].astype(str).str.lower().str.strip()
    trt_ov = trt_all[trt_all["drug_lc"].isin(tahoe_drugs)].groupby(["cell_line", "compound"], group_keys=False).head(4)

    keep_df = pd.concat([dmso_rows, trt_ov], ignore_index=True)
    gene_col = "gene_name" if is_gdpx1 else "gene"
    cols = keep_df["sid"].tolist() + [gene_col]
    tbl = pq.read_table(data_dir / "gene_counts.parquet", columns=cols)
    df_c = tbl.to_pandas()
    if not is_gdpx1:
        df_c = df_c.set_index("gene")
    df_c.index = df_c.index.astype(str)
    df_c = df_c[~df_c.index.duplicated(keep="first")]

    # Keep only the 20,450+ genes intersecting OP3/CellGemma + SE-600M protein-coding genes (cuts file size 3x!)
    op3_ad = ad.read_h5ad("benchmarks/op3_pbmc/op3_dmso_baseline.h5ad")
    op3_gene_set = {str(x).upper() for x in op3_ad.var_names}
    keep_genes = [g for g in df_c.index if g.upper() in op3_gene_set]
    df_c = df_c.loc[keep_genes]

    X_raw = df_c[keep_df["sid"].tolist()].to_numpy(dtype=np.float32).T
    ad_in = ad.AnnData(X=X_raw)
    ad_in.var_names = df_c.index.astype(str)
    ad_in.obs["cell_type"] = keep_df["cell_line"].astype(str).to_numpy()
    ad_in.obs["compound"] = keep_df["compound"].astype(str).to_numpy()
    ad_in.obs["is_dmso"] = (keep_df["sample_type"] == "Ginkgo Neg Control - DMSO").to_numpy()
    ad_in.obs["sample"] = "smp_1495"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ad_in.write_h5ad(out_path)
    print(f"Saved {out_path} ({ad_in.shape}, {out_path.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    from scripts_helper import run_chem_only
    build_state_h5ad("GDPx2", Path("data/ginkgo/gdpx2"), 900.0, False, Path("data/state_cache/ginkgo/gdpx2_state_in.h5ad"))
    build_state_h5ad("GDPx1", Path("data/ginkgo/gdpx1"), 1000.0, True, Path("data/state_cache/ginkgo/gdpx1_state_in.h5ad"))


if __name__ == "__main__":
    build_state_h5ad("GDPx2", Path("data/ginkgo/gdpx2"), 900.0, False, Path("data/state_cache/ginkgo/gdpx2_state_in.h5ad"))
    build_state_h5ad("GDPx1", Path("data/ginkgo/gdpx1"), 1000.0, True, Path("data/state_cache/ginkgo/gdpx1_state_in.h5ad"))
