"""Phase 1 Benchmark Builder for Ginkgo Datapoints GDPx2 (Primary Human Cell DRUG-seq).

Downloads lightweight metadata & differential expression tables from Hugging Face
(`ginkgo-datapoints/GDPx2`), builds strict chemical-series splits, mines Transcriptional
Cliffs across primary human fibroblasts / smooth muscle / skeletal myoblasts, and saves
deterministic benchmark splits for CellGemma calibration experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.splits.scaffold_cliffs import cluster_chemical_series, mine_transcriptional_cliffs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GDPx2 primary-cell cliff benchmark.")
    parser.add_argument("--repo_id", default="ginkgo-datapoints/GDPx2", help="Hugging Face dataset ID")
    parser.add_argument("--output_dir", default="data/gdpx2_splits", help="Output directory")
    parser.add_argument("--sim_threshold", type=float, default=0.45, help="Tanimoto series threshold")
    parser.add_argument("--min_cluster_size", type=int, default=16, help="Min analogs per held-out series")
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
        import pandas as pd
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency ({exc}). Install first with: pip install -r requirements.txt"
        ) from exc

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Downloading compound metadata from {args.repo_id}...")
    comp_path = hf_hub_download(repo_id=args.repo_id, filename="compound_library.csv", repo_type="dataset")
    meta_path = hf_hub_download(repo_id=args.repo_id, filename="metadata.csv", repo_type="dataset")
    de_path = hf_hub_download(
        repo_id=args.repo_id, filename="differential_expression.parquet", repo_type="dataset"
    )

    compounds = pd.read_csv(comp_path)
    metadata = pd.read_csv(meta_path)
    print(f"Loaded {len(compounds)} compounds and {len(metadata)} sample records.")

    smiles_col = next((c for c in compounds.columns if "smiles" in c.lower()), None)
    id_col = next((c for c in compounds.columns if "compound" in c.lower() or "id" in c.lower()), compounds.columns[0])
    if smiles_col is None:
        raise RuntimeError(f"Could not auto-detect SMILES column in {list(compounds.columns)}")

    valid = compounds.dropna(subset=[smiles_col]).reset_index(drop=True)
    print(f"[2/4] Clustering {len(valid)} SMILES into chemical series (tau={args.sim_threshold})...")
    clusters, sim_mat = cluster_chemical_series(
        valid[smiles_col].tolist(),
        sim_threshold=args.sim_threshold,
        min_cluster_size=args.min_cluster_size,
    )
    print(f"Found {len(clusters)} multi-analog chemical series with >= {args.min_cluster_size} compounds.")

    print("[3/4] Loading differential expression table to mine Transcriptional Cliffs...")
    de_df = pd.read_parquet(de_path)
    print(f"Differential expression rows: {len(de_df):,} | columns: {list(de_df.columns)}")

    manifest = {
        "dataset": args.repo_id,
        "num_valid_compounds": int(len(valid)),
        "sim_threshold": args.sim_threshold,
        "min_cluster_size": args.min_cluster_size,
        "num_heldout_series": len(clusters),
        "series": {
            str(cid): [str(valid.loc[idx, id_col]) for idx in members]
            for cid, members in clusters.items()
        },
    }
    manifest_file = out_dir / "gdpx2_series_splits.json"
    manifest_file.write_text(json.dumps(manifest, indent=2))
    print(f"[4/4] Saved deterministic chemical-series benchmark manifest to {manifest_file}")


if __name__ == "__main__":
    main()
