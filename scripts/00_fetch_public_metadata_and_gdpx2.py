"""Download lightweight metadata from google/cellgemma-e4b and processed tables from GDPx2.

Checks exact file sizes first via HfApi so we never pull multi-GB raw weights/FASTQs on CPU,
while capturing:
  1. Exact prompt contract, gene-token format, and decoder configs from `google/cellgemma-e4b`
  2. Compound SMILES, metadata, and differential expression tables from `ginkgo-datapoints/GDPx2`
"""

from __future__ import annotations

import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    cg_dir = data_dir / "cellgemma_meta"
    gdpx2_dir = data_dir / "gdpx2_raw"
    cg_dir.mkdir(parents=True, exist_ok=True)
    gdpx2_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()

    print("=== [1/2] Inspecting google/cellgemma-e4b repository tree ===")
    cg_info = api.model_info("google/cellgemma-e4b", files_metadata=True)
    cg_files = []
    for sib in cg_info.siblings:
        size_mb = (sib.size or 0) / (1024 * 1024)
        cg_files.append({"rfilename": sib.rfilename, "size_mb": round(size_mb, 3)})
    (cg_dir / "repo_files.json").write_text(json.dumps(cg_files, indent=2))
    print(f"Found {len(cg_files)} files in google/cellgemma-e4b.")

    # Download lightweight text/config/decoder-config files (< 25 MB, skip .safetensors/.bin)
    for item in cg_files:
        fname = item["rfilename"]
        if any(fname.endswith(ext) for ext in (".safetensors", ".bin", ".gguf", ".ot", ".h5")):
            continue
        if item["size_mb"] <= 35.0:
            print(f"  Downloading {fname} ({item['size_mb']} MB)...")
            hf_hub_download(
                repo_id="google/cellgemma-e4b",
                filename=fname,
                local_dir=str(cg_dir),
            )

    print("\n=== [2/2] Inspecting ginkgo-datapoints/GDPx2 dataset tree ===")
    gd_info = api.dataset_info("ginkgo-datapoints/GDPx2", files_metadata=True)
    gd_files = []
    for sib in gd_info.siblings:
        size_mb = (sib.size or 0) / (1024 * 1024)
        gd_files.append({"rfilename": sib.rfilename, "size_mb": round(size_mb, 3)})
    (gdpx2_dir / "repo_files.json").write_text(json.dumps(gd_files, indent=2))
    for item in gd_files:
        print(f"  GDPx2 file: {item['rfilename']} ({item['size_mb']} MB)")

    # Download compound library, metadata, and differential expression / counts (< 1.5 GB)
    for item in gd_files:
        fname = item["rfilename"]
        if item["size_mb"] <= 1500.0 and any(
            fname.endswith(ext) for ext in (".csv", ".parquet", ".json", ".md", ".tsv")
        ):
            print(f"  Downloading GDPx2 {fname} ({item['size_mb']} MB)...")
            hf_hub_download(
                repo_id="ginkgo-datapoints/GDPx2",
                filename=fname,
                repo_type="dataset",
                local_dir=str(gdpx2_dir),
            )

    print("\nAll metadata and GDPx2 benchmark files downloaded successfully.")


if __name__ == "__main__":
    main()
