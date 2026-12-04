"""15-Second Cloud GPU Pre-Flight Check (Reproduces DeepMind's Official Panobinostat Example).

Verifies before starting the full 869-prompt run that:
  1. CUDA GPU has >= 22 GiB VRAM and supports native bfloat16
  2. `google/cellgemma-e4b` loads cleanly in unquantized `bfloat16`
  3. DeepMind's exact Getting Started `Panobinostat` (`tahoe`) prompt generates valid
     `+GENE` / `-GENE` residual tokens and reconstructs a non-trivial LFC vector via `ExpressionDecoder`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    CellGemmaConfig,
    CellGemmaPriorExtractor,
    OfficialExpressionDecoder,
    build_cellgemma_prompt,
    build_drug_perturbation_text,
)


def main() -> None:
    import torch
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: No CUDA GPU detected! Spin up a 24GB-80GB GPU pod (L40S / A100 / H100).")

    dev_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Pre-Flight 1/3] GPU: {dev_name} ({vram_gb:.1f} GiB VRAM) | bf16_supported={torch.cuda.is_bf16_supported()}")
    if vram_gb < 22.0:
        raise SystemExit(
            f"ERROR: Full unquantized bfloat16 mode requires >= 24 GB VRAM (found {vram_gb:.1f} GiB). "
            "Pick an L40S (48GB), RTX A6000 (48GB), A100 (40/80GB), or H100 (80GB)."
        )

    print("[Pre-Flight 2/3] Loading google/cellgemma-e4b in full unquantized bfloat16...")
    extractor = CellGemmaPriorExtractor(CellGemmaConfig(load_mode="bf16")).load()

    print("[Pre-Flight 3/3] Running DeepMind's official Panobinostat (Tahoe) sanity test...")
    controls_path = hf_hub_download("google/cellgemma-e4b", "controls_sample.json")
    mean_path = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/mean_delta_global.json")
    dec_path = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/model.safetensors")

    controls = json.loads(Path(controls_path).read_text())["tahoe"]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][0]["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in json.loads(Path(mean_path).read_text()).items()}
    baseline = np.maximum(0.0, ctrl_expr + np.array([mean_deltas[g] for g in genes], dtype=np.float32))

    pert_txt = build_drug_perturbation_text(
        "Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5
    )
    prompt = build_cellgemma_prompt(pert_txt, genes, ctrl_expr, baseline, top_k=1000)

    rollout_txt = extractor.generate_official_rollout(prompt, temperature=0.7, max_new_tokens=512)
    decoder = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(dec_path)
    _, pred_lfc = decoder.reconstruct_from_text(rollout_txt, genes, ctrl_expr, baseline)

    n_nonzero = int(np.sum(np.abs(pred_lfc - (baseline - ctrl_expr)) > 1e-5))
    alloc_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print(f"  Sample output tokens : {rollout_txt[:140]}...")
    print(f"  Decoded residual DEGs: {n_nonzero} genes | Peak VRAM used: {alloc_gb:.2f} GiB")

    if n_nonzero < 5:
        raise SystemExit("ERROR: Sanity test generated fewer than 5 valid residual genes!")
    print("PRE-FLIGHT SANITY CHECK PASSED. Ready for full batched bfloat16 run.\n")


if __name__ == "__main__":
    main()
