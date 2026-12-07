"""Build official CellGemma-E4B prompts for GDPx2 (4 primary non-blood tissues, 328 prompts)
and GDPx1 (A549 cancer-line positive control, 144 prompts).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download
import numpy as np


def topk_genes_str(expr: np.ndarray, genes: List[str], k: int = 1000) -> str:
    idx = np.argsort(expr)[::-1][:k]
    return " ".join(genes[i] for i in idx)


def format_cellgemma_prompt(drug: str, smiles: str, conc_str: str, source_str: str, mean_global_str: str) -> str:
    return (
        "<bos><|turn>user\n"
        "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
        "to the perturbation under the stated experimental conditions. You are given the dataset-wide "
        "average prediction in 'Mean Global prediction:' and you need to predict the residual from "
        "that mean to the true final expression.\n\n"
        f"Drug name: {drug}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {conc_str}\n\n"
        f"Source: {source_str}\n"
        f"Mean Global prediction: {mean_global_str}\n"
        "Target: <turn|>\n"
        "<|turn>model\n"
    )


def build_prompts_for_benchmark(
    dataset_tag: str,
    npz_path: Path,
    meta_path: Path,
    conc_str: str,
    tahoe_mean_delta: Dict[str, float],
) -> List[dict]:
    npz = np.load(npz_path, allow_pickle=True)
    meta = json.loads(meta_path.read_text())
    all_genes = [str(g) for g in npz["all_gene_names"]]
    cts = [str(c) for c in npz["cell_types"]]
    ctrl_all = npz["ctrl_expr_all_genes"].astype(np.float32)

    delta_vec = np.array([float(tahoe_mean_delta.get(g, 0.0)) for g in all_genes], dtype=np.float32)
    ct_source = {}
    ct_mean_global = {}
    for i, ct in enumerate(cts):
        ct_source[ct] = topk_genes_str(ctrl_all[i], all_genes, k=1000)
        ct_mean_global[ct] = topk_genes_str(np.maximum(ctrl_all[i] + delta_vec, 0.0), all_genes, k=1000)

    records = []
    s_keys = [str(k) for k in npz["sample_keys"]]
    s_cts = [str(c) for c in npz["sample_cell_types"]]
    s_drugs = [str(d) for d in npz["sample_compounds"]]
    smi_map = meta["compound_to_smiles"]
    for sk, ct, dr in zip(s_keys, s_cts, s_drugs):
        smi = smi_map[dr]
        records.append({
            "prompt_id": f"{dataset_tag}__{sk}",
            "dataset": dataset_tag,
            "sample_key": sk,
            "cell_type": ct,
            "compound": dr,
            "smiles": smi,
            "concentration": conc_str,
            "wrapped_prompt": format_cellgemma_prompt(dr, smi, conc_str, ct_source[ct], ct_mean_global[ct]),
        })
    return records


def main() -> None:
    md_path = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/mean_delta_global.json")
    tahoe_md = json.loads(Path(md_path).read_text())

    recs_g2 = build_prompts_for_benchmark(
        "gdpx2",
        Path("benchmarks/gdpx2_primary/gdpx2_lfc.npz"),
        Path("benchmarks/gdpx2_primary/splits_and_ceiling.json"),
        "0.9 uM",
        tahoe_md,
    )
    recs_g1 = build_prompts_for_benchmark(
        "gdpx1",
        Path("benchmarks/gdpx1_a549/gdpx1_a549_lfc.npz"),
        Path("benchmarks/gdpx1_a549/splits_and_ceiling.json"),
        "1 uM",
        tahoe_md,
    )
    all_recs = recs_g2 + recs_g1
    out_p = Path("benchmarks/gdpx_prompts_all.jsonl.gz")
    with gzip.open(out_p, "wt", encoding="utf-8") as gz:
        for r in all_recs:
            gz.write(json.dumps(r) + "\n")
    print(f"Saved {len(all_recs)} prompts ({len(recs_g2)} GDPx2 + {len(recs_g1)} GDPx1) to {out_p} ({out_p.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
