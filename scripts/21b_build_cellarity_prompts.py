"""CellGemma prompts for the Cellarity bundles (per-compound dose), same format as scripts/11c (GDPx)."""
from __future__ import annotations
import gzip, json, sys
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("b11c", Path(__file__).resolve().parent / "11c_build_ginkgo_prompts.py"); b11c = importlib.util.module_from_spec(spec); spec.loader.exec_module(b11c)


def build(tag: str, npz_path: Path, meta_path: Path, md: dict):
    npz = np.load(npz_path, allow_pickle=True); meta = json.loads(meta_path.read_text())
    all_genes = [str(g) for g in npz["all_gene_names"]]; cts = [str(c) for c in npz["cell_types"]]; ctrl_all = npz["ctrl_expr_all_genes"].astype(np.float32)
    delta = np.array([float(md.get(g, 0.0)) for g in all_genes], dtype=np.float32)
    src = {ct: b11c.topk_genes_str(ctrl_all[i], all_genes, 1000) for i, ct in enumerate(cts)}
    mg = {ct: b11c.topk_genes_str(np.maximum(ctrl_all[i] + delta, 0.0), all_genes, 1000) for i, ct in enumerate(cts)}
    recs = []
    for sk, ct, dr, dose in zip(npz["sample_keys"], npz["sample_cell_types"], npz["sample_compounds"], npz["sample_doses_uM"]):
        sk, ct, dr = str(sk), str(ct), str(dr); conc = f"{float(dose):g} uM"; smi = meta["compound_to_smiles"][dr]
        recs.append({"prompt_id": f"{tag}__{sk}", "dataset": tag, "sample_key": sk, "cell_type": ct, "compound": dr, "smiles": smi, "concentration": conc,
                     "wrapped_prompt": b11c.format_cellgemma_prompt(dr, smi, conc, src[ct], mg[ct])})
    return recs


def main():
    md = json.loads(Path(hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/mean_delta_global.json")).read_text())
    recs = build("cellarity_primary", Path("benchmarks/cellarity_primary/cellarity_primary_lfc.npz"), Path("benchmarks/cellarity_primary/splits_and_ceiling.json"), md) + \
           build("cellarity_lines", Path("benchmarks/cellarity_lines/cellarity_lines_lfc.npz"), Path("benchmarks/cellarity_lines/splits_and_ceiling.json"), md)
    out = Path("benchmarks/cellarity_prompts_all.jsonl.gz")
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        for r in recs: gz.write(json.dumps(r) + "\n")
    print(f"saved {len(recs)} prompts -> {out} ({out.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
