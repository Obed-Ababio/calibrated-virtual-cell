"""Build the Zero-Leakage Primary Human PBMC Benchmark (OP3 / GSE279945) for CellGemma.

Processes `data/op3_raw/pseudobulk.h5ad` (144 small-molecule perturbations across 6 primary
human immune cell types and 3 healthy donors; 100% absent from CellGemma training):
  1. Subsets to CellGemma's canonical protein-coding HGNC gene vocabulary.
  2. Library-size normalizes (`target_sum=1e4`) + `log1p`, computes donor-matched DMSO LFCs,
     and aggregates clean pseudobulk signatures per `(cell_type, compound)`.
  3. Partitions compounds into held-out chemical-pharmacophore clusters and mines real
     Transcriptional Cliffs (structurally similar drug pairs with divergent PBMC responses).
  4. Exports self-contained `benchmarks/op3_pbmc/` bundle (<15 MB, Git-trackable) including
     exact Gemma-4 turn-wrapped prompts (`prompts_op3.jsonl.gz`) ready for RTX 3080 Ti GPU run.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Dict, List

import anndata as ad
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cellgemma_extractor import (
    build_cellgemma_prompt,
    build_drug_perturbation_text,
)
from src.splits.scaffold_cliffs import (
    compute_chemical_fingerprints,
    mine_transcriptional_cliffs,
    tanimoto_similarity_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare OP3 primary human PBMC benchmark.")
    parser.add_argument("--raw_dir", default="data/op3_raw")
    parser.add_argument("--cellgemma_meta_dir", default="data/cellgemma_meta")
    parser.add_argument("--out_dir", default="benchmarks/op3_pbmc")
    parser.add_argument("--n_clusters", type=int, default=7, help="Number of held-out chemical clusters")
    parser.add_argument(
        "--top_hvg_eval",
        type=int,
        default=3000,
        help="Number of most perturbation-responsive protein-coding genes stored in LFC matrix",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    meta_dir = Path(args.cellgemma_meta_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading OP3 pseudobulk.h5ad and CellGemma canonical gene list...")
    adata = ad.read_h5ad(raw_dir / "pseudobulk.h5ad")
    moa_df = pd.read_csv(raw_dir / "moa_annotations.csv")

    with open(meta_dir / "controls_sample.json", encoding="utf-8") as f:
        cg_controls = json.load(f)
    cg_genes_set = {g.upper() for g in cg_controls["tahoe"]["genes"]}

    with open(meta_dir / "tokenizer.json", encoding="utf-8") as f:
        tok_vocab = json.load(f)["model"]["vocab"]

    # Keep genes present in BOTH OP3 and CellGemma's protein-coding single-token vocabulary
    var_upper = [str(g).upper() for g in adata.var_names]
    keep_var_idx = [
        i for i, g in enumerate(var_upper) if g in cg_genes_set and g in tok_vocab
    ]
    full_genes = [var_upper[i] for i in keep_var_idx]
    print(f"Matched {len(full_genes)} single-token human protein-coding genes in OP3.")

    raw_x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    counts = raw_x[:, keep_var_idx].astype(np.float32)

    # Library-size normalize (target_sum = 10,000) + log1p per CellGemma preprocessing contract
    lib_sizes = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    expr = np.log1p(counts / lib_sizes * 1e4)

    obs = adata.obs.reset_index(drop=True)
    is_ctrl = obs["control"].astype(bool).to_numpy()

    # Negative control drug names in OP3: DMSO
    neg_mask = is_ctrl & (obs["sm_name"].astype(str).str.upper().str.contains("DMSO"))
    if neg_mask.sum() == 0:
        neg_mask = is_ctrl

    print("[2/5] Computing donor-matched DMSO baseline & perturbation LFCs across 6 PBMC cell types...")
    # Compute control profiles per (cell_type, donor_id) and global cell_type control
    cell_types = sorted(obs["cell_type"].astype(str).unique())
    donors = sorted(obs["donor_id"].astype(str).unique())

    ct_donor_ctrl: Dict[tuple, np.ndarray] = {}
    ct_ctrl_full: Dict[str, np.ndarray] = {}
    for ct in cell_types:
        ct_neg = (obs["cell_type"] == ct).to_numpy() & neg_mask
        ct_ctrl_full[ct] = expr[ct_neg].mean(axis=0)
        for d in donors:
            d_neg = ct_neg & (obs["donor_id"] == d).to_numpy()
            ct_donor_ctrl[(ct, d)] = expr[d_neg].mean(axis=0) if d_neg.sum() > 0 else ct_ctrl_full[ct]

    # Treat non-DMSO compounds (146 small molecules)
    treat_obs = obs[~neg_mask].copy()
    moa_lookup = dict(zip(moa_df["sm_name"].astype(str), moa_df["moa"].fillna("unknown").astype(str)))

    sample_keys: List[str] = []
    sample_cts: List[str] = []
    sample_drugs: List[str] = []
    sample_smiles: List[str] = []
    sample_doses: List[float] = []
    sample_moas: List[str] = []
    full_lfc_rows: List[np.ndarray] = []

    grouped = treat_obs.groupby(["cell_type", "sm_name"], observed=True)
    for (ct, drug), grp in grouped:
        ct_str = str(ct)
        drug_str = str(drug)
        smi = str(grp["SMILES"].iloc[0])
        if not smi or smi.lower() == "nan":
            continue
        dose = float(grp["dose_uM"].iloc[0])

        donor_deltas = []
        for row_idx, r in grp.iterrows():
            d_str = str(r["donor_id"])
            donor_deltas.append(expr[row_idx] - ct_donor_ctrl[(ct_str, d_str)])
        mean_lfc = np.mean(donor_deltas, axis=0)

        sample_keys.append(f"{ct_str}__{drug_str}")
        sample_cts.append(ct_str)
        sample_drugs.append(drug_str)
        sample_smiles.append(smi)
        sample_doses.append(dose)
        sample_moas.append(moa_lookup.get(drug_str, "unknown"))
        full_lfc_rows.append(mean_lfc)

    full_lfc_mat = np.asarray(full_lfc_rows, dtype=np.float32)  # (N_cond, G_full)
    print(f"Built {len(sample_keys)} clean donor-matched (cell_type, drug) signatures.")

    # Select top responsive genes across the dataset for compact storage (<12 MB in Git)
    # while still building prompts from ALL ~16k full_genes per CellGemma's top-1000 Source contract!
    gene_rms = np.sqrt(np.mean(full_lfc_mat ** 2, axis=0))
    eval_gene_idx = np.argsort(gene_rms)[::-1][: min(args.top_hvg_eval, len(full_genes))]
    eval_gene_idx.sort()
    eval_genes = [full_genes[i] for i in eval_gene_idx]
    eval_lfc_mat = full_lfc_mat[:, eval_gene_idx]

    print("[3/5] Clustering 144+ compounds into chemical-pharmacophore series & mining cliffs...")
    compound_to_smiles: Dict[str, str] = {}
    for d, s in zip(sample_drugs, sample_smiles):
        compound_to_smiles[d] = s
    unique_compounds = sorted(compound_to_smiles.keys())
    uniq_smiles = [compound_to_smiles[d] for d in unique_compounds]

    fps = compute_chemical_fingerprints(uniq_smiles, n_bits=2048)
    sim_mat = tanimoto_similarity_matrix(fps)
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)

    # Hierarchical Ward clustering on Morgan distance gives balanced structural classes (~18-24 drugs)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="ward")
    labels = fcluster(Z, t=args.n_clusters, criterion="maxclust")

    heldout_clusters: Dict[str, List[str]] = {}
    for cid in range(1, args.n_clusters + 1):
        members = [unique_compounds[i] for i in range(len(unique_compounds)) if labels[i] == cid]
        if len(members) >= 12:
            heldout_clusters[f"chem_series_{cid}"] = members

    # Mine real Transcriptional Cliffs across T cells CD4+ and Myeloid cells
    cliff_records = []
    drug_to_u_idx = {d: i for i, d in enumerate(unique_compounds)}
    for ct in cell_types:
        ct_rows = [i for i, c in enumerate(sample_cts) if c == ct]
        ct_u_idx = [drug_to_u_idx[sample_drugs[i]] for i in ct_rows]
        ct_sim = sim_mat[np.ix_(ct_u_idx, ct_u_idx)]
        ct_lfc = eval_lfc_mat[ct_rows]
        cliffs = mine_transcriptional_cliffs(
            sim_matrix=ct_sim,
            lfc_matrix=ct_lfc,
            min_chem_sim=0.30,  # Top structural neighbors in diverse LINCS 144-compound space
            max_lfc_corr=0.15,
            min_effect_norm=1.5,
            subtract_mean_shift=True,
        )
        for cp in cliffs[:25]:
            cliff_records.append(
                {
                    "cell_type": ct,
                    "compound_a": sample_drugs[ct_rows[cp.idx_a]],
                    "compound_b": sample_drugs[ct_rows[cp.idx_b]],
                    "tanimoto_sim": round(cp.chem_similarity, 4),
                    "residual_lfc_corr": round(cp.lfc_correlation, 4),
                    "delta_lfc_norm": round(cp.delta_lfc_norm, 4),
                }
            )

    print(
        f"Created {len(heldout_clusters)} chemical clusters "
        f"(sizes: {[len(v) for v in heldout_clusters.values()]}) "
        f"and mined {len(cliff_records)} real PBMC transcriptional cliffs."
    )

    print("[4/5] Building exact CellGemma prompts (`prompts_op3.jsonl.gz`)...")
    # Use Parse PBMC global mean delta on overlapping genes (or dataset leave-cluster-out mean shift)
    with open(meta_dir / "decoders/parse/mean_delta_global.json", encoding="utf-8") as f:
        parse_mean_delta = {k.upper(): float(v) for k, v in json.load(f).items()}
    parse_vec_full = np.array([parse_mean_delta.get(g, 0.0) for g in full_genes], dtype=np.float32)

    prompts_path = out_dir / "prompts_op3.jsonl.gz"
    with gzip.open(prompts_path, "wt", encoding="utf-8") as gz:
        for i, key in enumerate(sample_keys):
            ct = sample_cts[i]
            ctrl_vec = ct_ctrl_full[ct]
            base_vec = np.maximum(0.0, ctrl_vec + parse_vec_full)
            pert_txt = build_drug_perturbation_text(
                drug_name=sample_drugs[i],
                smiles=sample_smiles[i],
                concentration_um=sample_doses[i],
            )
            wrapped = build_cellgemma_prompt(
                perturbation_text=pert_txt,
                genes=full_genes,
                ctrl_expr=ctrl_vec,
                mean_global_baseline_expr=base_vec,
                top_k=1000,
            )
            rec = {
                "sample_key": key,
                "cell_type": ct,
                "compound": sample_drugs[i],
                "smiles": sample_smiles[i],
                "dose_uM": sample_doses[i],
                "moa": sample_moas[i],
                "wrapped_prompt": wrapped,
            }
            gz.write(json.dumps(rec) + "\n")

    print("[5/5] Saving compact Git-ready benchmark bundle...")
    (out_dir / "genes.json").write_text(json.dumps(eval_genes, indent=2))
    splits_payload = {
        "dataset": "OP3_GSE279945_Primary_Human_PBMC",
        "num_conditions": len(sample_keys),
        "num_unique_compounds": len(unique_compounds),
        "num_eval_genes": len(eval_genes),
        "cell_types": cell_types,
        "unique_compounds": unique_compounds,
        "compound_to_smiles": compound_to_smiles,
        "compound_to_moa": moa_lookup,
        "heldout_clusters": heldout_clusters,
        "cliff_pairs": cliff_records,
    }
    (out_dir / "splits_and_cliffs.json").write_text(json.dumps(splits_payload, indent=2))

    ctrl_eval = np.asarray([ct_ctrl_full[ct][eval_gene_idx] for ct in cell_types], dtype=np.float16)
    base_eval = np.asarray(
        [np.maximum(0.0, ct_ctrl_full[ct] + parse_vec_full)[eval_gene_idx] for ct in cell_types],
        dtype=np.float16,
    )
    np.savez_compressed(
        out_dir / "op3_pseudobulk_lfc.npz",
        sample_keys=np.array(sample_keys, dtype=object),
        sample_cell_types=np.array(sample_cts, dtype=object),
        sample_compounds=np.array(sample_drugs, dtype=object),
        sample_smiles=np.array(sample_smiles, dtype=object),
        sample_doses=np.array(sample_doses, dtype=np.float32),
        lfc_matrix=eval_lfc_mat.astype(np.float16),
        cell_types=np.array(cell_types, dtype=object),
        ctrl_expr=ctrl_eval,
        mean_baseline_expr=base_eval,
    )

    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name:30s} : {p.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
