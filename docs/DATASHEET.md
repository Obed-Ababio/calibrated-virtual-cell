# Datasheet: Primary-Tissue Small-Molecule Perturbation Benchmarks (`benchmarks/`)

Following Gebru et al. (2021). Version 0.3.0, December 2026. Maintainer: Obed Ababio (ababioobed98@gmail.com).

## Motivation
- **Purpose.** To test whether virtual-cell perturbation models trained on immortalized cancer lines transfer to small-molecule perturbations of primary human tissue, with every score anchored to an empirical biological noise ceiling and a matched-budget chemical baseline.
- **Creator / funding.** Built by a single independent researcher; no external funding.

## Composition
| Bundle | Source | Unit | N conditions | Compounds | Lineages / tissues | Features |
| :-- | :-- | :-- | --: | --: | --: | :-- |
| `op3_pbmc` | GEO GSE279945 (Open Problems Single-Cell Perturbations, NeurIPS 2023) | donor-pooled pseudobulk per (lineage, compound) | 869 | 146 (+DMSO) | 6 PBMC lineages, 3 donors | 3,000 eval genes, log1p-normalized LFC vs DMSO |
| `gdpx2_primary` | Ginkgo Datapoints GDPx2 (bulk DRUG-seq) | replicate-pooled per (tissue, compound) | 328 | 82 | 4 primary solid tissues | 3,000 eval genes (+20,450 control profile) |
| `gdpx1_a549` | Ginkgo Datapoints GDPx1 (bulk DRUG-seq) | replicate-pooled per compound | 144 | 144 (37 Tahoe overlap) | A549 cancer line | 3,000 eval genes |

Each bundle ships: the LFC matrix (`*.npz`), control expression per lineage, SMILES per compound, held-out-donor (or replicate) activity scores, leave-one-donor/replicate-out noise ceilings per lineage, and 5 compound-disjoint CV folds (`splits_and_ceiling.json`). `op3_pbmc` also ships the exact CellGemma prompts used (`prompts_*.jsonl.gz`).
- **Missing data.** Lineages with < 20 conditions are excluded from scoring. OP3 `T cells CD8+` and `T regulatory cells` are retained but flagged as near-noise by their ceilings.
- **Sensitive content.** None. Donors are de-identified healthy adults in the public source data.

## Collection and preprocessing
- Raw single-cell counts (OP3) were pseudobulked per donor × compound × lineage, intersected with CellGemma's single-token HGNC vocabulary (18,494 genes), normalized to 10^4 counts, log1p-transformed, and converted to donor-matched LFC against **DMSO-only** vehicle wells (the raw `control == True` flag also marks Belinostat and Dabrafenib positive controls; see paper §3). The 3,000 evaluation genes are the top genes by RMS LFC.
- GDPx1/GDPx2 bulk DRUG-seq counts were processed identically from Ginkgo's public releases (`scripts/10_build_ginkgo_benchmarks.py`).
- Noise ceilings: leave-one-donor-out (OP3) or leave-one-replicate-out (GDPx) Pearson on compound-specific residuals, all genes and top-50 DEGs, plus the Spearman–Brown K-donor oracle (`src/audit/diagnostics.py`).
- Scripts: `scripts/01_prepare_op3_benchmark.py`, `scripts/10_build_ginkgo_benchmarks.py`. Raw inputs are fetched by `scripts/00_fetch_public_metadata_and_gdpx2.py`.

## Recommended uses
- Zero-shot and few-shot (k ∈ {8,16,32,64} anchor compounds, fixed random draws reproducible from the fold seeds) evaluation of perturbation-response models on primary tissue, via `src/audit/evaluate.py`.
- Not intended for: training large models (the bundles are small and donor-pooled), clinical inference, or compound prioritization without wet-lab validation.

## Distribution and licensing
- Derived artifacts in this repository: MIT. Underlying data remain under their original terms (GEO public domain for GSE279945; Ginkgo Datapoints terms for GDPx1/GDPx2 — check redistribution terms before mirroring the GDPx bundles elsewhere).
- Croissant metadata: `benchmarks/croissant.json`.

## Maintenance
- Versioned with the repository; new model audits are added as `results/summary_*.json`. Issues via GitHub. The author commits to re-running the audit on new public virtual-cell releases while the repository is maintained.
