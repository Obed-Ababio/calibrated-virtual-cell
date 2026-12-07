---
license: mit
task_categories: [tabular-regression]
tags: [single-cell, perturbation, drug-response, virtual-cell, benchmark, primary-tissue]
pretty_name: Primary-Tissue Perturbation Benchmarks (OP3 PBMC, Ginkgo GDPx2, GDPx1 A549)
size_categories: [1K<n<10K]
---

# Primary-Tissue Small-Molecule Perturbation Benchmarks

Ceiling-anchored benchmarks for predicting transcriptional responses of **primary human tissue** to small molecules,
released with the paper *Virtual Cell Foundation Models Do Not Transfer to Primary Human Tissue* (Ababio, 2026).
Code, scorer and leaderboard: https://github.com/Obed-Ababio/calibrated-virtual-cell

| Bundle | Source | Conditions | Compounds | Tissues / lineages | Replication | Ceiling (top-50 r) |
| :-- | :-- | --: | --: | :-- | :-- | :-- |
| `op3_pbmc` | GEO GSE279945 (10x scRNA-seq) | 869 | 146 | 6 PBMC lineages | 3 donors | 0.17–0.53 by lineage; 0.510 high-signal slice |
| `gdpx2_primary` | Ginkgo Datapoints GDPx2 (bulk DRUG-seq) | 328 | 82 | 4 primary solid tissues | 4 replicates | 0.84–0.92 |
| `gdpx1_a549` | Ginkgo Datapoints GDPx1 (bulk DRUG-seq) | 144 | 144 | A549 (cross-assay control) | 4 replicates | 0.686 |
| `tahoe_a549` | vevotx/Tahoe-100M (split-pool scRNA) | 95 wells | 18 (+DMSO) | A549 in-domain positive control | split-half | 0.747 |

Each bundle ships a log-fold-change matrix versus **DMSO-only** vehicle on 3,000 evaluation genes, control expression per lineage,
SMILES per compound, held-out activity scores, leave-one-donor/replicate-out noise ceilings, and 5 compound-disjoint CV folds
(`splits_and_ceiling.json`). Score any model with the 5-line API in `src/audit/evaluate.py`; Croissant metadata in `croissant.json`;
datasheet in `DATASHEET.md`.

## Zero-shot / few-shot protocol
A **zero-shot** model sees the prompt (control expression, compound SMILES/name, dose) only. A **few-shot** model may additionally
use the LFC of `k ∈ {8, 16, 32, 64}` *anchor* compounds drawn from the fold's calibration pool with the published seeds
(`seed = fold_idx + 100·k`). Report model-centered top-50 Pearson Δ, per lineage and pooled, compound-aggregated, with the ceiling.

## Leaderboard (OP3, high-signal Myeloid + CD4+ T, active compounds, k = 64, top-50 r; ceiling 0.510)
| Method | r | % ceiling |
| :-- | --: | --: |
| Morgan Ridge (k=64) | 0.351 | 69 |
| Tanimoto k-NN (k=64) | 0.347 | 68 |
| CellGemma-E4B, residual-only best decoder | 0.137 | 27 |
| CellGemma-E4B, decoded-LFC Ridge probe (k=64) | 0.141 | 28 |
| CellGemma-E4B, retrained rank decoder (k=64) | 0.074 | 14 |
| CellGemma-E4B, LoRA fine-tuned (k=64, fold 0) | 0.048 | 9 |
| CellGemma-E4B, model-centered zero-shot | 0.038 | 7 |
| Arc STATE (ST-SE-Tahoe), decoded (18 drugs) | 0.050 | 10 |
| ChemCPA (k=64) | 0.028 | 5 |

## Citation
Ababio, O. (2026). Virtual Cell Foundation Models Do Not Transfer to Primary Human Tissue: A Cross-Architecture, Multi-Tissue Audit
of Small-Molecule Perturbation Prediction. Preprint.

## Licensing
Derived artifacts: MIT. GSE279945 is public-domain GEO data; Ginkgo Datapoints GDPx1/GDPx2 are redistributed as derived
pseudobulk LFC matrices only; check Ginkgo's terms before further redistribution. Tahoe-100M is CC-BY-4.0 (vevotx).
