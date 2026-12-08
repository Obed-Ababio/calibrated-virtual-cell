# Do Virtual Cell Foundation Models Transfer to Primary Human Tissue?
### A Cross-Architecture Empirical Audit (`CellGemma-E4B`, `Arc STATE`, `ChemCPA`) & Diagnostic Instrument on Primary Human PBMCs (`OP3` / `GSE279945`)

- **Preprint v3 (in preparation; reviewer-hardened, related work, new robustness analyses):** [`paper/preprint_v3.tex`](paper/preprint_v3.tex) — see [`docs/PUBLICATION_PLAN.md`](docs/PUBLICATION_PLAN.md)
- **Preprint v2 (arXiv v2 record; 3-Model Class Audit):** [`paper/preprint_v2.pdf`](paper/preprint_v2.pdf) ([LaTeX](paper/preprint_v2.tex), [arXiv tarball](paper/arxiv_v2_submission.tar.gz))
- **Preprint v1 (`CellGemma-E4B` Focused Audit):** [`paper/preprint_v1.pdf`](paper/preprint_v1.pdf) ([LaTeX](paper/preprint_v1.tex), [arXiv tarball](paper/arxiv_v1_submission.tar.gz))
- **Reusable Diagnostic Toolkit:** [`src/audit/diagnostics.py`](src/audit/diagnostics.py) (LODO + Spearman–Brown donor noise ceiling, orthogonal variance decomposition, compound-level Holm–Bonferroni testing)
- **Executive Scientific Brief:** [`docs/FINDINGS_FOR_SCIENTIST_REVIEW.md`](docs/FINDINGS_FOR_SCIENTIST_REVIEW.md)
- **License:** [MIT License](LICENSE)

---

## Headline Summary

We audit **three distinct virtual-cell model families** on donor-resolved primary human peripheral blood mononuclear cells (`OP3` / `GSE279945`: 146 LINCS-overlapping compounds, 6 immune lineages, 3 healthy donors, 18 exact `Tahoe-100M` overlapping drugs):

1. **Model Family 1 — Gene-Native Perturbation LLM (`google/cellgemma-e4b`, full `bfloat16`, 2,607 rollouts + 355 prompt ablations):**
   - On active compounds in high-signal `Myeloid` + `CD4+ T` cells (leave-one-donor-out ceiling $r = 0.510$ on top-50 DEGs), 2D Morgan fingerprints reach **`r = 0.347`** (`Tanimoto k-NN`, 68% ceiling) and **`r = 0.351`** (`Morgan Ridge`, 69% ceiling) at $k = 64$ anchors, whereas retraining `CellGemma`'s rank decoder reaches only **`r = 0.074`** ($p = 2.19 \times 10^{-4}$ across $n = 52$ active compounds; $0.132$ vs. $0.016$, $p = 1.30 \times 10^{-5}$ across all $n = 146$ compounds).
   - Best scoring path anywhere (`Stage 1+2 Residual-Only` on `Parse`): **`+0.121`** row-averaged (`+0.137` compound-aggregated), collapsing to **`+0.027`** (`+0.038`) upon model-centering because **`84.0%`** of predicted LFC energy is a single compound-invariant signature anti-correlated with true mean shifts ($r = -0.205$).
2. **Model Family 2 — Continuous Set-Transformer (`arcinstitute/STATE`: `SE-600M` + `ST-SE-Tahoe`, 18 exact `Tahoe-100M` overlap drugs $\times$ 3 doses):**
   - `SE-600M` preserves strong primary blood drug biology: the empirical donor noise ceiling in native `X_state` (2,058-dim) space is **`0.513`** in `Myeloid` (`0.339` all dims; 3-donor oracle `0.737`) and **`0.436`** in `CD4+ T` (`0.244` all dims; oracle `0.663`).
   - Yet zero-shot `ST-SE-Tahoe` collapses to near-zero in its own native `X_state` space across all three doses (`0.05`, `0.5`, `5.0 µM`: `-0.002` to `+0.016` centered; `+0.050–0.060` decoded via intercept-free LODO Ridge to 3,000 genes).
   - **Contrasting failure mode:** Unlike `CellGemma`'s `84.0%` mode collapse, `Arc STATE` has low shared energy (`19.6%`) yet emits **orthogonal zero-correlation noise** ($r = -0.002$).
3. **Model Family 3 — SMILES-Conditioned Compositional Autoencoder (`ChemCPA`, trained directly on `OP3` anchors across $k \in \{8, 16, 32, 64\}$):**
   - Overfits severely at primary-cell anchor budgets (`-0.189 → -0.047 → -0.042 → +0.028` on active `Myeloid + CD4+ T`), beaten decisively by `Tanimoto k-NN` ($p = 5.03 \times 10^{-4}$) and `Morgan Ridge` ($p = 1.95 \times 10^{-5}$).

---

## Scoring Your Own Model in 5 Lines

```python
from src.audit.evaluate import load_benchmark, evaluate_predictions
bench = load_benchmark("benchmarks/op3_pbmc")          # or benchmarks/gdpx2_primary, benchmarks/gdpx1_a549
pred  = my_model.predict_lfc(bench.sample_keys, bench.smiles, bench.ctrl_expr)   # (N, 3000) LFC vs DMSO
report = evaluate_predictions(bench, pred, mode="zero_shot")
print(report["summary"])                                # per-lineage + pooled, % of donor/replicate ceiling
```

Benchmark documentation: [`docs/DATASHEET.md`](docs/DATASHEET.md) and Croissant metadata [`benchmarks/croissant.json`](benchmarks/croissant.json). Install with `pip install -e .` (`pyproject.toml`).

## Reviewer-Robustness Analyses (CPU)

```bash
# Hyperparameter sensitivity + nested-CV selection for the chemical baselines, CellGemma representation
# probes (Ridge / cosine-kNN from the model's own 3,000-dim outputs), extra metrics, 5-20 anchor seeds
python scripts/15_reviewer_robustness_cpu.py --k_values 16,64 --n_seeds 5
# Greedy log-det anchor design stability under kernel jitter (chem-only vs chem+CellGemma prior vs random)
python scripts/15b_anchor_design_stability_cpu.py
```

## GPU Experiments on a SLURM cluster (recommended)

One command: `bash slurm/go.sh` (see [`slurm/START_HERE.md`](slurm/START_HERE.md) for a non-technical walkthrough, [`slurm/README.md`](slurm/README.md) for the details). `bash slurm/setup_env.sh` then `bash slurm/run_all.sh` queues the positive control, the full LoRA grid (5 folds x 3 seeds x k in 8/16/32/64) and the STATE jobs, scores everything, and pushes a results branch. `bash slurm/selftest.sh` exercises the whole chain locally on CPU in under a minute.

## GPU Experiments (RunPod, credit-safe)

`scripts/16_lora_finetune_cellgemma_gpu.py` (LoRA fine-tuning on fold anchors), `scripts/17_positive_control_tahoe_gpu.py`
(in-domain Tahoe positive control), `scripts/18_state_batch_ablation.sh` (STATE covariate ablation),
`scripts/19_state_finetune_op3_gpu.sh` (STATE fine-tuning scaffold). Launch any of them with a hard time cap and
automatic pod stop via `scripts/runpod_launch.sh` (see header for usage; requires `RUNPOD_API_KEY`).

## Reproducing All Tables, Tests & Figures on CPU

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt matplotlib pytest

# 1. Run unit tests (including src/audit/diagnostics.py)
pytest -q

# 2. Reproduce CellGemma-E4B 5-fold CV, variance decomposition, 20-seed scaling & prompt ablations
python scripts/04_evaluate_calm_cell.py \
  --priors results/op3_cellgemma_bf16_priors.npz \
  --output_prefix results/summary_op3_bf16
python scripts/05_preprint_ablations_cpu.py
python scripts/06c_score_prompt_ablations_cpu.py

# 3. Reproduce ChemCPA & Arc STATE multi-model audit
python scripts/08b_run_chemcpa_op3_gpu.py
python scripts/08c_score_multimodel_audit.py

# 4. Regenerate all 5 publication figures (paper/figures/fig1..fig5.{pdf,png})
python scripts/07_generate_preprint_figures.py
python scripts/09_generate_fig5_multimodel.py
```
