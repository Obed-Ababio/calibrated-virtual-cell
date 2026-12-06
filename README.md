# Do Virtual Cell Foundation Models Transfer to Primary Human Tissue?
### An Empirical Audit of `CellGemma-E4B` on Primary Human PBMCs (`OP3` / `GSE279945`)

- **Preprint Manuscript (PDF):** [`paper/preprint_v1.pdf`](paper/preprint_v1.pdf) (LaTeX source: [`paper/preprint_v1.tex`](paper/preprint_v1.tex))
- **Executive Scientific Brief:** [`docs/FINDINGS_FOR_SCIENTIST_REVIEW.md`](docs/FINDINGS_FOR_SCIENTIST_REVIEW.md)
- **License:** [MIT License](LICENSE) (code, benchmark splits, and evaluation outputs; `OP3` / `GSE279945` is public open-access data; `google/cellgemma-e4b` is Apache 2.0)

---

## Headline Summary

We audit Google DeepMind's `google/cellgemma-e4b` (8B total / 4.5B active parameters, evaluated in full unquantized `bfloat16` across `2,607` official $T=0.7$ rollouts, `355` input-prompt ablation rollouts, and all five relevant pretrained decoders) on donor-resolved primary human peripheral blood mononuclear cells (`OP3` / `GSE279945`: 146 LINCS-overlapping compounds, 6 immune lineages, 3 healthy donors).

1. **Matched-Budget Transfer Failure (`k = 64` primary-cell anchor compounds):** On active compounds in high-signal primary `Myeloid` and `CD4+ T` cells (leave-one-donor-out ceiling $r = 0.510$ on top-50 DEGs), 2D Morgan fingerprints reach **`r = 0.347`** (`Tanimoto k-NN`, 68% of donor ceiling) and **`r = 0.351`** (`Morgan Ridge`, 69% of ceiling), whereas retraining `CellGemma`'s rank decoder on the identical 64 primary-cell compounds reaches only **`r = 0.074`** ($p = 2.19 \times 10^{-4}$ across $n = 52$ unique active compounds; $0.132$ vs. $0.016$, $p = 1.30 \times 10^{-5}$ across all $n = 146$ compounds and 6 lineages).
2. **Residual-Only Peak vs. Generic Signature Collapse:** Across the entire study, `CellGemma`'s highest score on any scoring path is **`r = +0.121`** (`stage12_residual_only` on the baseline `Parse` prompt), which collapses to **`r = +0.027`** upon model-centering across compounds—reflecting that `84.0%` of `CellGemma`'s predicted LFC variance (`46.4%` of Stage-1 residual energy) is a single compound-invariant signature rather than drug-specific pharmacology.
3. **Exhaustive Input-Prompt & Housekeeping Masking Ablations:** Pairing `Tahoe` or `SciPlex` global shifts with their matched decoders, supplying the true out-of-fold empirical `OP3` mean-global baseline, prompting at `10 µM`, or stripping mitochondrial (`MT-*`) and ribosomal (`RP[SL]*`) transcripts before or after inference fails to rescue transfer.

---

## Reproducing All Tables & Figures on CPU (From Included `bfloat16` Outputs)

All curated benchmark arrays (`benchmarks/op3_pbmc/`) and raw `bfloat16` model rollouts/priors (`results/op3_cellgemma_bf16_priors.*`, `results/op3_prompt_ablations_bf16.*`) are included directly in this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt matplotlib

# 1. Run unit tests
pytest -q

# 2. Reproduce main 5-fold cross-validation evaluation
python scripts/04_evaluate_calm_cell.py \
  --priors results/op3_cellgemma_bf16_priors.npz \
  --output_prefix results/summary_op3_bf16

# 3. Reproduce variance decomposition, 20-seed scaling, Holm-Bonferroni tests & housekeeping masking
python scripts/05_preprint_ablations_cpu.py

# 4. Reproduce 6-variant bfloat16 input-prompt & residual-only scoring table
python scripts/06c_score_prompt_ablations_cpu.py

# 5. Regenerate all 4 publication figures (paper/figures/fig1..fig4.{pdf,png})
python scripts/07_generate_preprint_figures.py
```

## Re-Running Full `bfloat16` GPU Extraction From Scratch (~48 GB VRAM)

```bash
# Main 869-prompt extraction (3x T=0.7 rollouts + 2-step KV-cached priors)
bash scripts/run_cloud_gpu.sh 8 3

# 355-prompt input/baseline/dose ablation on active Myeloid + CD4+ T compounds
python scripts/06b_run_prompt_ablations_gpu.py --batch_size 8 --num_rollouts 2 --max_new_tokens 512
```
