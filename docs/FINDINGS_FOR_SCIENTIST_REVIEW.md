# Empirical Audit (v1 Preprint Package — Final Review Pass): Does `CellGemma-E4B` Transfer to Primary Human Blood Cells?

**Prepared for final sign-off / bioRxiv & arXiv posting** | **Updated:** December 6, 2026  
**Model audited:** `google/cellgemma-e4b` (Google DeepMind, released Dec 1, 2026; Gemma 4 E4B, full unquantized `bfloat16`)  
**Benchmark:** Open Problems Single-Cell Perturbations (`OP3` / `GSE279945`) — primary human PBMCs across 3 healthy donors, 6 immune lineages, 146 LINCS-overlapping small molecules, 869 donor-matched drug conditions.  
**Compiled v1 Preprint PDF:** [`paper/preprint_v1.pdf`](../paper/preprint_v1.pdf) (`paper/preprint_v1.tex`) | **License:** [`LICENSE`](../LICENSE) (MIT)

---

## Changelog from Second Review Pass (All 6 Items Closed)

1. **Added the `Stage 1+2 Residual-Only` column (`+0.121` row-averaged / `+0.137` compound-aggregated) to Table 2, Figure 4A, and the Abstract:** Highlighted explicitly as the highest `CellGemma` score anywhere in the repository (`+0.121` on `baseline_parse_1uM`), and demonstrated that model-centering across compounds immediately collapses it to **`+0.027`** (`+0.038` compound-aggregated)—showing ~80% of that `0.121` comes from a compound-invariant lineage shift rather than knowing which drug was applied, and still trailing `Tanimoto k-NN` (`0.347`) by nearly 3× and the `0.510` donor ceiling by >4×.
2. **Completed all 5 pretrained decoders in both Zero-Shot and Model-Centered form in Table 1A:** Added `EmeraldBay` zero-shot (`-0.156`) and `L1000` zero-shot (`-0.003`) plus `Parse` model-centered (`+0.038`), showing systematically that **three of five pretrained decoders (`Tahoe`, `EmeraldBay`, `SciPlex` — all three single-cell cancer drug decoders) invert on primary human blood**.
3. **Swept every $p$-value and float directly from `summary_op3_preprint_ablations.json`:** Fixed `Tahoe` zero-shot (`5.26e-5` from `5.2592e-5`), `SciPlex` zero-shot (`3.92e-5` from `3.9188e-5`), `Tahoe` centered (`1.76e-6`), `SciPlex` centered (`3.31e-6`), `EmeraldBay` centered (`3.65e-6`), `Logit` (`1.57e-6`), and exact 96-test Holm values (`0.9250` for `Parse`, `0.0087` for `CrossTissueSubspace`).
4. **Stated the baseline prompt fairness point explicitly:** Added a dedicated claim noting that `baseline_parse_1uM` is the single most favorable prompt configuration for `CellGemma-E4B` across all six tested variants on both residual-only (`+0.121`) and drug-specific (`+0.027`) metrics.
5. **Held anchor design strictly constant across the `k = 8, 16, 32, 64` scaling series (20 matched random seeds):** Computed all 20 random anchor seeds $\times$ 5 folds ($100$ draws per $k$) for `CellGemma + Retrained Decoder` (`0.007 ± 0.038 → 0.024 ± 0.035 → 0.040 ± 0.030 → 0.059 ± 0.018`, vs. `Tanimoto k-NN` `0.055 ± 0.047 → 0.087 ± 0.052 → 0.163 ± 0.059 → 0.256 ± 0.031`; and under `active_chem_only`: `-0.039 → -0.050 → +0.020 → +0.043` vs. `0.123 → 0.185 → 0.256 → 0.310`), eliminating the single-seed $k=32$ bump (`0.094`) in Figure 1A and the text.
6. **Added root `LICENSE` (MIT) and refreshed `README.md` with one-command CPU reproduction instructions.**

---

## 1. Calibration Scaling & Matched-Budget Primary Comparison

![Figure 1: Calibration Scaling and Empirical Donor Reproducibility](../paper/figures/fig1_scaling_and_ceiling.png)

### Table 1: Matched-Budget ($k = 64$ Random Primary-Cell Anchors) Comparison Across All Five Pretrained Decoders
*Metrics are aggregated per unique compound first ($n = 52$ unique active compounds in `Myeloid`/`CD4+ T`; $n = 146$ overall).*

| Method ($k = 64$ anchors or zero-shot) | All 3,000 $r$ | Top-50 DEG $r$ | % of Donor Ceiling | $\Delta r$ vs. `k-NN` | Paired $t$-test $p$ | $p_{\text{Holm}}$ (96 tests) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. High-Signal Slice (`Myeloid` + `CD4+ T`, Active Q4; Donor Ceiling = `0.510`, $n = 52$)** | | | | | | |
| **`Morgan Ridge` ($k = 64$)** | 0.250 | **0.351** | **69%** | +0.004 | `0.8337` | — |
| **`Tanimoto k-NN` ($k = 64$, Primary Ref.)** | **0.266** | **0.347** | **68%** | — | — | — |
| `CellGemma Parse Decoder` (Stage 1+2 Residual-Only)† | 0.028 | 0.137 | 27% | -0.210 | `1.58e-3` | — |
| `CellGemma + Retrained Decoder` ($k = 64$)* | 0.017 | 0.074 | 14% | -0.274 | **`2.19e-4`** | **Primary Test** |
| `CellGemma L1000 Decoder` (Model-Centered) | 0.034 | 0.068 | 13% | -0.279 | `1.41e-5` | — |
| `CellGemma SciPlex Decoder` (Model-Centered) | 0.023 | 0.039 | 8% | -0.308 | `3.31e-6` | — |
| `CellGemma Parse Decoder` (Zero-Shot) | -0.000 | 0.039 | 8% | -0.309 | `2.53e-3` | — |
| `CellGemma Tahoe Decoder` (Model-Centered) | 0.027 | 0.038 | 7% | -0.309 | `1.76e-6` | — |
| `CellGemma Parse Decoder` (Model-Centered) | 0.025 | 0.038 | 7% | -0.309 | `2.64e-6` | — |
| `CellGemma EmeraldBay Decoder` (Model-Centered) | 0.017 | 0.025 | 5% | -0.323 | `3.65e-6` | — |
| `CellGemma 2-Step Logit Prior` (Zero-Shot) | 0.004 | 0.003 | 1% | -0.344 | `1.57e-6` | — |
| `CellGemma L1000 Decoder` (Zero-Shot) | -0.009 | -0.003 | 0% | -0.350 | `9.72e-4` | — |
| `CellGemma Tahoe Decoder` (Zero-Shot) | -0.057 | -0.151 | Inverted | -0.498 | `5.26e-5` | — |
| `CellGemma EmeraldBay Decoder` (Zero-Shot) | -0.065 | -0.156 | Inverted | -0.503 | `4.63e-5` | — |
| `CellGemma SciPlex Decoder` (Zero-Shot) | -0.065 | -0.165 | Inverted | -0.512 | `3.92e-5` | — |
| **B. Pooled Across All 6 PBMC Lineages (Donor Ceiling = `0.370`, $n = 146$)** | | | | | | |
| **`Tanimoto k-NN` ($k = 64$, Primary Ref.)** | **0.084** | **0.131** | **36%** | — | — | — |
| `Morgan Ridge` ($k = 64$) | 0.071 | 0.123 | 33% | -0.008 | `0.4355` | `1.0000` |
| `CellGemma Parse Decoder` (Zero-Shot) | 0.028 | 0.029 | 8% | -0.103 | `0.0125` | `0.9250` |
| `CellGemma Tahoe Decoder` (Zero-Shot) | 0.049 | 0.028 | 7% | -0.105 | `0.0317` | `1.0000` |
| `CellGemma + Cross-Tissue Subspace` ($k = 64$) | 0.009 | 0.027 | 7% | -0.105 | `1.00e-4` | `0.0087` |
| `CellGemma + Retrained Decoder` ($k = 64$)* | 0.001 | 0.016 | 4% | -0.116 | **`1.30e-5`** | **`< 0.001`** |
| `CellGemma 2-Step Logit Prior` (Zero-Shot) | 0.000 | 0.011 | 3% | -0.120 | `< 1e-5` | **`< 0.001`** |

*\*Pre-specified primary test: 95% bootstrap CI on $\Delta r$ is `[0.139, 0.408]` (Wilcoxon $p = 4.24 \times 10^{-4}$) on the high-signal active slice, and `[0.067, 0.166]` (Wilcoxon $p = 5.64 \times 10^{-5}$) across all 146 compounds. †Across all 5 decoders, compound-aggregated Stage 1+2 Residual-Only spans `0.118–0.157` ($p \le 3.06 \times 10^{-3}$ vs. `k-NN`) and collapses to `0.025–0.068` upon model-centering.*

---

## 2. Mechanistic Variance Decomposition & All-Decoder Check

![Figure 2: Variance Decomposition](../paper/figures/fig2_variance_decomposition.png)

![Figure 3: Pretrained Decoders and 20-Seed Anchor Stability](../paper/figures/fig3_active_design_and_decoders.png)

---

## 3. Input-Prompt, Residual-Only, Dose, and Housekeeping-Masking Ablations

![Figure 4: Input Prompt and Housekeeping Masking Ablations](../paper/figures/fig4_prompt_and_masking_ablations.png)

### Table 2: All Four Scoring Modes Across Six Input-Prompt Configurations (`bfloat16`, `71` Active `Myeloid` + `CD4+ T` Conditions)
*`baseline_parse_1uM` is the single most favorable prompt formulation for `CellGemma-E4B` across all tested variants; its `+0.121` residual-only peak collapses to `+0.027` once model-centered across compounds.*

| Prompt / Input Configuration | 2-Step Logit | Matched Dec. (Uncentered) | **Stage 1+2 Residual-Only** | **Model-Centered (Drug-Specific)** | Top-20 `MT-*` (%) | Top-20 Ribosomal (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_parse_1uM`** (`Parse` MeanGlobal, 1 µM) | +0.009 | +0.017 | **+0.121** | **+0.027** | 16.1% | 7.6% |
| **`tahoe_matched`** (`Tahoe` MeanGlobal + `Tahoe` Dec, 1 µM) | +0.014 | -0.186 | +0.090 | +0.008 | 17.2% | 9.8% |
| **`sciplex_matched`** (`SciPlex` MeanGlobal + `SciPlex` Dec, 1 µM) | +0.012 | -0.215 | +0.098 | -0.006 | 16.6% | 8.8% |
| **`op3_fold_mean_global`** (Out-of-fold empirical `OP3` MeanGlobal) | +0.005 | +0.051 | +0.066 | +0.014 | 17.1% | 9.6% |
| **`clean_source_no_mt_rp`** (`MT-*`/`RP*` stripped from `Source:`) | +0.009 | +0.041 | +0.052 | -0.047 | **0.4%** | **1.5%** |
| **`high_dose_10uM`** (`Concentration: 10 uM` + `Tahoe` Dec) | +0.023 | -0.184 | +0.073 | +0.013 | 12.9% | 10.2% |
| *Reference: `Tanimoto k-NN` ($k = 64$) / Donor Ceiling* | — | **+0.347 / +0.510** | **+0.347 / +0.510** | **+0.347 / +0.510** | — | — |
