# Empirical Audit (v1 Preprint Package): Does `CellGemma-E4B` Transfer to Primary Human Blood Cells?

**Prepared for final scientific sign-off** | **Updated:** December 6, 2026  
**Model audited:** `google/cellgemma-e4b` (Google DeepMind, released Dec 1, 2026; Gemma 4 E4B, full unquantized `bfloat16`)  
**Benchmark:** Open Problems Single-Cell Perturbations (`OP3` / `GSE279945`) — primary human PBMCs across 3 healthy donors, 6 immune lineages, 146 LINCS-overlapping small molecules, 869 donor-matched drug conditions.  
**Compiled v1 Preprint PDF:** [`paper/preprint_v1.pdf`](../paper/preprint_v1.pdf) (`paper/preprint_v1.tex`)

---

## Summary of Fixes Applied from Scientific Review

Every statistical, framing, and ablation point from the first review has been executed and verified against the raw `.npz` / `.json` outputs:
1. **Corrected $p$-value reporting & multiplicity control:** Removed the $p < 0.0001$ summary overstatement. Designated **one pre-specified primary test** (matched-budget $k = 64$ random anchors: `Tanimoto k-NN` vs. `CellGemma Retrained Decoder`, $p = 2.19 \times 10^{-4}$ on active high-signal compounds [$n=52$]; $p = 1.30 \times 10^{-5}$ across all 6 lineages [$n=146$]) and applied **Holm–Bonferroni** FWER correction across the full 96-test secondary grid (reporting zero-shot `Parse` $p = 0.0125$, $p_{\text{Holm}} = 0.5625$ and `Tahoe` $p = 0.0317$, $p_{\text{Holm}} = 1.00$ on the 6-lineage diluted slice without overstatement).
2. **Foregrounded matched-budget comparison & flat scaling curve:** Both `Tanimoto k-NN` and `CellGemma Retrained Decoder` receive the exact same $k \in \{8, 16, 32, 64\}$ labeled primary-cell compounds. Chemistry climbs monotonically (`0.055 → 0.087 → 0.163 → 0.256` across 20 random seeds; `0.123 → 0.185 → 0.256 → 0.310` with chemical diversity; `0.347` on the primary reference fold draw), whereas `CellGemma` flatlines (`0.070 → 0.024 → 0.029 → 0.061`).
3. **Added mechanistic variance decomposition across all 869 conditions:** Confirmed across all 6 lineages that **`84.0%`** of `CellGemma`'s predicted LFC energy (`46.4%` of pure Stage-1 residual energy) is a single compound-invariant perturbation signature anti-correlated with true average drug responses (`r = -0.205` mean; `-0.086` in `Myeloid`, `-0.282` in `CD4+ T`), while the `16.0%` compound-specific remainder correlates with truth at only `r = +0.025` (top-50 DEGs) / `+0.009` (all 3,000 genes). Evaluated all **5 pretrained decoders** (`tahoe`, `sciplex`, `emeraldbay`, `l1000`, `parse`) both raw and model-mean-centered; all stay $\le 0.068$.
4. **20-seed active anchor design check (demoted from headline to secondary observation):** Across 20 random seeds $\times$ 5 folds ($100$ draws per $k$), log-det chemical diversity beats `19/20` random draws at $k = 16$ (`0.185` vs. `0.087 ± 0.052`) by avoiding degenerate random panels, **but does not survive per-compound paired $t$-testing (`p = 0.18`) or Holm correction**, whereas adding `CellGemma` priors (`active_chem_bio`) degrades chemical selection (`0.185 → 0.142`). Framed strictly as a secondary stability observation, not a headline method claim.
5. **Pre-empted prompting, baseline, dose, and `MT-*`/`RP*` objections with hard `bfloat16` ablations:** Ran 355 new unquantized `bfloat16` prompts across all 71 active `Myeloid` + `CD4+ T` conditions testing matched `Tahoe` and `SciPlex` `mean_delta_global` baselines, true out-of-fold empirical `OP3` `mean_delta_global`, `10 µM` concentration prompts, and `Source:` stripped of `MT-*`/`RP[SL]*` genes, plus pre-decoding output masking. None rescues transfer (`-0.215` to `+0.051` uncentered; `-0.047` to `+0.027` drug-specific).
6. **Cut the orphaned Conformal Prediction section completely.**

---

## 1. Calibration Scaling & Matched-Budget Primary Comparison

![Figure 1: Calibration Scaling and Empirical Donor Reproducibility](../paper/figures/fig1_scaling_and_ceiling.png)

### Table 1: Matched-Budget ($k = 64$ Random Primary-Cell Anchors) Comparison
*Metrics are aggregated per unique compound first ($n = 52$ unique active compounds in `Myeloid`/`CD4+ T`; $n = 146$ overall) so paired $t$-tests have zero pseudoreplication across cell types.*

| Method ($k = 64$ anchors or zero-shot) | All 3,000 $r$ | Top-50 DEG $r$ | % of Donor Ceiling | $\Delta r$ vs. `k-NN` | Paired $t$-test $p$ | $p_{\text{Holm}}$ (96 tests) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. High-Signal Slice (`Myeloid` + `CD4+ T`, Active Q4; Donor Ceiling = `0.510`, $n = 52$)** | | | | | | |
| **`Morgan Ridge` ($k = 64$)** | 0.250 | **0.351** | **69%** | +0.004 | `0.8337` | — |
| **`Tanimoto k-NN` ($k = 64$, Primary Ref.)** | **0.266** | **0.347** | **68%** | — | — | — |
| `CellGemma + Retrained Decoder` ($k = 64$)* | 0.017 | 0.074 | 14% | -0.274 | **`2.19e-4`** | **Primary Test** |
| `CellGemma L1000 Decoder` (Model-Centered) | 0.034 | 0.068 | 13% | -0.279 | `1.40e-5` | — |
| `CellGemma SciPlex Decoder` (Model-Centered) | 0.023 | 0.039 | 8% | -0.308 | `3.10e-6` | — |
| `CellGemma Parse Decoder` (Zero-Shot) | -0.000 | 0.039 | 8% | -0.309 | `2.53e-3` | — |
| `CellGemma Tahoe Decoder` (Model-Centered) | 0.027 | 0.038 | 7% | -0.309 | `2.45e-6` | — |
| `CellGemma EmeraldBay Decoder` (Model-Centered) | 0.017 | 0.025 | 5% | -0.323 | `4.00e-6` | — |
| `CellGemma 2-Step Logit Prior` (Zero-Shot) | 0.004 | 0.003 | 1% | -0.344 | `2.05e-6` | — |
| `CellGemma Tahoe Decoder` (Zero-Shot) | -0.057 | -0.151 | Inverted | -0.498 | `5.31e-5` | — |
| `CellGemma SciPlex Decoder` (Zero-Shot) | -0.065 | -0.165 | Inverted | -0.512 | `3.88e-5` | — |
| **B. Pooled Across All 6 PBMC Lineages (Donor Ceiling = `0.370`, $n = 146$)** | | | | | | |
| **`Tanimoto k-NN` ($k = 64$, Primary Ref.)** | **0.084** | **0.131** | **36%** | — | — | — |
| `Morgan Ridge` ($k = 64$) | 0.071 | 0.123 | 33% | -0.008 | `0.4355` | `1.0000` |
| `CellGemma Parse Decoder` (Zero-Shot) | 0.028 | 0.029 | 8% | -0.103 | `0.0125` | `0.5625` |
| `CellGemma Tahoe Decoder` (Zero-Shot) | 0.049 | 0.028 | 7% | -0.105 | `0.0317` | `1.0000` |
| `CellGemma + Cross-Tissue Subspace` ($k = 64$) | 0.009 | 0.027 | 7% | -0.105 | `1.00e-4` | `0.0063` |
| `CellGemma + Retrained Decoder` ($k = 64$)* | 0.001 | 0.016 | 4% | -0.116 | **`1.30e-5`** | **`< 0.001`** |
| `CellGemma 2-Step Logit Prior` (Zero-Shot) | 0.000 | 0.011 | 3% | -0.120 | `< 1e-5` | **`< 0.001`** |

*\*Pre-specified primary test: 95% bootstrap CI on $\Delta r$ is `[0.139, 0.408]` (Wilcoxon $p = 4.24 \times 10^{-4}$) on the high-signal active slice, and `[0.067, 0.166]` (Wilcoxon $p = 5.64 \times 10^{-5}$) across all 146 compounds. (Note: row-averaged active-slice means are `0.350` vs. `0.061`; compound-grouped paired means are `0.347` vs. `0.074` because 22 drugs are active in both `Myeloid` and `CD4+ T`.)*

---

## 2. Mechanistic Variance Decomposition & All-Decoder Check

![Figure 2: Variance Decomposition](../paper/figures/fig2_variance_decomposition.png)

![Figure 3: Pretrained Decoders and 20-Seed Anchor Stability](../paper/figures/fig3_active_design_and_decoders.png)

---

## 3. Input-Prompt, Mean-Global Baseline, Dose, and Housekeeping-Masking Ablations

![Figure 4: Input Prompt and Housekeeping Masking Ablations](../paper/figures/fig4_prompt_and_masking_ablations.png)

### Table 2: Six Input-Prompt / Preprocessing Configurations (`bfloat16`, `71` Active `Myeloid` + `CD4+ T` Conditions)
*(Note: `CellGemma` does not take a text cell-type name; it conditions strictly on the ranked `Source:` control transcriptome and `Mean Global prediction:`.)*

| Prompt / Input Configuration | 2-Step Logit (Top-50) | Matched Decoder Uncentered (Top-50) | Drug-Specific Signal (Model-Centered Top-50) | Top-20 Emitted `MT-*` (%) | Top-20 Emitted Ribosomal (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline_parse_1uM`** (`Parse` MeanGlobal, 1 µM) | +0.009 | +0.017 | +0.027 | 16.1% | 7.6% |
| **`tahoe_matched`** (`Tahoe` MeanGlobal + `Tahoe` Dec, 1 µM) | +0.014 | **-0.186** | +0.008 | 17.2% | 9.8% |
| **`sciplex_matched`** (`SciPlex` MeanGlobal + `SciPlex` Dec, 1 µM) | +0.012 | **-0.215** | -0.006 | 16.6% | 8.8% |
| **`op3_fold_mean_global`** (Out-of-fold empirical `OP3` MeanGlobal) | +0.005 | +0.051 | +0.014 | 17.1% | 9.6% |
| **`clean_source_no_mt_rp`** (`MT-*`/`RP*` stripped from `Source:`) | +0.009 | +0.041 | **-0.047** | **0.4%** | **1.5%** |
| **`high_dose_10uM`** (`Concentration: 10 uM` + `Tahoe` Dec) | +0.023 | **-0.184** | +0.013 | 12.9% | 10.2% |

### Table 3: Pre-Decoding & Pre-Scoring Housekeeping Masking (`Myeloid` Case Studies)
*Stripping all `MT-*` and `RP[SL]*` tokens before rank-curve decoding and scoring leaves `Retrained Decoder` at `0.055` (`Centered Tahoe`: `0.038`) vs. `0.344` for `Tanimoto k-NN`, and leaves the acute cytokine hallucination on `Belinostat` intact:*

| Drug (Class) | Real `OP3` Primary `Myeloid` Top DEGs (Non-HK) | `CellGemma` Raw `bfloat16` Top Tokens | `CellGemma` After `MT-*`/`RP*` Mask |
| :--- | :--- | :--- | :--- |
| **Belinostat** (HDACi) | `-ATF5 -LST1 -CXCL10 -C1QA -IFI27 -IFITM3 +CYP1B1 -ISG15` | `+IL1B -LYZ +CXCL8 -TMSB10 +CXCL1 -MT-CO3 +CXCL3 -MT-ATP6 +CXCL2 -MT-ND2` | `+IL1B -LYZ +CXCL8 -TMSB10 +CXCL1 +CXCL3 +CXCL2 +CXCL5 +IL1RN +TFPI2` |
| **Vorinostat** (HDACi) | `-FBP1 -FCN1 -LST1 -MRC1 -FCER1G -ATF5 -IGSF6 -IFI27` | `+HLA-DRB5 -MT-CO3 +CHI3L1 -MT-CYB +MMP9 -MT-ND3 +CTSL -MT-ND2 +C1QB -MT-ATP6` | `+HLA-DRB5 +CHI3L1 +MMP9 +CTSL +C1QB +C1QA -LYZ +LGMN +MS4A7 +IFI30` |
| **Dabrafenib** (BRAFi) | `-APOC1 +CCL2 +VAMP5 +GBP5 -CCL3 +CXCL10 -OLR1 -CCL4` | `+IFI30 -C15ORF48 +GAS7 -TXN +ARHGAP10 -FTH1 +UBASH3B -MT-ND3 +CHD9 -S100A11` | `+IFI30 -C15ORF48 +GAS7 -TXN +ARHGAP10 -FTH1 +UBASH3B +CHD9 -S100A11 +CMKLR1` |
| **Trametinib** (MEKi) | `+APOBEC3A +IFIT2 -SPP1 -CCL2 +CXCL11 +CXCL10 +ISG15 +TNFSF10` | `+IFI30 -MT-ATP6 +PDE4B -MT-ND3 +IFITM3 -C15ORF48 +MPP1 -MT-CYB +SERPING1 -MT-CO3` | `+IFI30 +PDE4B +IFITM3 -C15ORF48 +MPP1 +SERPING1 +APOL3 +CSF2RB -MRC1 +CD68` |
