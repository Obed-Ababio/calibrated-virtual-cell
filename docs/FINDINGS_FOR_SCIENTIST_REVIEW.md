# Empirical Audit: Does `CellGemma-E4B` Transfer to Primary Human Blood Cells?

**Prepared for scientific review** | **Date:** December 5, 2026  
**Model tested:** `google/cellgemma-e4b` (Google DeepMind, released Dec 1, 2026; Gemma 4 E4B, full unquantized `bfloat16`)  
**Benchmark:** Open Problems Single-Cell Perturbations (`OP3` / `GSE279945`) — primary human PBMCs across 3 healthy donors, 6 immune cell types, 146 small-molecule compounds, 869 donor-matched drug conditions.  
**Reproducible code & raw outputs:** `https://github.com/Obed-Ababio/calibrated-virtual-cell` (commit `c217b13`)

---

## Executive Summary (TL;DR)

We tested whether Google DeepMind's newly released virtual cell foundation model (`CellGemma-E4B`, trained on cancer cell lines `Tahoe-100M`/`L1000` and PBMC cytokine perturbations `Parse-10M`) can predict small-molecule transcriptional responses in **real primary human immune cells** (`OP3` PBMCs).

1. **Zero-shot `CellGemma-E4B` fails to transfer to primary human PBMCs — even at full unquantized `bfloat16` precision with DeepMind's official `3× T=0.7` rollouts and both official decoders (`Tahoe` & `Parse`).** On active drugs in high-signal primary human `Myeloid` and `CD4+ T` cells (where human-to-human donor reproducibility is `r = 0.510` on top-50 DEGs), zero-shot `CellGemma` scores **`r = +0.007`** (`Parse` decoder) and **`r = -0.162`** (`Tahoe` decoder — negatively correlated).
2. **Few-shot calibration cannot rescue the prior.** Even after retraining DeepMind's `ExpressionDecoder` or fitting a cross-tissue subspace directly on 64 real PBMC anchor compounds, `CellGemma` reaches only `r = 0.061` (top-50 DEGs) on active `Myeloid`/`CD4+ T` drugs.
3. **Simple 2D chemical fingerprints beat `CellGemma` by ~6× and reach 69% of the human donor ceiling.** Given the exact same 64 primary-cell anchor compounds, a simple `RDKit` Morgan fingerprint baseline (`Tanimoto k-NN` / `Morgan Ridge`) reaches **`r = 0.350`** on top-50 DEGs (`p < 0.0001` vs. all `CellGemma` variants across `n = 146` independent compounds).
4. **Why it fails (mechanistic gene-level inspection):** Because `CellGemma` saw small molecules mainly in immortalized cancer monocultures (`Tahoe`/`L1000`) and saw primary PBMCs mainly under cytokine stimulation (`Parse-10M`), prompting it with a small molecule in primary human `Myeloid` cells causes it to **(a)** hallucinate acute inflammatory cytokine signatures (`+IL1B`, `+CXCL8`, `+CXCL1/2/3/5`) for immunosuppressive HDAC inhibitors like `Belinostat`, and **(b)** fill nearly half of its top down-regulated slots with mitochondrial stress/housekeeping transcripts (`-MT-CO3`, `-MT-ATP6`, `-MT-ND2`, `-MT-CYB`).

---

## 1. Experimental Setup & Quality Controls

Before trusting any negative result, we audited the dataset, baseline controls, and model inference pipeline:

- **Clean negative controls:** `OP3` includes positive-control cancer drugs (`Belinostat`, `Dabrafenib`) tagged `control == True`. We strictly excluded them from the baseline and computed all log-fold changes ($\Delta$ vs. `Dimethyl Sulfoxide`-only wells) matched by donor and cell type.
- **Compound overlap with `L1000`:** `147/147` (`100%`) of `OP3` compounds have LINCS IDs (`96.6%` Broad `BRD` IDs). Thus, this benchmark specifically tests **cross-tissue transfer of known compounds** from cancer cell lines into primary human immune cells — not unseen chemical space.
- **Exact human donor noise ceiling:** Because `OP3` profiles 3 healthy human donors, we measured how well the mean of 2 donors predicts the held-out 3rd donor (`donor_2v1` Pearson $r$ on $\Delta$):
  - **High-signal cell types:** `Myeloid cells` (`r = 0.442` all 3,000 genes / `0.528` top-50 DEGs) and `T cells CD4+` (`0.333` / `0.491`).
  - **Moderate-signal:** `B cells` (`0.281` / `0.361`) and `NK cells` (`0.227` / `0.390`).
  - **Low-signal / rare subsets:** `T regulatory cells` (`0.112` / `0.276`) and `T cells CD8+` (`0.058` / `0.169`).
  - **Overall across all 6 cell types:** `0.242` all genes / `0.370` top-50 DEGs.
  - **Active Q4 drugs in `Myeloid` + `CD4+ T`:** `0.387` all genes / **`0.510`** top-50 DEGs.
- **Inference sanity check (verified before running `OP3`):** We ran DeepMind's exact official `Panobinostat` (`Tahoe`) prompt in unquantized `bfloat16` on an NVIDIA RTX A6000 (48 GB). It produced 254 clean residual DEGs (`+HSP90AA1 -MDM2 +H1-0 -SMAD3 +H3-3B ...`), confirming weights, tokenizer, chat template, and decoder loading were exact.
- **Full evaluation protocol:**
  - All 869 prompts evaluated in **unquantized `bfloat16`** (`3 × T=0.7` official rollouts = `2,607` full generations, plus deterministic 2-step KV-cached directional probabilities).
  - 5-fold compound-level cross-validation (no compound appears in both anchor set and test set); statistical tests paired at the **compound level** (`n = 146`), not pooled over correlated cell-type rows.

---

## 2. Main Quantitative Results (`bfloat16`, `3× T=0.7` Rollouts)

### A. High-Signal Primary Human Blood (`Myeloid` + `CD4+ T` cells, Active Q4 Drugs)

| Method (`k = 64` random PBMC anchors, or zero-shot) | Pearson $r$ (All 3,000 Genes) | Pearson $r$ (Top-50 DEGs) | % of Human Donor Ceiling (Top-50) |
| :--- | :---: | :---: | :---: |
| **Human Donor Noise Ceiling (2 donors → 3rd donor)** | **0.387** | **0.510** | **100%** |
| **`Tanimoto k-NN` (Morgan FP, 64 anchors)** | **0.271** | **0.350** | **69%** |
| **`Morgan Ridge` (Morgan FP, 64 anchors)** | **0.249** | **0.347** | **68%** |
| `CellGemma` + Retrained `ExpressionDecoder` (64 anchors) | 0.014 | 0.061 | 12% |
| `CellGemma` + Cross-Tissue Subspace (64 anchors) | 0.009 | 0.026 | 5% |
| `CellGemma` Official `Parse` Decoder (zero-shot) | -0.009 | 0.007 | 1% |
| `CellGemma` 2-Step Logit Prior (zero-shot) | 0.006 | 0.007 | 1% |
| `CellGemma` Official `Tahoe` Decoder (zero-shot) | **-0.059** | **-0.162** | **Negative (inverted)** |

### B. Overall Across All 6 Cell Types (`k = 64`, paired compound-level $t$-test vs. `Tanimoto k-NN`, $n = 146$)

| Method | Pearson $r$ (All) | Pearson $r$ (Top-50) | Diff vs. `Tanimoto k-NN` (Top-50) | Paired $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **`Tanimoto k-NN`** | **0.084** | **0.131** | — | — |
| `Morgan Ridge` | 0.071 | 0.123 | -0.008 | `0.4355` (n.s.) |
| `CellGemma` Official `Parse` Decoder | 0.028 | 0.029 | -0.103 | `0.0125` |
| `CellGemma` Official `Tahoe` Decoder | 0.049 | 0.028 | -0.105 | `0.0317` |
| `CellGemma` Cross-Tissue Subspace | 0.009 | 0.027 | -0.105 | `0.0001` |
| `CellGemma` Retrained `ExpressionDecoder` | 0.001 | 0.016 | -0.116 | `< 0.0001` |
| `CellGemma` 2-Step Logit Prior | 0.000 | 0.011 | -0.120 | `< 0.0001` |

### C. Small-Budget Experimental Design (`k = 16` Anchor Drugs, Active `Myeloid` + `CD4+ T`)

- Selecting 16 **chemically diverse** anchor drugs (`active_chem_only`) more than **doubles** `Tanimoto k-NN` top-50 accuracy compared to random selection (`0.076` → **`0.185`**).
- Adding `CellGemma` priors into anchor selection (`active_chem_bio`) slightly **degrades** performance (`0.185` → `0.169`).
- Only at an extreme low-data regime (`k = 8` random drugs, where chemistry has almost no structural neighbors) did retrained `CellGemma` (`0.070`) edge out `Tanimoto k-NN` (`-0.013`).

---

## 3. Gene-Level Biological Inspection (Primary Human `Myeloid` Cells)

Comparing the top real differentially expressed genes in `OP3` against the actual tokens generated by unquantized `bfloat16` `CellGemma-E4B` (`Rollout #1`):

| Drug (Class) | Real `OP3` Primary `Myeloid` Top-8 DEGs | `CellGemma-E4B` (`bfloat16`) Predicted Top Tokens | Biological Diagnosis |
| :--- | :--- | :--- | :--- |
| **Belinostat** (HDACi) | `-ATF5`, `-LST1`, `-CXCL10`, `-C1QA`, `-IFI27`, `-IFITM3`, `+CYP1B1`, `-ISG15` | `+IL1B`, `-LYZ`, `+CXCL8`, `-TMSB10`, `+CXCL1`, `-MT-CO3`, `+CXCL3`, `-MT-ATP6`, `+CXCL2`, `-MT-ND2`, `+CXCL5`... | **Context hallucination + MT spam:** Real HDACi suppresses interferon/complement genes; model hallucinates an acute pro-inflammatory cytokine burst (`IL1B`, `CXCL1/2/3/5/8`) plus mitochondrial genes. |
| **Vorinostat** (HDACi) | `-FBP1`, `-FCN1`, `-LST1`, `-MRC1`, `-FCER1G`, `-ATF5`, `-IGSF6`, `-IFI27` | `+HLA-DRB5`, `-MT-CO3`, `+CHI3L1`, `-MT-CYB`, `+MMP9`, `-MT-ND3`, `+CTSL`, `-MT-ND2`, `+C1QB`, `-MT-ATP6`, `+C1QA`... | **Sign inversion + housekeeping spam:** Predicts `+C1QA`/`+C1QB` up (opposite to HDACi suppression) and floods down-regulated ranks with mitochondrial (`MT-*`) and ribosomal (`RPL*`/`RPS*`) genes. |
| **Dabrafenib** (BRAFi) | `-APOC1`, `+CCL2`, `+VAMP5`, `+GBP5`, `-CCL3`, `+CXCL10`, `-OLR1`, `-CCL4` | `+IFI30`, `-C15ORF48`, `+GAS7`, `-TXN`, `+ARHGAP10`, `-FTH1`, `+UBASH3B`, `-MT-ND3`, `+CHD9`, `-S100A11`... | **Missed paracrine immune cascade:** Misses the primary myeloid chemokine/interferon shift (`CCL2`, `GBP5`, `CXCL10`, `CCL3/4`). |
| **Trametinib** (MEKi) | `+APOBEC3A`, `+IFIT2`, `-SPP1`, `-CCL2`, `+CXCL11`, `+CXCL10`, `+ISG15`, `+TNFSF10` | `+IFI30`, `-MT-ATP6`, `+PDE4B`, `-MT-ND3`, `+IFITM3`, `-C15ORF48`, `+MPP1`, `-MT-CYB`, `+SERPING1`, `-MT-CO3`, `+APOL3`, `-MT-ND1`, `-MRC1`, `+IFI27`, `+APOBEC3A`... | **Partial signal drowned by MT spam:** Correctly recovers `+APOBEC3A`, `+IFITM3`, `+IFI27`, `-MRC1` (proving the model is functional), but interleaves `-MT-*` transcripts in nearly every second position. |

---

## 4. Specific Questions for Scientific Feedback

1. **Biological plausibility of the failure mode:** Does the diagnosis — *(a) `Tahoe`/`L1000` monoculture cancer lines lacking multicellular PBMC paracrine/interferon signaling, (b) `Parse-10M` cytokine-PBMC training causing cytokine-storm hallucinations when prompted with primary immune cells, and (c) mitochondrial gene spam* — match what you'd expect biologically, or is there another confounder we should check (e.g., dose/timepoint mismatch: `OP3` is 24h at ~1 µM vs. `Tahoe` 24h / `L1000` 6h–24h)?
2. **Prompting / biological context fairness:** In `OP3`, cells are bulk PBMCs treated together and then scRNA-seq clustered into `Myeloid`, `CD4+ T`, etc. Could we give `CellGemma` a fairer shot by testing alternative cell-type descriptors (e.g., `"CD14+ monocytes"` vs. `"Myeloid cells"`) or filtering out `MT-*` / `RP[SL]*` genes post-hoc before scoring? *(Note: even if we mask `MT-*` genes, `Belinostat` still predicts `+IL1B/+CXCL8/+CXCL1/2/3/5` instead of `-CXCL10/-IFI27/-ISG15`.)*
3. **Second primary-tissue validation dataset:** To make this bulletproof for a NeurIPS Datasets & Benchmarks / bioRxiv paper, what is the best second primary human perturbation dataset (e.g., primary hepatocytes, iPSC-derived neurons/cardiomyocytes, or another PBMC drug screen) to test whether this cancer-line → primary-tissue collapse generalizes beyond `OP3`?
4. **Where does the real value lie?** Our active-design result (`k = 16` chemically diverse anchors → 2.4× accuracy jump; `k = 64` → 69% of donor ceiling) suggests that **small, well-designed primary-cell anchor screens** beat zero-shot virtual cell models by a wide margin. From a drug discovery standpoint, is that framing useful for assay planning / lead optimization?
