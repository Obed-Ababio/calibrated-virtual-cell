# Research Plan (v2 — Reviewer-Hardened): Cross-Tissue Calibration & Biological Noise Ceilings for Virtual-Cell Foundation Models

**Dual-Outcome Venue Strategy:**
* **If `CellGemma` + `CrossTissueSubspaceCalibrator` lifts $k \in \{8, 16\}$ primary-tissue accuracy from `~0.07` toward the `0.51` human donor ceiling:** Target **NeurIPS 2027 Main Track** (*Cross-Tissue Subspace Calibration: Adapting Cancer-Line Virtual-Cell Priors to Primary Human Tissues*).
* **If `CellGemma` stays near `~0.07` despite 100% training-compound overlap (`L1000`):** Target **NeurIPS 2027 Datasets & Benchmarks Track** (*Against the Biological Noise Ceiling: Auditing Virtual-Cell Transfer, Baseline Artifacts, and Apparent Activity Cliffs in Primary Human Screens*).

---

## 1. Ground-Truth Findings Established in Phase 1 (`OP3` / `GSE279945`)

Before running `CellGemma`, we audited 146 compounds across 6 primary human immune cell types and 3 healthy human donors ([summary_op3_noise_and_cliff_audit.json](file:///Users/obedababio/src/research/calibrated-virtual-cell/results/summary_op3_noise_and_cliff_audit.json)):

1. **Positive-Control Baseline Artifact Resolved:** `OP3` labels both inert `Dimethyl Sulfoxide` (288 wells) and potent cancer drugs `Belinostat` (225 wells) + `Dabrafenib` (288 wells) with `control=True`. Subtracting `control=True` instead of `Dimethyl Sulfoxide`-only injects a synthetic shared signature that inflates dumb mean-shift baselines to `~0.35`. Under **clean `Dimethyl Sulfoxide`-only subtraction**, chemical `k-NN` and Ridge drop to **`0.02–0.07`** at $k \in \{8, 16\}$.
2. **True Biological Donor Noise Ceiling (`Donor 1+2` predicting `Donor 3`):**
   * **Overall (6 cell types, all compounds):** `0.242` (all genes) / `0.370` (top-50 DEGs).
   * **Low-count lineages (`CD8+ T`: `0.057`, `Tregs`: `0.111`) & sub-threshold drugs (`Q1–Q3`: `~0.20`):** Dominated by measurement noise.
   * **Abundant primary lineages (`Myeloid`: `0.442` all / `0.529` top-50; `CD4+ T`: `0.333` all / `0.491` top-50) & active `Q4` compounds (`0.510` top-50):** Strong, reproducible primary human biology (`0.81–0.86` Spearman-Brown 3-donor oracle ceiling).
3. **Apparent "Transcriptional Cliffs" in Diverse Screens Are Noise:** Only 1 pair in `OP3` exceeds `0.65` Morgan Tanimoto similarity (`5` pairs $\ge 0.50$), and **0 pairs** at $\ge 0.50$ reproduce as divergent cliffs across independent human donors.
4. **100% `L1000` Compound Overlap:** `147/147` compounds in `OP3` carry `LINCS` IDs (`96.6%` Broad `BRD` IDs). Thus `OP3` cleanly isolates **cross-tissue transfer** (*known chemical mechanisms learned in immortalized cancer cell lines $\rightarrow$ unseen primary human donor immune lineages*).

---

## 2. Clean Mathematical Setup for the RTX 3080 Ti Experiment

```mermaid
flowchart LR
    A["CellGemma-E4B (Trained on Cancer Lines: L1000 / Tahoe / SciPlex)"] --> B["Deterministic 2-Step +/- Gene-Token Logit Prior p(m)"]
    B --> C["SVD Latent Drug-Mechanism Coordinates u(m) in R^r"]
    D["k in {8, 16, 32, 64} Calibration Drugs in Primary Human Tissue"] --> E["Reduced-Rank Cross-Tissue Readout W_tissue in R^(r x G)"]
    C --> E
    E --> F["Primary-Tissue LFC Predictions + Valid Jackknife+ Intervals"]
```

1. **Why Pure Chemistry Needs $k = 64$ Drugs on `OP3` ([summary_op3_clean_cpu_baselines.json](file:///Users/obedababio/src/research/calibrated-virtual-cell/results/summary_op3_clean_cpu_baselines.json)):**
   * Different kinase or HDAC inhibitors (`Trametinib`, `Selumetinib`, `PD-0325901`) have low Morgan Tanimoto similarity, so chemical `k-NN` scores **`-0.013`** at $k = 8$ and **`0.076`** at $k = 16$ on active `Q4` Myeloid/`CD4+ T` responses, only climbing to **`0.350`** once $k = 64$ drugs are tested.
2. **What `CrossTissueSubspaceCalibrator` Tests:**
   * Even if zero-shot `CellGemma` predicts epithelial cell-cycle genes learned in cancer lines rather than primary myeloid inflammatory programs, drugs sharing a biological mechanism (`MEK`, `PI3K`, `HDAC`, `Proteasome`) should cluster in `CellGemma`'s latent perturbation subspace $u(m) \in \mathbb{R}^r$.
   * Fitting a Ridge-regularized reduced-rank readout $\hat{W}_{\text{tissue}} \in \mathbb{R}^{r \times G}$ on $k \in \{8, 16\}$ calibration drugs rotates cancer-line mechanism representations into primary human tissue space.
3. **Strictly Valid Distribution-Free Uncertainty ([trust_region.py](file:///Users/obedababio/src/research/calibrated-virtual-cell/src/conformal/trust_region.py)):**
   * Replaces heuristic LOO scaling with exact **Split Conformal** (matched scale function, explicit guard when $\lceil(n_{\text{cal}}+1)(1-\alpha)\rceil > n_{\text{cal}}$) and **Barber et al. (2021) Jackknife+** (achieving **`90.8%` empirical coverage** at $k = 16, \alpha = 0.10$ across `OP3` folds).
4. **Statistical Unit Hygiene:**
   * All hypothesis tests in [04_evaluate_calm_cell.py](file:///Users/obedababio/src/research/calibrated-virtual-cell/scripts/04_evaluate_calm_cell.py) aggregate across cell types *first* so **independent compounds ($n = 146$)** are the unit of paired $t$-tests.
