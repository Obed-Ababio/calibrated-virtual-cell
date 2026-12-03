# Research Plan: Few-Shot Chemical-Series Calibration for Virtual-Cell Foundation Models

**Working Title:** *Crossing Transcriptional Cliffs: Few-Shot Chemical-Series Calibration and Conformal Risk Control for Virtual-Cell Foundation Models*  
**Target Venues:** **NeurIPS 2027 Main Track** (Submission ~May 2027 — primary target) + **ICML 2027 Workshop on ML for Life Sciences / Virtual Cells** (Submission ~March 2027 — early citable preprint for customers & investors)  
**Dual Purpose:** Top-tier ML conference paper **and** direct proof-of-concept for the *"Test 20 molecules in primary human cells → Predict 5,000 virtual designs safely"* business model.

> [!IMPORTANT]
> **Action Item Before December 31, 2026:** If either cofounder does not have an active `.edu` email address, register your OpenReview accounts immediately. OpenReview requires manual moderation for non-institutional emails, and ICML 2027 closes new account registration on **December 31, 2026 (AoE)** ahead of the January 14 abstract deadline.

---

## 1. Plain-English Summary: Why Reviewers Will Accept This (and Reject Naive Ideas)

If you submit a paper saying *"We fine-tuned `google/cellgemma-e4b` with LoRA on 20 molecules and improved correlation,"* **NeurIPS and ICML reviewers will reject it immediately** as routine engineering with zero algorithmic novelty. Worse, recent 2025–2026 ICLR/NeurIPS papers (*PertEval-scFM*, *LGR*) showed that on brand-new drug families ("scaffold splits"), giant single-cell foundation models often lose to simple nearest-neighbor chemical lookup or basic MLPs.

Our paper solves **why** both foundation models and nearest-neighbor lookup fail on new drug families—and introduces a mathematically principled way to combine them using a tiny calibration batch ($k \in \{8, 16, 24\}$ lab-tested molecules):

1. **Why zero-shot foundation models (`CellGemma`, `STATE`) fail:** A 1D SMILES chemical string inside a text prompt cannot tell an LLM how a brand-new molecular scaffold binds a protein pocket in a primary human liver or immune cell it never saw during training.
2. **Why nearest-neighbor lookup (`LGR`) fails ("Transcriptional Cliffs"):** Simple chemical similarity assumes *"similar molecule $\rightarrow$ similar cell reaction."* In real drug discovery, swapping one tiny atom group (e.g., $-\text{CH}_3 \rightarrow -\text{CF}_3$) on the same scaffold can suddenly trigger massive liver stress or kill target binding. We call these **Transcriptional Cliffs** (the gene-expression version of medicinal chemistry's *activity cliffs*). Nearest-neighbor averaging blurs right across cliffs—falsely declaring toxic molecules "safe."
3. **Why naive fine-tuning on 20 molecules fails:** Fitting 20,000 genes on $k = 20$ noisy lab samples ($n \ll d$) memorizes lab noise and destroys the foundation model's biological knowledge.

### Our Core Method (`CALM-Cell`: Calibrated Active Local Modulation)

```mermaid
flowchart LR
    A["Candidate Virtual Library (e.g. 2,000 Analogs in New Scaffold)"] --> B["1. Active Anchor Design (Select k=16 Most Informative Molecules)"]
    B --> C["Wet-Lab / Public Dataset Readout in Primary Human Cells"]
    C --> D["2. Pairwise Delta-SAR Adapter over CellGemma Latent Gene Space"]
    E["Frozen Virtual-Cell Backbone (CellGemma-E4B / STATE)"] --> D
    D --> F["3. Similarity-Weighted Cross-Conformal Risk Control"]
    F --> G["Calibrated Predictions + Explicit Abstention on Out-of-Trust Analogs"]
```

Instead of predicting a virtual molecule $m^*$ from scratch, **`CALM-Cell`** introduces three coupled contributions:

1. **Pairwise Chemical-Delta Adaptation in Foundation Gene-Token Space:**
   * In `google/cellgemma-e4b`, ~20,000 human protein-coding genes are **single tokens**. Standard CellGemma samples discrete `+GENE`/`-GENE` text tokens at `temperature=0.7` and feeds them into an MLP (`ExpressionDecoder`), throwing away continuous logit geometry and adding sampling noise.
   * We tap `CellGemma`'s pre-sampling continuous gene-token hidden representations to extract a low-rank **biological pathway subspace** $U \in \mathbb{R}^{G \times r}$, apply **Diagonal Empirical-Bayes Prior Gating** (automatically translating token log-odds into assay LFC units and shrinking misaligned zero-shot pathways toward zero), and fit a **Group-Sparse Multi-Task ElasticNet Operator** across all $\binom{k}{2}$ pairs of the $k$ calibration molecules: learning which sparse R-group substructures $\Delta(m_i \rightarrow m_j)$ drive sharp pathway shifts ($\Delta y_{ij} = y_j - y_i$). While L2 kernels/$k$-NN dilute sparse substituent cliffs across thousands of bystander fingerprint bits, projecting outputs onto `CellGemma`'s $r$-dimensional biological subspace reduces cliff recovery sample complexity to $O(s \log D_{\text{chem}})$—allowing $k = 16$ real molecules ($120$ undirected pairs) to isolate 2-bit R-group toxicity cliffs across 20,000 genes.
2. **Batch Active Anchor Selection (Optimal Experimental Design):**
   * Given an unscreened series of $N$ virtual analogs, which $k = 16$ should a lab test first? Selecting purely by chemical diversity wastes budget on inactive regions. We formulate a **log-determinant (DPP / Fisher-information) batch selector** on a joint kernel combining 3D/2D chemical edit diversity with the foundation model's prior predictive epistemic variance.
3. **Conformal Safety Trust Regions (Finite-Sample Guarantee):**
   * Drug hunters need to know *when the AI doesn't know*. Using chemical-distance-weighted cross-conformal prediction over the $k$ calibration anchors, `CALM-Cell` outputs **provable finite-sample error bounds** on organ-stress / toxicity gene signatures—explicitly abstaining on virtual analogs too far from the calibrated scaffold manifold while guaranteeing false-safe rates $\le \alpha$ inside the trust region.

---

## 2. Zero-Leakage Public Dataset Strategy

> [!WARNING]
> **Critical Data-Contamination Trap Avoided:** The public `google/cellgemma-e4b` checkpoint was already fine-tuned on `tahoe`, `l1000`, `emeraldbay`, and `sciplex`. Claiming "few-shot calibration on unseen scaffolds" using random splits of those four datasets would constitute **training-to-test leakage** and trigger an instant NeurIPS desk/review rejection.

We evaluate primarily on **three public datasets completely absent from `CellGemma`'s 10 fine-tuning datasets**, plus CellGemma's official held-out splits for reference:

| Tier | Dataset & Direct Source | Biological System & Scale | Why It Proves Both the Paper & the Startup |
| :--- | :--- | :--- | :--- |
| **Primary Benchmark 1 (100% Unseen by CellGemma)** | **`ginkgo-datapoints/GDPx2`** (Hugging Face Parquet files) | **Primary human fibroblasts, smooth muscle cells, and skeletal myoblasts**; 1,280 compounds (`LOPAC 1280`), multi-dose **DRUG-seq** (`differential_expression.parquet`, `dose_response.parquet`). | Zero contamination in `cellgemma-e4b`; tests **non-cancer primary human cells** on **DRUG-seq** (the exact low-cost 384-well assay your startup will run). |
| **Primary Benchmark 2 (100% Unseen by CellGemma)** | **`OP3` / `GSE279945`** (Open Problems Single-Cell Perturbations) | **Primary human multi-donor PBMCs** (>300,000 single cells across T, B, NK, and Myeloid lineages); **144 small molecules** + controls. | Tests true single-cell resolution, multi-lineage transfer, and donor-to-donor biological noise completely outside `cellgemma-e4b` training. |
| **Primary Benchmark 3 (Human Organ Toxicity)** | **Open-TGGATEs Primary Human Hepatocytes + DILIrank** | **Primary human hepatocytes (liver)** across ~170 drugs at multiple doses/timepoints paired with **FDA human clinical liver-toxicity (DILI) labels**. | Directly tests the startup's #1 value proposition: using $k$ calibrated compounds to flag human liver-toxicity signatures with conformal false-safe guarantees. |
| **Secondary Reference** | **`SciPlex-3` & `Tahoe` Official CellGemma Held-Out Splits** | Cancer cell lines (`A549`, `MCF7`, `K562`, `Tahoe-50`) restricted *strictly* to perturbations held out in `google/cellgemma-e4b`'s evaluation splits. | Allows direct head-to-head comparison against published numbers in the DeepMind CellGemma paper. |

---

## 3. Experimental Protocol, Baselines & Metrics

### Strict Chemical-Series Split Protocol
1. Group compounds in each dataset into **chemical scaffold / SAR families** via Bemis-Murcko scaffolds + Butina clustering on Morgan fingerprints (radius 2, Tanimoto threshold $\tau = 0.45$) and target/MoA families where structural clusters have size $\ge 25$.
2. Hold out entire chemical clusters for testing. Within each held-out cluster $S$:
   * Select $k \in \{4, 8, 16, 24\}$ **calibration anchors** (via Random, Chemical MaxMin, or `CALM-Cell` Active Design).
   * Predict full continuous log-fold change ($\text{LFC}$) vectors and pathway toxicity scores on the remaining $|S| - k$ **query analogs**.
3. Explicitly isolate a **Transcriptional Cliff Subset**: pairs $(m_i, m_j) \in S$ with high structural similarity ($\text{Tanimoto} \ge 0.65$) but low transcriptional correlation ($r(\text{LFC}_i, \text{LFC}_j) < 0.20$ or opposite toxicity sign).

### Baselines You Must Beat
To satisfy skeptical 2027 reviewers, compare against **all four paradigm classes**:
1. **Zero-Shot Virtual-Cell Foundation Models:** Vanilla `google/cellgemma-e4b` (using nearest pretrained `ExpressionDecoder` vs. control-calibrated mean-shift), plus `scGPT` / `ChemCPA` zero-shot.
2. **Retrieval & Simple Baselines (Reviewer-Favorite Skeptic Baselines):** Dataset population mean-shift; Anchor-set mean-shift; **Tanimoto $k$-NN / Kernel Regression (`LGR`-style retrieval)**; **Pseudobulk Ridge / MLP** trained from scratch on Morgan/RDKit descriptors + 3D conformer features (`Uni-Mol` / `ChemBERTa`).
3. **Standard Few-Shot Fine-Tuning on `CellGemma`:** Stage-2-only custom `ExpressionDecoder` MLP trained on the $k$ anchors (DeepMind's recommended custom-data recipe!); `CellGemma` Stage-1 LoRA + Stage-2 `ExpressionDecoder`; In-context text-prompt concatenation of top-DE anchor genes.
4. **Backbone Scaling Ablation (Proving the Startup Thesis!):** Run `CALM-Cell` across progressively stronger cellular priors: **(a) No Bio Prior (PCA on controls)** $\rightarrow$ **(b) Older scFM (`scGPT`)** $\rightarrow$ **(c) `CellGemma-E4B`**. Showing that better base models strictly steepen the $k$-shot calibration curve directly proves your company gets stronger with every future foundation model release.

### Evaluation Metrics
* **Global & Residual Accuracy:** Pearson $\Delta$ correlation on all genes and top-50 true DEGs *after subtracting dataset mean-shift* (matching CellGemma's residual benchmark).
* **Transcriptional Cliff Recovery:** Directional accuracy and AUROC on cliff pairs where nearest-neighbor fingerprint retrieval fails.
* **Mechanism & Toxicity Fidelity:** Pathway enrichment concordance (GSEA / Hallmark ER-stress, apoptosis, mitochondrial toxicity, DILI signatures) + **Empirical False-Safe Rate vs. Coverage** under conformal abstention at target levels $\alpha \in \{0.05, 0.10, 0.15\}$.

---

## 4. Execution Roadmap (Starting Today — Dec 2026 to May 2027)

> [!TIP]
> **Built-In Startup Kill Gate at Week 4:** By early January 2027—having spent **under \$300** in GPU compute—Phase 2 will tell you definitively whether $k=16$ anchor calibration on `CellGemma` beats simple chemical nearest-neighbor lookup on primary human cells (`GDPx2`). If it wins clearly, you have both your NeurIPS core table and technical proof to raise pre-seed capital.

* **Phase 1 (Weeks 1–2 | Dec 3 – Dec 17, 2026): Data Pipeline, Leakage Audit & Cliff Benchmark**
  * Download `ginkgo-datapoints/GDPx2` and `OP3 (GSE279945)`.
  * Cross-check SMILES canonical InChIKeys against `google/cellgemma-e4b` training manifests to certify zero assay leakage and stratify compounds into *completely novel SMILES* vs. *known SMILES in unseen primary cell lineages*.
  * Generate deterministic chemical-series splits and Transcriptional Cliff subsets.
* **Phase 2 (Weeks 3–5 | Dec 18, 2026 – Jan 8, 2027): Core Baselines & The \$200 Kill Test**
  * Run zero-shot `CellGemma`, DeepMind's standard `ExpressionDecoder` fine-tuning recipe on $k \in \{4, 8, 16, 24\}$, Pseudobulk Ridge/MLP, and Tanimoto $k$-NN on `GDPx2` and `OP3`.
  * Extract frozen `CellGemma` continuous gene-token hidden states & logits in single forward passes; train v1 of the **Pairwise Delta-SAR Adapter**.
* **Phase 3 (Weeks 6–10 | Jan 9 – Feb 12, 2027): Active Anchor Design + Conformal Toxicity Guarantees**
  * Implement and benchmark the Joint Chemical-Transcriptomic Active Anchor Selector ($k=16$ active vs. $k=32$ random).
  * Run Open-TGGATEs primary human hepatocyte DILI toxicity calibration and verify finite-sample conformal risk bounds across 50 random calibration splits.
* **Phase 4 (Weeks 11–13 | Feb 13 – Mar 5, 2027): Preprint & ICML 2027 Workshop Submission**
  * Package clean 6-page workshop paper + arXiv preprint; use preprint immediately in biotech customer discovery and pre-seed fundraising.
* **Phase 5 (Weeks 14–21 | Mar 6 – Mid-May 2027): Backbone Scaling Ablations & NeurIPS 2027 Submission**
  * Add second virtual-cell backbone comparison (e.g., `STATE` or `scGPT` vs. `CellGemma-E4B`), polish theoretical proofs for weighted cross-conformal abstention, release open benchmark code (`GDPx2-CliffBench`), and submit to **NeurIPS 2027 Main Track**.
