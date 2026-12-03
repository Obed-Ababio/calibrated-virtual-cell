# CALM-Cell: Few-Shot Chemical-Series Calibration for Virtual-Cell Foundation Models

Research codebase for **Crossing Transcriptional Cliffs: Few-Shot Chemical-Series Calibration and Conformal Risk Control for Virtual-Cell Foundation Models** (targeting **ICML 2027 Workshop** & **NeurIPS 2027 Main Track**).

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the full research & startup PoC design.

---

## Repository Layout

```text
calibrated-virtual-cell/
├── benchmarks/
│   └── op3_pbmc/                       # Self-contained (<5 MB) OP3 Primary Human PBMC benchmark
│       ├── genes.json                  # 3,000 responsive single-token HGNC protein-coding genes
│       ├── op3_pseudobulk_lfc.npz      # Donor-matched DMSO LFCs across 6 primary human immune cell types
│       ├── prompts_op3.jsonl.gz        # 857 exact Gemma-4 turn-wrapped prompts for CellGemma-E4B
│       └── splits_and_cliffs.json      # Held-out chemical clusters & 124 real Transcriptional Cliffs
├── docs/
│   └── RESEARCH_PLAN.md                # Full NeurIPS/ICML plan, baselines, and timeline
├── results/
│   └── summary_op3_*.json / .csv       # CPU baseline & CellGemma evaluation tables
├── scripts/
│   ├── 00_fetch_public_metadata_and_gdpx2.py
│   ├── 01_prepare_op3_benchmark.py     # Builds OP3 benchmark from raw OpenProblems pseudobulk.h5ad
│   ├── 01_prepare_gdpx2_benchmark.py   # Optional Ginkgo GDPx2 builder (requires gated HF_TOKEN)
│   ├── 03_extract_cellgemma_priors_gpu.py  # RTX 3080 Ti (12 GB VRAM) CellGemma prior extractor
│   └── 04_evaluate_calm_cell.py        # Unified evaluator (CPU baselines + Full CALM-Cell + CellGemma)
├── src/
│   ├── active_selection/anchor_selector.py
│   ├── conformal/trust_region.py
│   ├── models/cellgemma_extractor.py
│   ├── models/pairwise_delta_adapter.py
│   └── splits/scaffold_cliffs.py
└── tests/
    └── test_core_pipeline.py
```

---

## Running on Your RTX 3080 Ti (12 GB VRAM) Workstation

Because `benchmarks/op3_pbmc/` (`4.9 MB`) is already committed directly into this Git repo, **you do NOT need to re-download any large raw `.h5ad` datasets on the GPU machine.**

### 1. Clone & Set Up Environment on the GPU Machine
```bash
git clone <your-remote-url> calibrated-virtual-cell
cd calibrated-virtual-cell

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2. Extract Continuous `CellGemma-E4B` Priors (Fits in ~6.2 GB VRAM via 4-bit NF4)
`google/cellgemma-e4b` is ~14.7 GB in raw `bfloat16` (due to Per-Layer Embeddings), which exceeds 12 GB VRAM if loaded unquantized on GPU. Our extractor defaults to `--load_mode 4bit` (`bitsandbytes` NF4 with `bfloat16` compute, ~6.2 GB VRAM) and uses a **deterministic 2-step KV-cached forward pass** (`+` / `-` sign logits $\times$ 20k single-token gene log-probabilities) with automatic resume checkpointing every 25 prompts:

```bash
python scripts/03_extract_cellgemma_priors_gpu.py --load_mode 4bit
```
*(Alternative exact-precision mode using CPU RAM spillover for embeddings: `--load_mode bf16_offload`.)*

### 3. Run the Full Head-to-Head Evaluation (`CellGemma` Zero-Shot vs. `k-NN` vs. `Ridge` vs. `CALM-Cell`)
```bash
python scripts/04_evaluate_calm_cell.py --priors results/op3_cellgemma_priors.npz
```
This writes `results/summary_op3_with_cellgemma.json` and `.csv`, which you can commit and push right back to the repo (`git add results/summary_op3_with_cellgemma.* && git commit -m "Add RTX 3080 Ti CellGemma results" && git push`).
