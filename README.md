# Calibrated Virtual Cell: Cross-Tissue Calibration & Biological Noise-Ceiling Audit

Codebase evaluating whether cancer-line virtual-cell foundation models (`google/cellgemma-e4b`) transfer to **unseen primary human donor tissues** (`OP3` / `GSE279945`: 146 compounds across 6 primary human immune cell types and 3 healthy donors) relative to the **empirical human donor noise ceiling**.

## Key Phase-1 Findings Already Verified on CPU

1. **Clean Negative-Control Fix:** `OP3` flags both inert `Dimethyl Sulfoxide` and potent cancer drugs (`Belinostat`, `Dabrafenib`) with `control=True`. Using `Dimethyl Sulfoxide`-only eliminates the artificial shared residual (`~0.35`) that otherwise inflates naive baselines.
2. **Human Donor Noise Ceiling ([results/summary_op3_noise_and_cliff_audit.json](results/summary_op3_noise_and_cliff_audit.json)):**
   * Overall 2-donor $\rightarrow$ 3rd-donor agreement: `0.242` (all genes) / `0.370` (top-50 DEGs).
   * High-signal primary lineages (`Myeloid` + `CD4+ T`, active `Q4` compounds): **`0.387` (all) / `0.510` (top-50)**.
   * Cross-donor reproducible chemical cliffs at Morgan Tanimoto $\ge 0.50$: **`0` pairs** (confirming apparent single-slice cliffs in diverse screens are measurement noise).
3. **Clean-DMSO Chemical Baselines ([results/summary_op3_clean_cpu_baselines.json](results/summary_op3_clean_cpu_baselines.json)):**
   * On active `Q4` Myeloid + `CD4+ T` cells, chemical `k-NN` scores **`-0.013` ($k=8$)** and **`0.076` ($k=16$)** vs. the **`0.510`** human donor ceiling, requiring **$k=64$** tested drugs (`0.350`) to approach ceiling.
   * Exact Barber et al. (2021) **Jackknife+** intervals at $k=16, \alpha=0.10$ achieve **`90.8%` empirical coverage**.

---

## Option A: Full Unquantized `bfloat16` Run on a Cloud GPU (Recommended for NeurIPS Paper)

Rent **1× L40S (48 GB)**, **RTX 6000 Ada / A6000 (48 GB)**, **A100 (40/80 GB)**, or **H100 (80 GB)** with a standard PyTorch CUDA template (e.g., on RunPod, Lambda Labs, or Vast.ai — total cost **~\$1.50–\$3.00** for ~45–60 min):

```bash
git clone https://github.com/Obed-Ababio/calibrated-virtual-cell.git
cd calibrated-virtual-cell

# Runs pytest -> official Panobinostat sanity check -> batched bf16 3-rollout extraction -> full evaluation
bash scripts/run_cloud_gpu.sh 8 3
```
*(If using an 80 GB A100/H100, you can pass batch size `16`: `bash scripts/run_cloud_gpu.sh 16 3`.)*

When it finishes, push the saved outputs back and **stop the cloud pod**:
```bash
git add results/op3_cellgemma_bf16* results/summary_op3_bf16*
git commit -m "Add full bfloat16 CellGemma multi-rollout results"
git push
```

---

## Option B: Quick Local 4-Bit Check on RTX 3080 Ti (12 GB VRAM)

All benchmark inputs (`benchmarks/op3_pbmc/`, `4.9 MB` total) are tracked in Git—**no large raw `.h5ad` downloads are needed on the GPU workstation.**

```bash
git clone <YOUR_GITHUB_REPO_URL> calibrated-virtual-cell
cd calibrated-virtual-cell

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# 1. Verify unit tests pass
pytest -q

# 2. Extract deterministic 2-step CellGemma-E4B priors (~6.2 GB VRAM in 4-bit NF4, auto-checkpoints)
python scripts/03_extract_cellgemma_priors_gpu.py --load_mode 4bit

# 3. Evaluate Zero-Shot CellGemma & Cross-Tissue Subspace Calibration vs. Chemical Baselines & Donor Ceiling
python scripts/04_evaluate_calm_cell.py --priors results/op3_cellgemma_priors.npz
```

*(Optional exact `bfloat16` mode using CPU RAM spillover for Per-Layer Embeddings: `--load_mode bf16_offload`.)*
