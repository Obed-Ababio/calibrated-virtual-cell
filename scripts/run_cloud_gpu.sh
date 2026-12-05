#!/usr/bin/env bash
# One-command full bfloat16 CellGemma evaluation for 48GB-80GB Cloud GPUs (L40S / A100 / H100).
# Usage:
#   bash scripts/run_cloud_gpu.sh [BATCH_SIZE] [NUM_ROLLOUTS]
set -euo pipefail

BATCH_SIZE="${1:-8}"
NUM_ROLLOUTS="${2:-3}"

echo "=================================================================="
echo " Calibrated Virtual Cell — Full Unquantized bfloat16 Cloud Runner "
echo " Batch size: ${BATCH_SIZE} | T=0.7 Rollouts per prompt: ${NUM_ROLLOUTS}"
echo "=================================================================="

# 1. Reuse preinstalled CUDA PyTorch on RunPod / Lambda / Vast.ai pods; install only light deps
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA PyTorch not active!'"
pip install --break-system-packages -q -U transformers accelerate safetensors tokenizers huggingface_hub \
  numpy scipy pandas pyarrow scikit-learn rdkit anndata h5py pytest

# 2. Verify math & unit tests
echo "[Step 1/4] Running unit tests..."
pytest -q

# 3. Run 15-second DeepMind Panobinostat (Tahoe) official bfloat16 sanity check
echo "[Step 2/4] Running official Panobinostat bfloat16 pre-flight check..."
python3 scripts/verify_cloud_preflight.py

# 4. Run full bfloat16 extraction + batched multi-rollouts across all 869 OP3 prompts
echo "[Step 3/4] Extracting full bfloat16 priors & ${NUM_ROLLOUTS}x T=0.7 rollouts..."
python3 scripts/03_extract_cellgemma_priors_gpu.py \
  --load_mode bf16 \
  --also_run_official_rollouts \
  --batch_size "${BATCH_SIZE}" \
  --num_rollouts "${NUM_ROLLOUTS}" \
  --max_new_tokens 2048 \
  --output_npz results/op3_cellgemma_bf16_priors.npz

# 5. Evaluate all methods (Zero-Shot Logit, Tahoe Decoder, Parse Decoder, Retrained RankDecoder, Subspace)
echo "[Step 4/4] Scoring full bfloat16 outputs against chemical baselines & human donor ceiling..."
python3 scripts/04_evaluate_calm_cell.py \
  --priors results/op3_cellgemma_bf16_priors.npz \
  --output_prefix results/summary_op3_bf16

echo ""
echo "=================================================================="
echo " ALL DONE! Push your results back to GitHub with:"
echo "   git add results/op3_cellgemma_bf16* results/summary_op3_bf16*"
echo "   git commit -m 'Add full bfloat16 CellGemma multi-rollout results'"
echo "   git push"
echo " (Remember to terminate/stop your cloud GPU pod right after pushing!)"
echo "=================================================================="
