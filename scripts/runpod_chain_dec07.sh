#!/usr/bin/env bash
# Chained GPU jobs for the Dec-2026 budget run (~$9 of credit): positive control first, then one LoRA fold.
# Runs inside the pod as its start command; each job is under scripts/runpod_job.sh (hard cap + results push).
# Env expected (from RunPod secrets): HF_TOKEN, GH_TOKEN. Optional RUNPOD_API_KEY for self-stop.
set -uo pipefail
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
cd /workspace/calibrated-virtual-cell || exit 97
export REPO_DIR=/workspace/calibrated-virtual-cell
python3 -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 -c "import huggingface_hub as h; h.login(token='${HF_TOKEN}', add_to_git_credential=False)" || echo "HF login failed (gated models will fail)"

# Job 1: in-domain positive control on Tahoe A549 (cap 60 min). The pseudobulk cache was built locally and
# committed under benchmarks/tahoe_a549/, so the pod does inference only (no 16k-row-group download).
STOP_POD_ON_EXIT=0 bash scripts/runpod_job.sh poscontrol_a549 60 -- python3 scripts/17_positive_control_tahoe_gpu.py \
  --overlap_json benchmarks/op3_pbmc/tahoe_overlap_perts.json --cache_dir benchmarks/tahoe_a549 --max_cells_per_sample 300 --gen_batch_size 8

# Job 2: LoRA fine-tune CellGemma-E4B, fold_0, k=64, seed 0 (cap 360 min)
STOP_POD_ON_EXIT=1 bash scripts/runpod_job.sh lora_fold0_k64 360 -- python3 scripts/16_lora_finetune_cellgemma_gpu.py \
  --k_values 64 --folds fold_0 --seed 0 --skip_logit_prior --gen_batch_size 8

echo "[chain] all jobs finished; idle pod should be stopped now"
touch /workspace/outbox/CHAIN_DONE
sleep 300
