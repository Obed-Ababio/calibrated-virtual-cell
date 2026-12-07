#!/usr/bin/env bash
# LoRA chain: real-model smoke test first (fails fast, pod held for log inspection), then the full fold_0 k=64 run.
set -uo pipefail
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
cd /workspace/calibrated-virtual-cell || exit 97
export REPO_DIR=/workspace/calibrated-virtual-cell
python3 -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 -c "import huggingface_hub as h; h.login(token='${HF_TOKEN}', add_to_git_credential=False)" || echo "HF login failed"

# Smoke: 8 anchors, 2 optimizer steps, 2 test prompts (cap 30 min). On failure the wrapper holds the pod 25 min.
STOP_POD_ON_EXIT=0 FAIL_HOLD_MIN=25 bash scripts/runpod_job.sh lora_smoke 30 -- python3 scripts/16_lora_finetune_cellgemma_gpu.py \
  --smoke --k_values 64 --folds fold_0 --seed 0 --skip_logit_prior --gen_batch_size 2
SMOKE_RC=$?
if [[ "$SMOKE_RC" != "0" ]]; then
  echo "[chain] smoke failed rc=$SMOKE_RC; NOT starting the full run"; touch /workspace/outbox/SMOKE_FAILED
  # wrapper already held the pod for inspection; stop it now
  STOP_POD_ON_EXIT=1 FAIL_HOLD_MIN=0 bash scripts/runpod_job.sh noop 1 -- false; exit 1
fi

# Full run: fold_0, k=64, seed 0 (cap 360 min); pod stops itself on exit (held 30 min first if it fails).
STOP_POD_ON_EXIT=1 FAIL_HOLD_MIN=30 bash scripts/runpod_job.sh lora_fold0_k64 360 -- python3 scripts/16_lora_finetune_cellgemma_gpu.py \
  --k_values 64 --folds fold_0 --seed 0 --skip_logit_prior --gen_batch_size 8
# Persist outputs to a global volume mounted at /gvol. Mount it at pod CREATE time: mounting a volume on a
# running pod restarts the container and wipes the container disk (this lost the Dec-7 LoRA outputs).
if [ -d /gvol ]; then
  D=/gvol/$(date -u +%Y%m%d_%H%M)_lora_fold0_k64; mkdir -p "$D"
  cp -r results/op3_cellgemma_lora_* results/summary_op3_*lora* results/lora_adapters /workspace/outbox/*.log "$D"/ 2>/dev/null; sync; du -sh "$D"
fi
touch /workspace/outbox/CHAIN_DONE; sleep 120
