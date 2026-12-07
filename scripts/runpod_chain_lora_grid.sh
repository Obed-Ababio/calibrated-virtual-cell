#!/usr/bin/env bash
# Full LoRA grid chain for one pod. Shard the grid across pods with env vars:
#   FOLDS="fold_0,fold_1"  K_VALUES="8,16,32,64"  SEEDS="0 1 2"  TARGET_FORMAT=up_then_down|interleaved
# Each (fold,k,seed) resumes from checkpoints; outputs are copied to /gvol after EVERY run so a stop loses nothing.
# Mount the global volume at pod CREATE time (mounts.global). Pod stops itself when the shard is done.
set -uo pipefail
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
cd /workspace/calibrated-virtual-cell || exit 97
export REPO_DIR=/workspace/calibrated-virtual-cell
FOLDS="${FOLDS:-fold_0,fold_1,fold_2,fold_3,fold_4}"; K_VALUES="${K_VALUES:-8,16,32,64}"; SEEDS="${SEEDS:-0}"; TARGET_FORMAT="${TARGET_FORMAT:-up_then_down}"
CAP_MIN="${CAP_MIN:-400}"
python3 -c "import huggingface_hub as h; h.login(token='${HF_TOKEN}', add_to_git_credential=False)" || echo "HF login failed"
persist() { if [ -d /gvol ]; then D=/gvol/lora_grid_${TARGET_FORMAT}; mkdir -p "$D"; cp -r results/op3_cellgemma_lora_* results/summary_op3_cellgemma_lora_* "$D"/ 2>/dev/null; cp -r results/lora_adapters "$D"/ 2>/dev/null; cp /workspace/outbox/*.log "$D"/ 2>/dev/null; sync; fi; }
# restore any previous partial outputs from the volume so runs resume
if [ -d /gvol/lora_grid_${TARGET_FORMAT} ]; then cp -rn /gvol/lora_grid_${TARGET_FORMAT}/op3_cellgemma_lora_* results/ 2>/dev/null; cp -rn /gvol/lora_grid_${TARGET_FORMAT}/lora_adapters results/ 2>/dev/null; fi
RC_ALL=0
for SEED in $SEEDS; do
  JOB="lora_grid_s${SEED}_$(echo $FOLDS | tr ',' '-')"
  STOP_POD_ON_EXIT=0 FAIL_HOLD_MIN=20 bash scripts/runpod_job.sh "$JOB" "$CAP_MIN" -- python3 scripts/16_lora_finetune_cellgemma_gpu.py \
    --k_values "$K_VALUES" --folds "$FOLDS" --seed "$SEED" --target_format "$TARGET_FORMAT" --skip_logit_prior --gen_batch_size 8
  rc=$?; [ $rc -ne 0 ] && RC_ALL=$rc
  persist
done
# score every merged priors file on CPU and persist the small summaries
for f in results/op3_cellgemma_lora_priors_k*.npz; do
  k=$(echo "$f" | sed -E 's/.*_k([0-9]+).*/\1/'); tag=$(basename "$f" .npz)
  for fold in $(echo $FOLDS | tr ',' ' '); do
    python3 scripts/16b_score_lora_fold_cpu.py --lora_priors "$f" --fold "$fold" --k "$k" --out "results/summary_op3_lora_${tag}_${fold}.json" >> /workspace/outbox/score.log 2>&1 || true
  done
done
cp results/summary_op3_lora_*.json results/summary_op3_lora_*.rows.csv /gvol/lora_grid_${TARGET_FORMAT}/ 2>/dev/null; sync
touch /workspace/outbox/CHAIN_DONE
# stop the pod (pod-scoped RUNPOD_API_KEY is injected by RunPod)
STOP_POD_ON_EXIT=1 FAIL_HOLD_MIN=0 bash scripts/runpod_job.sh grid_done 1 -- true
