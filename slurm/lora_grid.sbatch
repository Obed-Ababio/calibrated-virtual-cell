#!/usr/bin/env bash
#SBATCH --job-name=cvc-lora
#SBATCH --output=logs/lora_%A_%a.out
# Job array: one task per (fold, seed) shard; each shard runs k in {8,16,32,64} and resumes from checkpoints.
# Array index -> fold = idx % 5, seed = idx / 5  (15 tasks for 5 folds x 3 seeds).
set -uo pipefail
source slurm/_activate.sh
IDX=${SLURM_ARRAY_TASK_ID:-0}; FOLD="fold_$((IDX % 5))"; SEED=$((IDX / 5))
K_VALUES="${K_VALUES:-8,16,32,64}"; TARGET_FORMAT="${TARGET_FORMAT:-up_then_down}"
OUT="$SCRATCH_DIR/lora_${TARGET_FORMAT}"; mkdir -p "$OUT"
echo "shard fold=$FOLD seed=$SEED k=$K_VALUES format=$TARGET_FORMAT -> $OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no nvidia-smi"
python scripts/16_lora_finetune_cellgemma_gpu.py --k_values "$K_VALUES" --folds "$FOLD" --seed "$SEED" \
  --target_format "$TARGET_FORMAT" --skip_logit_prior --gen_batch_size "${SLURM_GEN_BATCH:-8}" --output_dir "$OUT" $DRY_FLAG
