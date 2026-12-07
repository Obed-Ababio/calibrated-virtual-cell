#!/usr/bin/env bash
#SBATCH --job-name=cvc-score
#SBATCH --output=logs/score_%j.out
# CPU job, runs after the grid: merges per-fold outputs, scores every (k, fold), commits small summaries, pushes a results branch.
set -uo pipefail
source slurm/_activate.sh
TARGET_FORMAT="${TARGET_FORMAT:-up_then_down}"; OUT="$SCRATCH_DIR/lora_${TARGET_FORMAT}"
for SEED in 0 1 2; do
  seedtag=""; [ "$SEED" != 0 ] && seedtag="_seed${SEED}"
  for k in 8 16 32 64; do
    f="$OUT/op3_cellgemma_lora_priors_k${k}${seedtag}.npz"
    # merge across folds (re-runs merge so partial grids still score)
    python scripts/16_lora_finetune_cellgemma_gpu.py --merge_only --k_values "$k" --seed "$SEED" --output_dir "$OUT" >/dev/null 2>&1 || true
    [ -f "$f" ] || continue
    for fold in fold_0 fold_1 fold_2 fold_3 fold_4; do
      python scripts/16b_score_lora_fold_cpu.py --lora_priors "$f" --fold "$fold" --k "$k" \
        --out "results/summary_op3_lora_k${k}${seedtag}_${fold}.json" || true
    done
  done
done
python slurm/aggregate_lora_grid.py --results_dir results --out results/summary_op3_lora_grid.json
# commit summaries (never the large artifacts) and push to a results branch
if [ "${CVC_DRY:-0}" = 1 ]; then echo "[dry] skipping git commit/push"; bash slurm/pack_results.sh; exit 0; fi
git config user.name "${GIT_USER_NAME:-$(whoami)}"; git config user.email "${GIT_USER_EMAIL:-$(whoami)@cluster}"
git checkout -B "$RESULTS_BRANCH"
git add results/summary_*.json results/summary_*.csv 2>/dev/null
git commit -qm "Cluster results $(hostname -s) $(date -u +%F): LoRA grid ($TARGET_FORMAT), positive control, STATE" || echo "nothing to commit"
git push -u origin "$RESULTS_BRANCH" && echo ">> pushed $RESULTS_BRANCH" || echo ">> push failed: push manually with: git push -u origin $RESULTS_BRANCH"
# large artifacts: tar for transfer
bash slurm/pack_results.sh
