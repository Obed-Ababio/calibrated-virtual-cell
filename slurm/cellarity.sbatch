#!/usr/bin/env bash
#SBATCH --job-name=cvc-cellarity
#SBATCH --output=logs/cellarity_%j.out
# CellGemma-E4B zero-shot + k=64 retrained-decoder audit on the Cellarity GSE306429 bundles (4 primary cell types + 6 lines),
# 588 prompts x 3 rollouts (~45 min on an A40), then CPU scoring with all five decoders. Chemistry baselines run on CPU too.
set -uo pipefail
source slurm/_activate.sh
python scripts/22_run_prompts_gpu.py --prompts benchmarks/cellarity_prompts_all.jsonl.gz \
  --out "$SCRATCH_DIR/cellarity_cellgemma_bf16.rollouts.jsonl.gz" --num_rollouts 3 --max_new_tokens 1024 --batch_size "${SLURM_GEN_BATCH:-8}" $DRY_FLAG
for b in cellarity_primary cellarity_lines; do
  python scripts/22b_score_prompt_rollouts.py --rollouts "$SCRATCH_DIR/cellarity_cellgemma_bf16.rollouts.jsonl.gz" \
    --bundle "benchmarks/$b" --tag "$b" --out "results/summary_${b}_cellgemma.json"
  python scripts/21_chem_baselines_any_bundle.py --bundle "benchmarks/$b"
done
