#!/usr/bin/env bash
#SBATCH --job-name=cvc-state
#SBATCH --output=logs/state_%j.out
# Needs data/state_cache/ (1.1 GB, provided by Obed out of band: rsync it into the repo before submitting).
set -uo pipefail
source slurm/_activate.sh
[ -f data/state_cache/op3_dmso_se.h5ad ] || [ "${CVC_DRY:-0}" = 1 ] || { echo "data/state_cache missing - skip STATE jobs"; exit 0; }
python -c "import state" 2>/dev/null || { echo "arc-state not installed - skip"; exit 0; }
bash scripts/18_state_batch_ablation.sh $DRY_FLAG || echo "batch ablation failed (see log)"
bash scripts/19_state_finetune_op3_gpu.sh $DRY_FLAG || echo "STATE fine-tune scaffold failed (expected to need manual fixes; see header)"
