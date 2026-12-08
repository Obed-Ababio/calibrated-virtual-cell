#!/usr/bin/env bash
#SBATCH --job-name=cvc-poscontrol
#SBATCH --output=logs/poscontrol_%j.out
set -uo pipefail
source slurm/_activate.sh
python scripts/17_positive_control_tahoe_gpu.py --overlap_json benchmarks/op3_pbmc/tahoe_overlap_perts.json \
  --cache_dir benchmarks/tahoe_a549 --max_cells_per_sample 300 --gen_batch_size "${SLURM_GEN_BATCH:-8}" \
  --output_json results/summary_positive_control_tahoe.json --output_npz "$SCRATCH_DIR/tahoe_positive_control_A549.npz" $DRY_FLAG
