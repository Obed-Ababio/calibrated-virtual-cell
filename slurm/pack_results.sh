#!/usr/bin/env bash
# Tar the large artifacts (merged priors, rollouts, adapters, positive-control npz) with a manifest for transfer.
set -euo pipefail
cd "$(dirname "$0")/.."; source slurm/cluster.env
T="$SCRATCH_DIR/cvc_artifacts_$(hostname -s)_$(date +%Y%m%d).tgz"
( cd "$SCRATCH_DIR" && find . -maxdepth 2 \( -name 'op3_cellgemma_lora_priors_*' -o -name 'tahoe_positive_control_*' -o -name 'summary_*' \) -print0 | xargs -0 md5sum > MANIFEST.md5 )
tar -czf "$T" -C "$SCRATCH_DIR" --exclude='./*/lora_adapters' --exclude='./*.tgz' .   # adapters (~130 MB each) stay on scratch
echo ">> artifacts: $T ($(du -h "$T" | cut -f1)). Transfer with: rsync -avP <user>@<login-node>:$T ."
