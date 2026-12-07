#!/usr/bin/env bash
# STATE jobs on one pod: (1) batch-covariate ablation (scripts/18*), (2) fine-tune scaffold (scripts/19*).
# Needs the local STATE caches shipped to a private HF dataset first:  HF_TOKEN=<write> python hub/upload_state_cache.py --repo $STATE_CACHE_REPO
# Env: HF_TOKEN (read), STATE_CACHE_REPO (default Obed-Ababio/cvc-state-cache). Mount the global volume at CREATE time; outputs go to /gvol.
set -uo pipefail
export HF_HOME=/workspace/hf HF_HUB_DISABLE_PROGRESS_BARS=1
cd /workspace/calibrated-virtual-cell || exit 97
export REPO_DIR=/workspace/calibrated-virtual-cell
STATE_CACHE_REPO="${STATE_CACHE_REPO:-Obed-Ababio/cvc-state-cache}"
pip install -q arc-state cell-load 2>/dev/null || pip install -q arc-state
python3 -c "import huggingface_hub as h; h.login(token='${HF_TOKEN}', add_to_git_credential=False)"
mkdir -p data/state_cache && huggingface-cli download "$STATE_CACHE_REPO" --repo-type dataset --local-dir data/state_cache --quiet
ls -la data/state_cache
persist() { if [ -d /gvol ]; then D=/gvol/state_$(date -u +%Y%m%d); mkdir -p "$D"; cp -r results/summary_state_* results/*state* /workspace/outbox/*.log "$D"/ 2>/dev/null; sync; fi; }
STOP_POD_ON_EXIT=0 FAIL_HOLD_MIN=15 bash scripts/runpod_job.sh state_batch_ablation 90 -- bash scripts/18_state_batch_ablation.sh
persist
STOP_POD_ON_EXIT=0 FAIL_HOLD_MIN=15 bash scripts/runpod_job.sh state_finetune_fold0 240 -- bash scripts/19_state_finetune_op3_gpu.sh
persist
touch /workspace/outbox/CHAIN_DONE
STOP_POD_ON_EXIT=1 FAIL_HOLD_MIN=0 bash scripts/runpod_job.sh state_done 1 -- true
