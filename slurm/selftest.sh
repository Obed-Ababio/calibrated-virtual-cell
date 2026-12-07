#!/usr/bin/env bash
# Local self-test of the whole SLURM chain WITHOUT slurm or a GPU: a fake `sbatch` runs each job script synchronously
# with CVC_DRY=1 (every python entry point in --dry_run mode) in a temporary scratch dir. Exit 0 = control flow is sound.
set -euo pipefail
cd "$(dirname "$0")/.."; export REPO_DIR="$PWD"
TMP=$(mktemp -d); export CVC_DRY=1
cat > "$TMP/cluster.env" <<ENV
SLURM_PARTITION=fake
SLURM_ACCOUNT=
SLURM_GRES=gpu:1
SLURM_CPUS=2
SLURM_MEM=4G
SLURM_TIME_GPU=00:10:00
SLURM_TIME_CPU=00:10:00
SLURM_EXTRA=
MODULES=
CONDA_ENV=
VENV_DIR=$REPO_DIR/.venv
SCRATCH_DIR=$TMP/scratch
RESULTS_BRANCH=results/selftest
HF_HOME_DIR=$TMP/hf
ENV
cp slurm/cluster.env "$TMP/cluster.env.bak" 2>/dev/null || true
cp "$TMP/cluster.env" slurm/cluster.env
trap '[ -f "$TMP/cluster.env.bak" ] && cp "$TMP/cluster.env.bak" slurm/cluster.env || rm -f slurm/cluster.env; rm -rf "$TMP"; rm -f results/summary_op3_lora_grid.json results/summary_op3_lora_k*_fold_*.json' EXIT
# fake sbatch: parse --array and --dependency, run the script now, print a fake job id
mkdir -p "$TMP/bin"; cat > "$TMP/bin/sbatch" <<'SB'
#!/usr/bin/env bash
ARRAY=""; SCRIPT=""
for a in "$@"; do case "$a" in --array=*) ARRAY="${a#--array=}";; --export=*) IFS=',' read -ra KV <<< "${a#--export=}"; for kv in "${KV[@]}"; do [ "$kv" = ALL ] || export "$kv"; done;; *.sbatch) SCRIPT="$a";; esac; done
if [ -n "$ARRAY" ]; then for i in ${ARRAY//,/ }; do SLURM_ARRAY_TASK_ID=$i bash "$SCRIPT" > "logs/fake_$(basename $SCRIPT)_$i.out" 2>&1 || { echo "FAILED $SCRIPT task $i" >&2; tail -20 "logs/fake_$(basename $SCRIPT)_$i.out" >&2; exit 1; }; done
else bash "$SCRIPT" > "logs/fake_$(basename $SCRIPT).out" 2>&1 || { echo "FAILED $SCRIPT" >&2; tail -20 "logs/fake_$(basename $SCRIPT).out" >&2; exit 1; }; fi
echo $((RANDOM + 1000))
SB
chmod +x "$TMP/bin/sbatch"; export PATH="$TMP/bin:$PATH"
bash slurm/run_all.sh --seeds 0,1 "$@"
echo "--- outputs:"; find "$TMP/scratch" -maxdepth 3 -type f | head -20; ls results/summary_op3_lora_grid.json 2>/dev/null && echo "SELFTEST PASSED"
