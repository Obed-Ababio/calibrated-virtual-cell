# Running the GPU jobs on a SLURM cluster

**Non-technical collaborator: use [`START_HERE.md`](START_HERE.md) instead — it is three copy-paste lines.**

The short version for everyone else:

```bash
git clone -b gpu-run-dec07 https://github.com/Obed-Ababio/calibrated-virtual-cell.git
cd calibrated-virtual-cell && bash slurm/go.sh      # detects partition/gres, installs, rehearses, submits everything
```

`go.sh` is idempotent. The manual path below is for when you want to control the pieces.

## 1. Clone and configure manually (login node, ~5 min)
```bash
git clone -b gpu-run-dec07 https://github.com/Obed-Ababio/calibrated-virtual-cell.git
cd calibrated-virtual-cell
cp slurm/cluster.env.example slurm/cluster.env   # edit: partition, account, gres (gpu:a100:1 etc.), time limits, scratch path
bash slurm/setup_env.sh                           # creates the conda env, installs deps, HF login, runs the unit tests
```
`setup_env.sh` asks for **your** Hugging Face token. Before that, accept the gated terms once in a browser:
https://huggingface.co/google/cellgemma-e4b and https://huggingface.co/datasets/vevotx/Tahoe-100M .
You need push access to the repo (ask Obed to add you as a collaborator) or push the results branch to your fork and open a PR.

Optional: for the STATE jobs, Obed sends you `data/state_cache/` (1.1 GB); `rsync` it to `calibrated-virtual-cell/data/state_cache/`.
Without it those jobs skip themselves.

## 2. Submit (one command)
```bash
bash slurm/run_all.sh                 # positive control + 15-shard LoRA grid (5 folds x 3 seeds, k=8/16/32/64) + STATE + scoring/push
bash slurm/run_all.sh --seeds 0       # smaller first pass: 5 shards
bash slurm/run_all.sh --no-state --no-poscontrol --format interleaved   # ablation of the fine-tuning target format
```
Budget per LoRA shard (one fold, one seed, four k values): about 6-10 GPU-hours on an A40/A6000, 3-5 on an A100/H100,
~20 GB GPU memory. The grid is 15 shards, so with 4 concurrent GPUs it finishes overnight. Everything resumes from checkpoints,
so re-running `run_all.sh` after a preemption or time-out only does the missing parts.

Monitor: `squeue -u $USER`, logs in `logs/`. The final CPU job scores every (k, fold, seed), writes
`results/summary_op3_lora_*.json` + `results/summary_op3_lora_grid.json`, commits them to branch `results/<host>-<date>`,
pushes, and tars the large artifacts to `$SCRATCH_DIR/cvc_artifacts_<host>_<date>.tgz`.

## 3. Hand back
Tell Obed the branch name and the tarball path. He pulls the branch; the tarball moves by `rsync`/`scp` (or upload it to
a Hugging Face dataset with `hub/upload_results.py` if you have a write token).

## What runs
| Job | Script | GPU time | Output |
| :-- | :-- | :-- | :-- |
| Positive control (Tahoe A549 in-domain) | `scripts/17_positive_control_tahoe_gpu.py` | ~25 min | `results/summary_positive_control_tahoe.json` |
| LoRA grid shard (fold f, seed s, k in 8/16/32/64) | `scripts/16_lora_finetune_cellgemma_gpu.py` | 6-10 h | `$SCRATCH_DIR/lora_<format>/op3_cellgemma_lora_*` |
| STATE batch-covariate ablation | `scripts/18_state_batch_ablation.sh` | ~30 min | `results/summary_state_batch_ablation.json` |
| STATE fine-tune scaffold (may need manual fixes) | `scripts/19_state_finetune_op3_gpu.sh` | 1-3 h | see script header |
| Scoring + push (CPU) | `slurm/score_and_push.sbatch` | 20 min | results branch |

## If something fails
Logs are in `logs/*.out`. The scripts fail loudly (no silent zero-example training). Common fixes: wrong `SLURM_GRES` string
(check `sinfo -o "%P %G"`), HF token without gated access, or an old CUDA driver (torch 2.x wheels need driver >= 525).
