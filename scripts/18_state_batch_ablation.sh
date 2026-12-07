#!/usr/bin/env bash
# ST-SE-Tahoe batch-covariate ablation on OP3 primary human PBMCs (PUBLICATION_PLAN.md section 2.5).
#
# Re-runs the zero-shot inference of scripts/08a_run_state_tahoe.sh with the batch/reference covariate
# set to (i) the paper's reference well smp_1495, (ii) three DMSO_TF wells from different Tahoe plates,
# and (iii) a ZEROED batch embedding, then scores native X_state centered correlations per lineage
# exactly like 08c via scripts/18b_score_state_batch_ablation.py
# -> results/summary_state_batch_ablation.json (one row per covariate x dose x slice).
#
# How the covariate enters arc-state (verified against arc-state 0.11.1 source):
#   * `state tx infer --batch-col sample` reads adata.obs["sample"], maps each label through
#     <model-dir>/batch_onehot_map.torch (1,344 Tahoe wells = sample_metadata.sample) to an integer,
#     and the model adds nn.Embedding(1344, 768)[idx] to every cell token (state_transition.py:425-441,
#     `model.kwargs.batch_encoder: true` in the ST-SE-Tahoe config.yaml).
#   * Labels NOT in the map fall back to index 0, which is `smp_1495` (_infer.py:691) - i.e. the paper's
#     "neutral reference batch" is simply the fallback row.
#   * There is NO CLI flag to disable the covariate: omitting the batch column makes the forward pass
#     KeyError on batch["batch"]. The zeroed setting is therefore produced by copying final.ckpt and
#     setting state_dict["batch_encoder.weight"][idx(smp_1495)] = 0, then inferring with sample=smp_1495.
#   * Controls are cloned with --tsv (same as 08a) under a fixed --seed, so the only difference between
#     settings is the covariate row.
#
# Usage:
#   bash scripts/18_state_batch_ablation.sh                 # full run on the GPU box (~minutes per setting)
#   bash scripts/18_state_batch_ablation.sh --dry_run       # CPU: validate labels/inputs, print commands only
#   BATCHES="smp_1495 smp_1589 smp_2069 smp_2837" bash scripts/18_state_batch_ablation.sh
#   ZEROED=0 bash scripts/18_state_batch_ablation.sh        # skip the zeroed-checkpoint setting
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
for a in "$@"; do [[ "$a" == "--dry_run" ]] && DRY_RUN=1; done

PY="${PY:-.venv/bin/python}"
STATE_CLI="${STATE_CLI:-.venv/bin/state}"
# Reference well first; the others are DMSO_TF wells on plate1 / plate6 / plate14 (sample_metadata.parquet).
BATCHES="${BATCHES:-smp_1495 smp_1589 smp_2069 smp_2837}"
ZEROED="${ZEROED:-1}"
SEED="${SEED:-42}"
ABL_DIR="data/state_cache/batch_ablation"
CTRL_PERT="[('DMSO_TF', 0.0, 'uM')]"
mkdir -p "$ABL_DIR" results

run() { if [[ "$DRY_RUN" == "1" ]]; then echo "[dry_run] $*"; else "$@"; fi; }

echo "[1/4] Resolving ST-SE-Tahoe paths and inputs..."
if [[ ! -f data/state_cache/paths.json ]]; then
  echo "data/state_cache/paths.json missing -> downloading checkpoints as in 08a"
  run "$PY" - << 'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
se_dir = snapshot_download("arcinstitute/SE-600M", allow_patterns=["config.yaml", "se600m_epoch16.ckpt", "protein_embeddings.pt"])
st_dir = snapshot_download("arcinstitute/ST-SE-Tahoe", allow_patterns=["zeroshot/state_generalization_zeroshot_X_state/**"])
Path("data/state_cache/paths.json").write_text(json.dumps({"se_dir": se_dir, "st_dir": str(Path(st_dir) / "zeroshot/state_generalization_zeroshot_X_state")}, indent=2))
PY
fi
ST_DIR=$("$PY" -c 'import json; print(json.load(open("data/state_cache/paths.json"))["st_dir"])')
for f in data/state_cache/op3_dmso_se.h5ad data/state_cache/matched_perts.tsv data/state_cache/op3_overlap18_real_se.h5ad; do
  [[ -f "$f" ]] || { echo "ERROR: $f missing (run scripts/08a_run_state_tahoe.sh first)"; exit 1; }
done
echo "ST-SE-Tahoe dir: $ST_DIR"

echo "[2/4] Verifying batch labels in batch_onehot_map.torch and preparing the zeroed checkpoint..."
ZERO_CKPT="$ABL_DIR/final_zeroed_smp_1495.ckpt"
"$PY" - "$ST_DIR" "$ZERO_CKPT" "$DRY_RUN" $BATCHES << 'PY'
import sys, torch
st_dir, zero_ckpt, dry = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
labels = sys.argv[4:]
bm = torch.load(f"{st_dir}/batch_onehot_map.torch", weights_only=False)
keys = [str(k) for k in bm.keys()]
def idx_of(label):
    v = bm[[k for k in bm if str(k) == label][0]]
    return int(v.argmax()) if hasattr(v, "argmax") else int(v)
for lab in labels:
    if lab not in keys:
        raise SystemExit(f"ERROR: batch label '{lab}' not in batch_onehot_map ({len(keys)} wells); examples {keys[:5]}")
    print(f"  {lab}: one-hot index {idx_of(lab)}")
ref_idx = idx_of(labels[0])
print(f"Zeroed setting will zero batch_encoder.weight[{ref_idx}] (label {labels[0]}) in a copied checkpoint -> {zero_ckpt}")
if dry:
    print("[dry_run] skipping 1.1 GB checkpoint copy")
else:
    import os
    if not os.path.exists(zero_ckpt):
        ck = torch.load(f"{st_dir}/checkpoints/final.ckpt", map_location="cpu", weights_only=False)
        w = ck["state_dict"]["batch_encoder.weight"]
        print("  batch_encoder.weight", tuple(w.shape), "row norm before:", float(w[ref_idx].norm()))
        w[ref_idx] = 0.0
        torch.save(ck, zero_ckpt)
        print("  saved zeroed checkpoint")
    else:
        print("  zeroed checkpoint already exists")
PY

echo "[3/4] Running ST-SE-Tahoe zero-shot inference per covariate setting..."
SETTINGS=()
for b in $BATCHES; do SETTINGS+=("$b"); done
[[ "$ZEROED" == "1" ]] && SETTINGS+=("zeroed")
for tag in "${SETTINGS[@]}"; do
  if [[ "$tag" == "zeroed" ]]; then label="${BATCHES%% *}"; ckpt="$ZERO_CKPT"; else label="$tag"; ckpt="$ST_DIR/checkpoints/final.ckpt"; fi
  in_h5="$ABL_DIR/op3_dmso_se_${tag}.h5ad"
  out_h5="$ABL_DIR/op3_state_zeroshot_${tag}.h5ad"
  if [[ -f "$out_h5" ]]; then echo "  [$tag] exists -> skip (resume)"; continue; fi
  echo "  [$tag] obs['sample'] = $label | checkpoint = $ckpt"
  run "$PY" - "$in_h5" "$label" << 'PY'
import sys, anndata as ad
a = ad.read_h5ad("data/state_cache/op3_dmso_se.h5ad")
a.obs["sample"] = sys.argv[2]
a.write_h5ad(sys.argv[1])
print("   wrote", sys.argv[1], a.shape)
PY
  run "$STATE_CLI" tx infer \
    --model-dir "$ST_DIR" \
    --checkpoint "$ckpt" \
    --adata "$in_h5" \
    --embed-key X_state \
    --pert-col drugname_drugconc \
    --celltype-col cell_type \
    --batch-col sample \
    --control-pert "$CTRL_PERT" \
    --tsv data/state_cache/matched_perts.tsv \
    --seed "$SEED" \
    --output "$out_h5"
done

echo "[4/4] Scoring native X_state centered correlations per lineage (08c protocol)..."
COV_CSV=$(IFS=,; echo "${SETTINGS[*]}")
if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry_run] $PY scripts/18b_score_state_batch_ablation.py --ablation_dir $ABL_DIR --covariates $COV_CSV --include_paper_run"
  "$PY" scripts/18b_score_state_batch_ablation.py --dry_run
else
  "$PY" scripts/18b_score_state_batch_ablation.py --ablation_dir "$ABL_DIR" --covariates "$COV_CSV" --include_paper_run
fi
echo "=== STATE_BATCH_ABLATION_COMPLETE ==="
