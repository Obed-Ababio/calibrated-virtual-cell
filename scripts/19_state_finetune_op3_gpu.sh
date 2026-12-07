#!/usr/bin/env bash
# SCAFFOLD: fine-tune Arc ST-SE-Tahoe on OP3 k=64 anchor (cell-set, drug) pairs per CV fold, then run
# zero-shot on the fold's test drugs (PUBLICATION_PLAN.md section 2.1, experiment 4).
#
# Where the OP3 STATE inputs already live (produced by scripts/08a_run_state_tahoe.sh):
#   data/state_cache/op3_dmso_se.h5ad            288 DMSO wells, obsm["X_state"] (SE-600M, 2,058-d), obs cell_type/donor_id
#   data/state_cache/op3_overlap18_real_se.h5ad  321 treated wells for the 18 Tahoe-overlap drugs (obs cell_type/sm_name/donor_id)
#   data/state_cache/matched_perts.json          [OP3 drug, Tahoe pert key] pairs (60 drug-dose keys)
#   data/state_cache/paths.json                  {"se_dir": SE-600M snapshot, "st_dir": ST-SE-Tahoe zeroshot run dir}
# k=64 anchors span all 146 OP3 drugs, so step 1 embeds ALL treated wells (data/op3_raw/pseudobulk.h5ad)
# with SE-600M -> data/state_cache/op3_finetune/op3_all_treated_se.h5ad.
#
# arc-state training entry point (arc-state 0.11.1): `state tx train <hydra overrides>` with a cell-load
# TOML experiment config. Config fields that MUST be set (all emitted by this script):
#   data.kwargs.toml_config_path   TOML with [datasets] op3=<dir of h5ad>, [training] op3="train",
#                                  [fewshot."op3.<cell_type>"] test=[<test pert labels>]  (anchor perts -> train)
#   data.kwargs.embed_key=X_state  data.kwargs.output_space=embedding (predict X_state; ST-SE-Tahoe's
#                                  X_hvg head has no gene names, and 08c scores in X_state anyway)
#   data.kwargs.pert_col=drugname_drugconc  data.kwargs.cell_type_key=cell_type  data.kwargs.batch_col=sample
#   data.kwargs.perturbation_features_file  torch dict label -> (1138+N)-d one-hot: Tahoe column for the 18
#                                  overlap drugs (pretrained pert_encoder weights reused), new columns for OP3-only drugs
#   model.kwargs.init_from         ST-SE-Tahoe final.ckpt with pert_encoder.0.weight expanded 1138 -> 1138+N
#                                  (train.py otherwise REBUILDS pert_encoder from scratch on a dim mismatch)
#   model.kwargs.*                 copied from <st_dir>/config.yaml so the backbone matches the checkpoint;
#                                  batch_encoder=false (OP3 has one batch; the 1,344-row embedding would be dropped
#                                  by shape mismatch anyway), cell_set_len reduced (OP3 has <= 3 donor wells per condition!)
#   training.max_steps / lr / batch_size, use_wandb=false, output_dir, name
# After training, `state tx infer --model-dir <run_dir>` uses the run's own pert map (= our feature file).
#
# KNOWN LIMITATIONS the author must weigh (this is a scaffold, not a validated protocol):
#   * OP3 "cell sets" are pseudobulk wells (<= 3 donors per (lineage, drug)); STATE was trained on sets of
#     256 single cells. cell-load samples with replacement to fill a set, so the set-level loss degenerates.
#   * Test drugs that are NOT among the 18 Tahoe-overlap drugs get a never-trained one-hot column, so their
#     "zero-shot" prediction is meaningless; only overlap test drugs (with real X_state truth) are scored.
#   * output_space=embedding vs checkpoint output_space=gene triggers train.py's output-space mismatch
#     branch (it rebuilds the decoder head); verify the printed message on the GPU box.
#
# Usage:
#   bash scripts/19_state_finetune_op3_gpu.sh                  # all folds
#   FOLDS="0" MAX_STEPS=500 bash scripts/19_state_finetune_op3_gpu.sh
#   bash scripts/19_state_finetune_op3_gpu.sh --dry_run        # CPU: build fold_0 artifacts (toml/features/tsv), print commands
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
for a in "$@"; do [[ "$a" == "--dry_run" ]] && DRY_RUN=1; done
PY="${PY:-.venv/bin/python}"
STATE_CLI="${STATE_CLI:-.venv/bin/state}"
FOLDS="${FOLDS:-0 1 2 3 4}"
K="${K:-64}"
MAX_STEPS="${MAX_STEPS:-2000}"
LR="${LR:-1e-4}"
BATCH="${BATCH:-8}"
CELL_SET_LEN="${CELL_SET_LEN:-16}"
FT_DIR="${FT_DIR:-data/state_cache/op3_finetune}"
CTRL_PERT="[('DMSO_TF', 0.0, 'uM')]"
[[ "$DRY_RUN" == "1" ]] && { FOLDS="0"; FT_DIR="$(mktemp -d -t state19_dry)"; echo "[dry_run] artifacts -> $FT_DIR"; }
mkdir -p "$FT_DIR" results
run() { if [[ "$DRY_RUN" == "1" ]]; then echo "[dry_run] $*"; else "$@"; fi; }

ST_DIR=$("$PY" -c 'import json; print(json.load(open("data/state_cache/paths.json"))["st_dir"])')
SE_DIR=$("$PY" -c 'import json; print(json.load(open("data/state_cache/paths.json"))["se_dir"])')

echo "[1/5] SE-600M embeddings for ALL OP3 treated wells..."
ALL_SE="$FT_DIR/op3_all_treated_se.h5ad"
if [[ ! -f "$ALL_SE" && "$DRY_RUN" == "0" ]]; then
  "$PY" - "$FT_DIR/op3_all_treated_raw.h5ad" << 'PY'
import sys, anndata as ad, numpy as np
a = ad.read_h5ad("data/op3_raw/pseudobulk.h5ad")
neg = a.obs["sm_name"].astype(str).str.lower().str.contains("dimethyl sulfoxide|^dmso$")
t = a[~neg.to_numpy()].copy()
t.obs = t.obs[["cell_type", "sm_name", "donor_id", "dose_uM"]].copy()
t.write_h5ad(sys.argv[1]); print("treated wells:", t.shape)
PY
  "$STATE_CLI" emb transform --model-folder "$SE_DIR" --checkpoint "$SE_DIR/se600m_epoch16.ckpt" --config "$SE_DIR/config.yaml" \
    --input "$FT_DIR/op3_all_treated_raw.h5ad" --output "$ALL_SE" --embed-key X_state --batch-size 32
fi
[[ "$DRY_RUN" == "1" ]] && ALL_SE="data/state_cache/op3_overlap18_real_se.h5ad" && echo "[dry_run] using op3_overlap18_real_se.h5ad as treated stand-in (anchors restricted to the 18 overlap drugs)"

for f in $FOLDS; do
  FOLD_DIR="$FT_DIR/fold_$f"; mkdir -p "$FOLD_DIR/data"
  echo "[2/5] fold_$f: building training AnnData, TOML, pert features, expanded init checkpoint..."
  "$PY" - "$f" "$K" "$FOLD_DIR" "$ALL_SE" "$ST_DIR" "$DRY_RUN" "$CELL_SET_LEN" << 'PY'
import sys, json, pickle, re
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, torch
sys.path.insert(0, ".")
from src.active_selection.anchor_selector import select_anchors_random
fold_i, k, fold_dir, all_se, st_dir, dry, cell_set_len = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6] == "1", int(sys.argv[7])
CTRL = "[('DMSO_TF', 0.0, 'uM')]"
splits = json.loads(Path("benchmarks/op3_pbmc/splits_and_ceiling.json").read_text())
fold = splits["cv_folds"][f"fold_{fold_i}"]
npz = np.load("benchmarks/op3_pbmc/op3_pseudobulk_lfc.npz", allow_pickle=True)
s_ct, s_drug, s_dose = [str(x) for x in npz["sample_cell_types"]], [str(x) for x in npz["sample_compounds"]], npz["sample_doses"].astype(float)
drug_dose = dict(zip(s_drug, s_dose))
# --- same anchor draw as scripts/04_evaluate_calm_cell.py (design "random") ---
anchors_by_ct, tests_by_ct = {}, {}
for ct in sorted(set(s_ct)):
    present = {s_drug[i] for i, c in enumerate(s_ct) if c == ct}
    cal = [d for d in fold["calibration_pool"] if d in present]; te = [d for d in fold["test_compounds"] if d in present]
    if len(te) < 5 or len(cal) < 8 or k > len(cal): continue
    loc = select_anchors_random(len(cal), k=k, seed=fold_i + 100 * k)
    anchors_by_ct[ct], tests_by_ct[ct] = [cal[i] for i in loc], te
# --- Tahoe pert vocabulary & label mapping ---
vd = pickle.load(open(f"{st_dir}/var_dims.pkl", "rb")); pert_names = [str(p) for p in vd["pert_names"]]
pmap = torch.load(f"{st_dir}/pert_onehot_map.pt", weights_only=False)
tahoe_idx = {str(kk): int(v.argmax()) if hasattr(v, "argmax") else int(v) for kk, v in pmap.items()}
matched = json.loads(Path("data/state_cache/matched_perts.json").read_text())
by_drug = {}
for dr, pk in matched:
    m = re.search(r",\s*([0-9.]+)\s*,\s*'uM'", pk); by_drug.setdefault(dr, []).append((float(m.group(1)), pk))
def label_for(drug):
    dose = float(drug_dose.get(drug, 1.0))
    if drug in by_drug:  # nearest Tahoe dose in log space -> reuse pretrained pert column
        return min(by_drug[drug], key=lambda t: abs(np.log(t[0]) - np.log(dose)))[1], True
    return f"[('{drug}', {dose:g}, 'uM')]", False
# --- assemble training AnnData: controls + anchor wells (train) + test wells (fewshot test) ---
dmso = ad.read_h5ad("data/state_cache/op3_dmso_se.h5ad"); trt = ad.read_h5ad(all_se)
parts, roles = [], []
c = ad.AnnData(X=np.zeros((dmso.n_obs, 1), np.float32), obs=pd.DataFrame({"cell_type": dmso.obs["cell_type"].astype(str).to_numpy(), "drugname_drugconc": CTRL, "sample": "smp_1495", "role": "control"}))
c.obsm["X_state"] = np.asarray(dmso.obsm["X_state"], np.float32); parts.append(c)
labels, new_labels, test_labels = {}, [], set()
tobs = trt.obs.reset_index(drop=True)
keep, lab, role = [], [], []
for i, r in tobs.iterrows():
    ct, dr = str(r["cell_type"]), str(r["sm_name"])
    if ct in anchors_by_ct and dr in anchors_by_ct[ct]: rl = "anchor"
    elif ct in tests_by_ct and dr in tests_by_ct[ct]: rl = "test"
    else: continue
    L, in_vocab = label_for(dr)
    if not in_vocab and L not in new_labels: new_labels.append(L)
    if rl == "test": test_labels.add((ct, L))
    keep.append(i); lab.append(L); role.append(rl)
t = ad.AnnData(X=np.zeros((len(keep), 1), np.float32), obs=pd.DataFrame({"cell_type": tobs.loc[keep, "cell_type"].astype(str).to_numpy(), "drugname_drugconc": lab, "sample": "smp_1495", "role": role}))
t.obsm["X_state"] = np.asarray(trt.obsm["X_state"], np.float32)[keep]; parts.append(t)
for p_i, p_ in enumerate(parts): p_.obs_names = [f"p{p_i}_{j}" for j in range(p_.n_obs)]
train = ad.concat(parts); train.obs_names = [f"w{i}" for i in range(train.n_obs)]  # anndata>=0.13: no ignore_index kwarg
train.var_names = ["dummy"]; train.var["gene_name"] = ["dummy"]
train.write_h5ad(fold_dir / "data" / "op3_fold.h5ad")
print(f"  train AnnData {train.shape}: controls={int((train.obs.role=='control').sum())} anchor wells={int((train.obs.role=='anchor').sum())} test wells={int((train.obs.role=='test').sum())}; new OP3-only pert columns={len(new_labels)}")
# --- TOML (cell-load ExperimentConfig: datasets/training/zeroshot/fewshot) ---
toml = ["[datasets]", f'op3 = "{(fold_dir / "data").resolve()}"', "", "[training]", 'op3 = "train"', ""]
for ct in sorted({ct for ct, _ in test_labels}):
    tl = sorted(L for c2, L in test_labels if c2 == ct)
    toml += [f'[fewshot."op3.{ct}"]', "test = [" + ", ".join(json.dumps(x) for x in tl) + "]", ""]
(fold_dir / "config.toml").write_text("\n".join(toml))
# --- perturbation features: Tahoe one-hot block (1138) + new OP3 columns ---
dim = len(pert_names) + len(new_labels)
feats = {}
for L in set(lab) | {CTRL}:
    v = torch.zeros(dim)
    v[tahoe_idx[L] if L in tahoe_idx else len(pert_names) + new_labels.index(L)] = 1.0
    feats[L] = v
torch.save(feats, fold_dir / "pert_features.pt")
with open(fold_dir / "test_perts.tsv", "w") as fh:
    fh.write("perturbation\tnum_cells\n")
    for L in sorted({L for _, L in test_labels}): fh.write(f"{L}\t48\n")
print(f"  pert feature dim = {dim} ({len(pert_names)} Tahoe + {len(new_labels)} new); test perts = {len({L for _, L in test_labels})}")
# --- expanded init checkpoint (pert_encoder.0.weight 768x1138 -> 768x(1138+N)) ---
if dry:
    print("[dry_run] skipping expanded checkpoint write (1.1 GB); would expand pert_encoder.0.weight to", dim)
else:
    ck = torch.load(f"{st_dir}/checkpoints/final.ckpt", map_location="cpu", weights_only=False)
    w = ck["state_dict"]["pert_encoder.0.weight"]
    ck["state_dict"]["pert_encoder.0.weight"] = torch.cat([w, torch.randn(w.shape[0], len(new_labels)) * 0.02], dim=1)
    for kk in ("optimizer_states", "lr_schedulers", "loops", "callbacks"): ck.pop(kk, None)
    torch.save(ck, fold_dir / "init_expanded.ckpt"); print("  wrote", fold_dir / "init_expanded.ckpt")
# --- model overrides copied from the ST-SE-Tahoe config so the backbone matches the checkpoint ---
import yaml
cfg = yaml.safe_load(open(f"{st_dir}/config.yaml"))["model"]["kwargs"]
def flat(d, pre="model.kwargs"):
    for kk, v in d.items():
        if isinstance(v, dict): yield from flat(v, f"{pre}.{kk}")
        else: yield f"{pre}.{kk}={'null' if v is None else (str(v).lower() if isinstance(v, bool) else v)}"
ov = [o for o in flat(cfg) if not o.startswith(("model.kwargs.batch_encoder=", "model.kwargs.cell_set_len=", "model.kwargs.init_from=", "model.kwargs.transformer_backbone_kwargs.max_position_embeddings="))]
ov += ["model.kwargs.batch_encoder=false", f"model.kwargs.cell_set_len={cell_set_len}", f"model.kwargs.transformer_backbone_kwargs.max_position_embeddings={cell_set_len}"]
(fold_dir / "model_overrides.txt").write_text(" ".join(ov))
print("  model overrides ->", fold_dir / "model_overrides.txt")
PY

  echo "[3/5] fold_$f: state tx train (fine-tune from expanded ST-SE-Tahoe checkpoint)..."
  RUN_OUT="$FT_DIR/runs"; NAME="op3_ft_k${K}_fold$f"
  run "$STATE_CLI" tx train \
    data.kwargs.toml_config_path="$FOLD_DIR/config.toml" \
    data.kwargs.embed_key=X_state data.kwargs.output_space=embedding \
    data.kwargs.pert_col=drugname_drugconc data.kwargs.cell_type_key=cell_type data.kwargs.batch_col=sample \
    data.kwargs.perturbation_features_file="$FOLD_DIR/pert_features.pt" \
    data.kwargs.num_workers=4 \
    model=state $(cat "$FOLD_DIR/model_overrides.txt") \
    model.kwargs.init_from="$FOLD_DIR/init_expanded.ckpt" \
    training.max_steps="$MAX_STEPS" training.lr="$LR" training.batch_size="$BATCH" \
    training.val_freq=500 training.ckpt_every_n_steps=500 training.wandb_track=false \
    use_wandb=false output_dir="$RUN_OUT" name="$NAME" overwrite=false

  echo "[4/5] fold_$f: zero-shot inference on the fold's test drugs with the fine-tuned model..."
  run "$PY" - "$FT_DIR/op3_dmso_se_smp1495.h5ad" << 'PY'
import sys, anndata as ad
a = ad.read_h5ad("data/state_cache/op3_dmso_se.h5ad"); a.obs["sample"] = "smp_1495"; a.write_h5ad(sys.argv[1])
PY
  run "$STATE_CLI" tx infer \
    --model-dir "$RUN_OUT/$NAME" --checkpoint "$RUN_OUT/$NAME/checkpoints/final.ckpt" \
    --adata "$FT_DIR/op3_dmso_se_smp1495.h5ad" --embed-key X_state \
    --pert-col drugname_drugconc --celltype-col cell_type --batch-col sample --control-pert "$CTRL_PERT" \
    --tsv "$FOLD_DIR/test_perts.tsv" --seed 42 --output "$FT_DIR/op3_state_ft_fold$f.h5ad"
done

echo "[5/5] Scoring fine-tuned predictions in native X_state (18 overlap drugs only; 08c protocol via 18b)..."
# Each fold file holds only that fold's test drugs; 18b scores whatever (cell_type, drug) pairs are present.
FOLD_TAGS=$(for f in $FOLDS; do printf "%s," "$f"; done); FOLD_TAGS="${FOLD_TAGS%,}"
run "$PY" scripts/18b_score_state_batch_ablation.py --ablation_dir "$FT_DIR" --pattern "op3_state_ft_fold{tag}.h5ad" \
  --covariates "$FOLD_TAGS" --output results/summary_state_finetune_op3.json
echo "=== STATE_FINETUNE_SCAFFOLD_COMPLETE (fine-tuned per-fold X_state scores in results/summary_state_finetune_op3.json) ==="
