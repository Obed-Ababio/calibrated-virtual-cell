#!/usr/bin/env bash
# End-to-end Arc Institute STATE (SE-600M + ST-SE-Tahoe) zero-shot audit on OP3 primary human PBMCs.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
STATE_CLI=".venv/bin/state"
mkdir -p data/state_cache results

echo "[1/5] Downloading SE-600M and ST-SE-Tahoe zeroshot checkpoints from Hugging Face..."
"$PY" - << 'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

se_dir = snapshot_download(
    "arcinstitute/SE-600M",
    allow_patterns=["config.yaml", "se600m_epoch16.ckpt", "protein_embeddings.pt"],
)
st_dir = snapshot_download(
    "arcinstitute/ST-SE-Tahoe",
    allow_patterns=[
        "zeroshot/state_generalization_zeroshot_X_state/config.yaml",
        "zeroshot/state_generalization_zeroshot_X_state/data_module.torch",
        "zeroshot/state_generalization_zeroshot_X_state/checkpoints/final.ckpt",
        "zeroshot/state_generalization_zeroshot_X_state/*onehot*",
        "zeroshot/state_generalization_zeroshot_X_state/var_dims.pkl",
    ],
)
Path("data/state_cache/paths.json").write_text(json.dumps({
    "se_dir": se_dir,
    "st_dir": str(Path(st_dir) / "zeroshot/state_generalization_zeroshot_X_state"),
}, indent=2))
print("SE-600M:", se_dir)
print("ST-SE-Tahoe:", st_dir)
PY

SE_DIR=$("$PY" -c 'import json; print(json.load(open("data/state_cache/paths.json"))["se_dir"])')
ST_DIR=$("$PY" -c 'import json; print(json.load(open("data/state_cache/paths.json"))["st_dir"])')

echo "[2/5] Embedding 288 OP3 DMSO primary human PBMC wells with Arc SE-600M..."
"$STATE_CLI" emb transform \
  --model-folder "$SE_DIR" \
  --checkpoint "$SE_DIR/se600m_epoch16.ckpt" \
  --config "$SE_DIR/config.yaml" \
  --input benchmarks/op3_pbmc/op3_dmso_baseline.h5ad \
  --output data/state_cache/op3_dmso_se.h5ad \
  --embed-key X_state \
  --batch-size 32

echo "[3/5] Matching exact OP3 compounds in ST-SE-Tahoe pert_onehot_map.pt..."
"$PY" - << 'PY'
import json, pickle, torch
from pathlib import Path

paths = json.loads(Path("data/state_cache/paths.json").read_text())
st_dir = paths["st_dir"]
pmap = torch.load(f"{st_dir}/pert_onehot_map.pt", weights_only=False)
vdims = pickle.load(open(f"{st_dir}/var_dims.pkl", "rb"))
print("ST-SE-Tahoe gene_names count:", len(vdims["gene_names"]))

splits = json.loads(Path("benchmarks/op3_pbmc/splits_and_ceiling.json").read_text())
op3_drugs = {d.lower(): d for d in splits["unique_compounds"]}

exclude_sub = {"methylprednisolone", "fostamatinib"}
matched = []
for pkey in sorted(pmap.keys()):
    pk_low = str(pkey).lower()
    if any(ex in pk_low for ex in exclude_sub):
        continue
    for od_low, od_orig in op3_drugs.items():
        if len(od_low) >= 4 and (
            f"'{od_low}'" in pk_low
            or f"'{od_low} (" in pk_low
            or f"'{od_low} ditosylate" in pk_low
        ):
            matched.append((od_orig, str(pkey)))
            break

print(f"Exact matched OP3 drugs in ST-SE-Tahoe: {len(set(m[0] for m in matched))} unique drugs, {len(matched)} drug-dose entries")
with open("data/state_cache/matched_perts.tsv", "w") as f:
    f.write("perturbation\tnum_cells\n")
    for _, pk in matched:
        f.write(f"{pk}\t48\n")
Path("data/state_cache/matched_perts.json").write_text(json.dumps(matched, indent=2))
PY

echo "[4/5] Running Arc ST-SE-Tahoe zero-shot inference on OP3 primary human PBMCs..."
"$STATE_CLI" tx infer \
  --model-dir "$ST_DIR" \
  --checkpoint "$ST_DIR/checkpoints/final.ckpt" \
  --adata data/state_cache/op3_dmso_se.h5ad \
  --embed-key X_state \
  --pert-col drugname_drugconc \
  --celltype-col cell_type \
  --control-pert "[('DMSO_TF', 0.0, 'uM')]" \
  --tsv data/state_cache/matched_perts.tsv \
  --output data/state_cache/op3_state_zeroshot.h5ad

echo "[5/5] Extracting compact OP3-aligned LFC matrix & scoring multi-model audit..."
"$PY" - << 'PY'
import json
from pathlib import Path
import anndata as ad
import numpy as np

se_ad = ad.read_h5ad("data/state_cache/op3_dmso_se.h5ad")
np.savez_compressed(
    "results/op3_se600m_dmso_embeddings.npz",
    X_state=np.asarray(se_ad.obsm["X_state"], dtype=np.float32),
    cell_type=se_ad.obs["cell_type"].astype(str).to_numpy(dtype=object),
    donor_id=se_ad.obs["donor_id"].astype(str).to_numpy(dtype=object),
)

sim = ad.read_h5ad("data/state_cache/op3_state_zeroshot.h5ad")
X_sim = sim.X.toarray() if hasattr(sim.X, "toarray") else np.asarray(sim.X)
X_sim = X_sim.astype(np.float32)
print("Simulated AnnData shape:", sim.shape, "min/max/mean:", float(X_sim.min()), float(X_sim.max()), float(X_sim.mean()))

eval_genes = json.loads(Path("benchmarks/op3_pbmc/genes.json").read_text())
sim_var_map = {str(g).upper(): i for i, g in enumerate(sim.var_names)}
matched_idx = [sim_var_map.get(g.upper(), -1) for g in eval_genes]
valid_mask = np.array([i >= 0 for i in matched_idx], dtype=bool)
print(f"Mapped {int(valid_mask.sum())}/{len(eval_genes)} OP3 eval genes in STATE output!")

ctrl_label = "[('DMSO_TF', 0.0, 'uM')]"
matched_pairs = json.loads(Path("data/state_cache/matched_perts.json").read_text())
pk_to_drug = {pk: dr for dr, pk in matched_pairs}

cts = sorted(sim.obs["cell_type"].astype(str).unique())
keys, out_cts, out_drugs, out_pkeys, lfc_rows = [], [], [], [], []
for ct in cts:
    ct_m = (sim.obs["cell_type"].astype(str) == ct).to_numpy()
    c_m = ct_m & (sim.obs["drugname_drugconc"].astype(str) == ctrl_label).to_numpy()
    if c_m.sum() == 0:
        continue
    ctrl_vec_full = X_sim[c_m].mean(axis=0)
    for pk, dr in pk_to_drug.items():
        p_m = ct_m & (sim.obs["drugname_drugconc"].astype(str) == pk).to_numpy()
        if p_m.sum() == 0:
            continue
        delta_full = X_sim[p_m].mean(axis=0) - ctrl_vec_full
        vec3k = np.zeros(len(eval_genes), dtype=np.float32)
        for gi, si in enumerate(matched_idx):
            if si >= 0:
                vec3k[gi] = delta_full[si]
        keys.append(f"{ct}__{dr}__{pk}")
        out_cts.append(ct)
        out_drugs.append(dr)
        out_pkeys.append(pk)
        lfc_rows.append(vec3k)

np.savez_compressed(
    "results/op3_state_tahoe_zeroshot.npz",
    keys=np.array(keys, dtype=object),
    cell_types=np.array(out_cts, dtype=object),
    compounds=np.array(out_drugs, dtype=object),
    tahoe_pert_keys=np.array(out_pkeys, dtype=object),
    valid_gene_mask=valid_mask,
    lfc_matrix=np.asarray(lfc_rows, dtype=np.float32),
)
print(f"Saved results/op3_state_tahoe_zeroshot.npz with {len(keys)} predictions!")
PY

"$PY" scripts/08c_score_multimodel_audit.py
echo "=== LOCAL_STATE_AUDIT_COMPLETE ==="
