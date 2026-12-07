"""In-Domain Positive Control: CellGemma-E4B on a Tahoe-100M Cell-Line Slice (RTX A6000 48 GB).

Addresses PUBLICATION_PLAN.md section 2.2 ("your in-domain control also fails, so your pipeline may
be broken"): runs the EXACT same prompt / rollout / `OfficialExpressionDecoder` code path used for
OP3 (scripts/01 + 03 + src/models/cellgemma_extractor.py) on data CellGemma was trained for
(Tahoe-100M single-cell drug screen, `decoders/tahoe`), so the paper can state
"in-domain: works; cross-assay A549 (GDPx1): fails; cross-tissue PBMC (OP3): fails".

Pipeline
  1. Metadata from the HF dataset `vevotx/Tahoe-100M` (sample_metadata / drug_metadata /
     cell_line_metadata / gene_metadata parquet tables). Every column we rely on is asserted
     (`require_columns`) so a schema change FAILS LOUDLY instead of silently mis-scoring.
  2. Target slice: one cell line (default A549 = the line in CellGemma's own `controls_sample.json`
     Tahoe example AND our GDPx1 cross-assay line, which makes the in-domain vs cross-assay contrast
     a same-cell-line comparison) x the 18 OP3-overlap drugs (60 (drug,dose) Tahoe conditions from
     data/state_cache/matched_perts.json, 67 wells) + plate-matched DMSO_TF wells.
  3. Cells are read with pyarrow directly from the parquet shards through `HfFileSystem`
     (`--reader parquet_index`, default). Verified layout (2026-12): shards are plate-contiguous,
     every shard spans ~all 96 wells of its plate, each 1,000-row row group holds 2-3 `sample`s
     (rows sorted by sample) x ~50 cell lines, i.e. only ~6-7 cells of one line per well per row
     group. We therefore (a) index all 3,388 shards from their parquet FOOTERS only (row-group
     min/max `sample` statistics; one small range request per shard, threaded, resumable, cached in
     --cache_dir/shard_index.json) and (b) download only candidate row groups until each well has
     `--max_cells_per_sample` cells of the target line (default 500 -> ~25 GB for 95 wells; 0 =
     all cells = essentially the whole 337 GB table). `--reader datasets_stream` is the
     `datasets.load_dataset(..., streaming=True)` alternative from the Tahoe README; it is correct
     but streams the whole table, so it is guarded by `--max_stream_rows`.
  4. Pseudobulk per (sample = cell line x drug x dose x plate well): raw UMI sums over the 19,720-gene
     Tahoe decoder universe (order of `decoders/tahoe/mean_delta_global.json`), then the OP3 recipe
     from scripts/01_prepare_op3_benchmark.py: `log1p(counts / counts.sum() * 1e4)` on the
     pseudobulk restricted to the gene universe. Each well is also split into two random cell halves
     for a technical replicate ceiling.
  5. Prompts: official recipe (`build_cellgemma_prompt`): Source = top-1000 genes of the plate-matched
     DMSO control; Mean Global prediction = top-1000 of `max(0, ctrl + tahoe mean_delta_global)`;
     `Drug name` / `Drug SMILES` (drug_metadata.canonical_smiles) / `Concentration: {dose} uM`.
  6. 3x T=0.7 rollouts -> `decoders/tahoe` -> predicted LFC; truth = pseudobulk LFC vs plate DMSO.
  7. Scores with src/audit/diagnostics.py: Pearson delta all-genes & top-50 DEGs, uncentered AND
     model-centered (per-cell-line condition mean removed from pred and truth, exactly like 08c),
     plus the Mean-Shift baseline (`baseline - ctrl`), `decompose_prediction_variance`, and
     replicate ceilings (split-half technical ceiling via `estimate_donor_noise_ceiling`; plate
     replicate pairs when a (drug,dose) was profiled on >1 plate). Reported on both the 3,000 OP3
     evaluation genes (genes.json) and the full Tahoe universe.

Outputs
  results/summary_positive_control_tahoe.json
  results/tahoe_positive_control_<cell_line>.npz        (pred/true/baseline LFC matrices, keys)
  results/tahoe_positive_control_<cell_line>.rollouts.jsonl.gz
  data/tahoe_cache/{shard_index.json, pseudobulk_<CVCL>.npz, *.parquet}

Model-card reference numbers to reproduce "within tolerance" (Pearson delta, Tahoe):
  Unseen Pert./Cell 0.76 | Unseen Perturbation 0.56 | Unseen Cell Line 0.73 | Mean Shift 0.26-0.59.
  Our drugs are Tahoe TRAINING perturbations for CellGemma unless the author verifies otherwise,
  so expect the upper range; the cell line held-out status is NOT published in the model card.

Usage
  python scripts/17_positive_control_tahoe_gpu.py                       # A549, 18 overlap drugs
  python scripts/17_positive_control_tahoe_gpu.py --cell_line "HT-29" --index_only   # build index first
  python scripts/17_positive_control_tahoe_gpu.py --dry_run             # CPU smoke test, synthetic data
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit.diagnostics import (
    decompose_prediction_variance,
    estimate_donor_noise_ceiling,
    rowwise_pearson_delta,
)
from src.models.cellgemma_extractor import (
    CellGemmaConfig,
    CellGemmaPriorExtractor,
    OfficialExpressionDecoder,
    build_cellgemma_prompt,
    build_drug_perturbation_text,
)

LOG = logging.getLogger("posctrl17")
HF_REPO = "vevotx/Tahoe-100M"
DMSO_LABEL = "DMSO_TF"

# ---- Tahoe-100M schema we depend on (README, verified 2026-12). CHECK HERE IF COLUMNS CHANGE. ----
EXPR_COLS = ["genes", "expressions", "drug", "sample", "cell_line_id", "plate"]
SAMPLE_META_COLS = ["sample", "plate", "drug", "drugname_drugconc"]
DRUG_META_COLS = ["drug", "canonical_smiles"]
CELL_LINE_META_COLS = ["cell_name", "Cell_ID_Cellosaur"]
GENE_META_COLS = ["gene_symbol", "token_id"]


def require_columns(df: pd.DataFrame, cols: Sequence[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Tahoe-100M schema check FAILED for table '{table}': missing columns {missing}. "
            f"Present: {list(df.columns)}. Update the *_COLS constants at the top of this script."
        )


def parse_dose_um(pert_key: str) -> float:
    m = re.search(r",\s*([0-9.]+)\s*,\s*['\"]uM['\"]", str(pert_key))
    return float(m.group(1)) if m else float("nan")


def parse_drug_from_key(pert_key: str) -> str:
    m = re.search(r"\(\s*'([^']+)'", str(pert_key))
    return m.group(1).strip() if m else str(pert_key)


# ----------------------------------------------------------------------------------------------
# Decoder assets
# ----------------------------------------------------------------------------------------------
def load_tahoe_assets(args) -> Tuple[List[str], np.ndarray, OfficialExpressionDecoder]:
    local = Path(args.local_meta_dir) / "decoders" / "tahoe"
    if (local / "mean_delta_global.json").exists() and (local / "model.safetensors").exists():
        md_path, w_path = local / "mean_delta_global.json", local / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        md_path = Path(hf_hub_download(args.model_id, "decoders/tahoe/mean_delta_global.json"))
        w_path = Path(hf_hub_download(args.model_id, "decoders/tahoe/model.safetensors"))
    md = json.loads(md_path.read_text())
    genes = [g.upper() for g in md.keys()]
    mean_delta = np.array([float(v) for v in md.values()], dtype=np.float32)
    dec = OfficialExpressionDecoder(12, (32, 32, 32)).load_pretrained(w_path)
    LOG.info("Tahoe decoder universe: %d genes (%s)", len(genes), md_path)
    return genes, mean_delta, dec


# ----------------------------------------------------------------------------------------------
# Metadata & target selection
# ----------------------------------------------------------------------------------------------
def load_metadata(args) -> Dict[str, pd.DataFrame]:
    from huggingface_hub import hf_hub_download

    out = {}
    for name in ("sample_metadata", "drug_metadata", "cell_line_metadata", "gene_metadata"):
        p = hf_hub_download(args.hf_repo, f"metadata/{name}.parquet", repo_type="dataset", cache_dir=args.hf_cache_dir)
        out[name] = pd.read_parquet(p)
    require_columns(out["sample_metadata"], SAMPLE_META_COLS, "sample_metadata")
    require_columns(out["drug_metadata"], DRUG_META_COLS, "drug_metadata")
    require_columns(out["cell_line_metadata"], CELL_LINE_META_COLS, "cell_line_metadata")
    require_columns(out["gene_metadata"], GENE_META_COLS, "gene_metadata")
    return out


def select_targets(args, meta: Dict[str, pd.DataFrame]) -> Dict:
    clm = meta["cell_line_metadata"]
    hit = clm[clm["cell_name"].astype(str).str.upper() == args.cell_line.upper()]
    if hit.empty:
        raise RuntimeError(f"Cell line '{args.cell_line}' not in cell_line_metadata.cell_name; examples: {sorted(clm['cell_name'].astype(str).unique())[:15]}")
    cvcl = str(hit["Cell_ID_Cellosaur"].iloc[0])

    sm = meta["sample_metadata"].copy()
    sm["dose_uM"] = sm["drugname_drugconc"].map(parse_dose_um)
    if args.drugs:
        wanted = {d.strip().lower() for d in args.drugs.split(",") if d.strip()}
        treated = sm[sm["drug"].astype(str).str.lower().isin(wanted)]
    else:
        pairs = json.loads(Path(args.overlap_json).read_text())
        pert_keys = {pk for _, pk in pairs}
        treated = sm[sm["drugname_drugconc"].isin(pert_keys)]
    doses = {float(d) for d in args.doses.split(",")}
    treated = treated[treated["dose_uM"].isin(doses)]
    keep_drugs = sorted(treated["drug"].astype(str).unique())[: args.max_drugs]
    treated = treated[treated["drug"].astype(str).isin(keep_drugs)]
    if treated.empty:
        raise RuntimeError("No treated Tahoe wells matched the requested drugs/doses.")
    plates = sorted(treated["plate"].astype(str).unique())
    dmso = sm[(sm["drug"].astype(str) == DMSO_LABEL) & (sm["plate"].astype(str).isin(plates))]
    if dmso.empty:
        raise RuntimeError(f"No {DMSO_LABEL} wells on plates {plates}; cannot build plate-matched controls.")
    LOG.info("Target slice: %s (%s) | %d drugs | %d treated wells | %d DMSO wells on %d plates",
             args.cell_line, cvcl, len(keep_drugs), len(treated), len(dmso), len(plates))
    return {"cvcl": cvcl, "treated": treated.reset_index(drop=True), "dmso": dmso.reset_index(drop=True),
            "plates": plates, "samples": sorted(set(treated["sample"]) | set(dmso["sample"]))}


# ----------------------------------------------------------------------------------------------
# Shard index & cell fetching (parquet row-group level)
# ----------------------------------------------------------------------------------------------
def _index_one_shard(hf_repo: str, shard: str) -> Tuple[str, str, List[List]]:
    """Footer-only: per row group record [rg, sample_min, sample_max]. Verified layout (2026-12):
    rows inside a row group are sorted by `sample` (2-3 wells per 1,000-row group), so the
    footer min/max statistics bound exactly which wells a row group can contain."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    pf = pq.ParquetFile(HfFileSystem().open(f"datasets/{hf_repo}/{shard}", "rb"))
    names = [f.name for f in pf.schema_arrow]
    missing = [c for c in EXPR_COLS if c not in names]
    if missing:
        raise RuntimeError(f"Tahoe expression shard {shard} lacks columns {missing}; schema={names}")
    md = pf.metadata
    cols = [md.row_group(0).column(j).path_in_schema for j in range(md.row_group(0).num_columns)]
    js, jp = cols.index("sample"), cols.index("plate")
    rgs = []
    for i in range(md.num_row_groups):
        st = md.row_group(i).column(js).statistics
        if st is None or not st.has_min_max:
            raise RuntimeError(f"{shard} row group {i} has no min/max statistics for `sample`; fall back to --reader datasets_stream.")
        rgs.append([i, str(st.min), str(st.max)])
    pst = md.row_group(0).column(jp).statistics
    plate0 = str(pst.min) if pst is not None and pst.has_min_max else ""
    return shard, plate0, rgs


def build_shard_index(args, target_plates: Sequence[str], index_path: Path) -> Dict:
    """shard -> {plate, rgs: [[rg, sample_min, sample_max], ...]} from parquet footers only
    (one small HTTP range request per shard, threaded). Resumable; cached to --cache_dir."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from huggingface_hub import HfApi

    idx = {"shards": {}}
    if index_path.exists():
        idx = json.loads(index_path.read_text())
    shards = sorted(t.path for t in HfApi().list_repo_tree(args.hf_repo, repo_type="dataset", path_in_repo="data") if t.path.endswith(".parquet"))
    if args.max_shards:
        shards = shards[: args.max_shards]
    todo = [s for s in shards if s not in idx["shards"]]
    LOG.info("Shard index: %d/%d shards already indexed; %d to go (%d workers)", len(idx["shards"]), len(shards), len(todo), args.index_workers)
    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=args.index_workers) as pool:
        futs = {pool.submit(_index_one_shard, args.hf_repo, s): s for s in todo}
        for fut in as_completed(futs):
            shard, plate0, rgs = fut.result()
            idx["shards"][shard] = {"plate": plate0, "rgs": rgs}
            n += 1
            if n % 50 == 0 or n == len(todo):
                index_path.write_text(json.dumps(idx))
                LOG.info("  indexed %d/%d shards (%.1f min)", n, len(todo), (time.time() - t0) / 60)
    index_path.write_text(json.dumps(idx))
    return idx


def candidate_row_groups(index: Dict, samples: Sequence[str]) -> Dict[Tuple[str, int], List[str]]:
    """(shard, rg) -> target wells whose id lies within the row group's [min, max] sample range.
    `smp_NNNN` ids are fixed-width so lexicographic order == numeric order."""
    out: Dict[Tuple[str, int], List[str]] = {}
    for shard, info in index["shards"].items():
        for rg, s_min, s_max in info["rgs"]:
            hits = [s for s in samples if s_min <= s <= s_max]
            if hits:
                out[(shard, int(rg))] = hits
    return out


class PseudobulkAccumulator:
    """Sums raw UMIs per sample over the decoder gene universe, with a random 2-way cell split."""

    def __init__(self, n_genes: int, token_to_uidx: np.ndarray, samples: Sequence[str], cvcl: str, cap: int, seed: int):
        self.token_to_uidx = token_to_uidx
        self.cvcl = cvcl
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.full = {s: np.zeros(n_genes, dtype=np.float64) for s in samples}
        self.half = {s: np.zeros((2, n_genes), dtype=np.float64) for s in samples}
        self.n_cells = {s: 0 for s in samples}

    def needs(self, sample: str) -> bool:
        return sample in self.full and (self.cap <= 0 or self.n_cells[sample] < self.cap)

    def add_cells(self, samples: Sequence[str], cell_lines: Sequence[str], genes: Sequence[Sequence[int]], exprs: Sequence[Sequence[float]]) -> int:
        added = 0
        for s, cl, g, e in zip(samples, cell_lines, genes, exprs):
            s = str(s)
            if str(cl) != self.cvcl or not self.needs(s):
                continue
            g_arr = np.asarray(g[1:], dtype=np.int64)  # README: first entry is a CLS marker token
            e_arr = np.asarray(e[1:], dtype=np.float64)
            ok = (g_arr >= 0) & (g_arr < len(self.token_to_uidx))
            u = self.token_to_uidx[g_arr[ok]]
            keep = u >= 0
            vec = np.zeros(self.full[s].shape[0], dtype=np.float64)
            np.add.at(vec, u[keep], e_arr[ok][keep])
            self.full[s] += vec
            self.half[s][int(self.rng.integers(0, 2))] += vec
            self.n_cells[s] += 1
            added += 1
        return added


def fetch_pseudobulks_parquet(args, targets: Dict, acc: PseudobulkAccumulator, index: Dict) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rg_to_samples = candidate_row_groups(index, targets["samples"])
    covered = {s for ss in rg_to_samples.values() for s in ss}
    missing = [s for s in targets["samples"] if s not in covered]
    if missing:
        LOG.warning("%d target wells not covered by any indexed row group (index incomplete?): %s", len(missing), missing[:8])
    LOG.info("Fetching up to %d candidate row groups (~%.1f GB) covering %d wells; stops per well at --max_cells_per_sample=%d ...",
             len(rg_to_samples), len(rg_to_samples) * 3.3 / 1024, len(covered), args.max_cells_per_sample)
    t0 = time.time()
    open_files: Dict[str, "pq.ParquetFile"] = {}
    for n, ((shard, rg), s_list) in enumerate(sorted(rg_to_samples.items()), 1):
        if not any(acc.needs(s) for s in s_list):
            continue
        if shard not in open_files:
            open_files = {shard: pq.ParquetFile(fs.open(f"datasets/{args.hf_repo}/{shard}", "rb"))}
        tbl = open_files[shard].read_row_group(rg, columns=["genes", "expressions", "sample", "cell_line_id"])
        acc.add_cells(tbl.column("sample").to_pylist(), tbl.column("cell_line_id").to_pylist(),
                      tbl.column("genes").to_pylist(), tbl.column("expressions").to_pylist())
        if n % 20 == 0:
            LOG.info("  row groups %d/%d | cells so far %d | %.1f min", n, len(rg_to_samples), sum(acc.n_cells.values()), (time.time() - t0) / 60)


def fetch_pseudobulks_datasets_stream(args, targets: Dict, acc: PseudobulkAccumulator) -> None:
    """README-style streaming fallback (slow: scans the whole 95M-row table)."""
    from datasets import load_dataset

    ds = load_dataset(args.hf_repo, split="train", streaming=True)
    wanted = set(targets["samples"])
    n_rows = 0
    for batch in ds.iter(batch_size=1000):
        missing = [c for c in EXPR_COLS if c not in batch]
        if missing:
            raise RuntimeError(f"Tahoe streaming rows lack columns {missing}; keys={list(batch.keys())}")
        n_rows += len(batch["sample"])
        if any(s in wanted for s in batch["sample"]):
            acc.add_cells(batch["sample"], batch["cell_line_id"], batch["genes"], batch["expressions"])
        if all(not acc.needs(s) for s in wanted) or (args.max_stream_rows and n_rows >= args.max_stream_rows):
            break
        if n_rows % 200000 == 0:
            LOG.info("  streamed %d rows; cells captured %d", n_rows, sum(acc.n_cells.values()))


# ----------------------------------------------------------------------------------------------
# Mock extractor for --dry_run (no weights, no GPU)
# ----------------------------------------------------------------------------------------------
class MockExtractor:
    def __init__(self, genes: Sequence[str], seed: int):
        self.genes = list(genes)
        self.rng = np.random.default_rng(seed)

    def generate_official_rollouts_batched(self, prompts, num_rollouts=3, temperature=0.7, max_new_tokens=2048):
        out = []
        for _ in prompts:
            rl = []
            for _ in range(num_rollouts):
                picks = self.rng.choice(len(self.genes), size=min(40, len(self.genes)), replace=False)
                rl.append(" ".join(("+" if i % 2 == 0 else "-") + self.genes[p] for i, p in enumerate(picks)))
            out.append(rl)
        return out


# ----------------------------------------------------------------------------------------------
def normalize_log_cp10k(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    return np.log1p(counts / max(float(counts.sum()), 1.0) * 1e4).astype(np.float32)


def score_block(pred: np.ndarray, true: np.ndarray, base_pred: np.ndarray) -> Dict[str, float]:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = true - true.mean(axis=0, keepdims=True)
    out = {
        "n_conditions": int(pred.shape[0]),
        "cellgemma_uncentered_all": float(rowwise_pearson_delta(pred, true, 0).mean()),
        "cellgemma_uncentered_top50": float(rowwise_pearson_delta(pred, true, 50).mean()),
        "cellgemma_centered_all": float(rowwise_pearson_delta(pc, tc, 0).mean()),
        "cellgemma_centered_top50": float(rowwise_pearson_delta(pc, tc, 50).mean()),
        "mean_shift_baseline_uncentered_all": float(rowwise_pearson_delta(base_pred, true, 0).mean()),
        "mean_shift_baseline_uncentered_top50": float(rowwise_pearson_delta(base_pred, true, 50).mean()),
    }
    if pred.shape[0] >= 3:
        out["variance_decomposition"] = decompose_prediction_variance(pred, true, top_de_k=50)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CellGemma in-domain positive control on a Tahoe-100M cell line.")
    p.add_argument("--cell_line", default="A549", help="cell_line_metadata.cell_name (A549 = CellGemma's own Tahoe example + our GDPx1 line).")
    p.add_argument("--drugs", default="", help="Comma list of Tahoe `drug` names; default = 18 OP3-overlap drugs via --overlap_json.")
    p.add_argument("--overlap_json", default="data/state_cache/matched_perts.json")
    p.add_argument("--doses", default="0.05,0.5,5.0")
    p.add_argument("--max_drugs", type=int, default=30)
    p.add_argument("--hf_repo", default=HF_REPO)
    p.add_argument("--hf_cache_dir", default=None)
    p.add_argument("--cache_dir", default="data/tahoe_cache")
    p.add_argument("--reader", choices=["parquet_index", "datasets_stream"], default="parquet_index")
    p.add_argument("--max_shards", type=int, default=0, help="Debug: index only the first N shards.")
    p.add_argument("--index_workers", type=int, default=8, help="Threads for footer-only shard indexing.")
    p.add_argument("--max_stream_rows", type=int, default=20_000_000)
    p.add_argument("--max_cells_per_sample", type=int, default=500,
                   help="Cells of the target line per well (0 = all). A well's cells are spread over ALL ~240 shards of "
                        "its plate (~6-7 cells/line/well per 1,000-row group), so 500 cells ~ 75 row groups ~ 250 MB per "
                        "well; 95 wells ~ 25 GB. 0 would download essentially the whole 337 GB table.")
    p.add_argument("--min_cells", type=int, default=20)
    p.add_argument("--index_only", action="store_true")
    p.add_argument("--benchmark_dir", default="benchmarks/op3_pbmc")
    p.add_argument("--model_id", default="google/cellgemma-e4b")
    p.add_argument("--local_meta_dir", default="data/cellgemma_meta")
    p.add_argument("--load_mode", choices=["bf16", "bf16_offload", "4bit"], default="bf16")
    p.add_argument("--num_rollouts", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--gen_batch_size", type=int, default=8)
    p.add_argument("--checkpoint_every", type=int, default=16)
    p.add_argument("--output_json", default="results/summary_positive_control_tahoe.json")
    p.add_argument("--output_npz", default=None, help="Default results/tahoe_positive_control_<cell_line>.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mock_model", action="store_true", help="Random +/-GENE rollouts instead of CellGemma (debug).")
    p.add_argument("--dry_run", action="store_true", help="CPU smoke test on synthetic Tahoe-shaped data; no network, no weights.")
    return p.parse_args()


def make_synthetic_tahoe(args, tahoe_genes: List[str], op3_genes: List[str], seed: int) -> Tuple[Dict[str, pd.DataFrame], Dict[str, list]]:
    """Dry-run stand-in with the real column names: 2 plates, 2 DMSO + 2-3 treated wells each."""
    rng = np.random.default_rng(seed)
    universe = [g for g in op3_genes if g in set(tahoe_genes)][:300] or tahoe_genes[:300]
    universe = universe + [g for g in tahoe_genes if g not in set(universe)][:100]
    gene_meta = pd.DataFrame({"gene_symbol": universe, "token_id": np.arange(3, 3 + len(universe))})
    cell_line_meta = pd.DataFrame({"cell_name": ["A549", "HT-29"], "Cell_ID_Cellosaur": ["CVCL_0023", "CVCL_0320"]})
    drug_meta = pd.DataFrame({"drug": ["Belinostat", "Trametinib", "Flutamide"],
                              "canonical_smiles": ["O=C(NO)/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1", "CC(=O)Nc1cccc(N2C(=O)N(C)c3c(C(=O)Nc4cc(I)ccc4F)cc(N(C)C(=O)N3)c2=O)c1", "CC(C)C(=O)Nc1ccc([N+](=O)[O-])c(C(F)(F)F)c1"]})
    rows = [("smp_A", "plate1", DMSO_LABEL, "[('DMSO_TF', 0.0, 'uM')]"), ("smp_B", "plate1", DMSO_LABEL, "[('DMSO_TF', 0.0, 'uM')]"),
            ("smp_C", "plate1", "Belinostat", "[('Belinostat', 0.5, 'uM')]"), ("smp_D", "plate1", "Trametinib", "[('Trametinib', 0.05, 'uM')]"),
            ("smp_E", "plate2", DMSO_LABEL, "[('DMSO_TF', 0.0, 'uM')]"), ("smp_F", "plate2", DMSO_LABEL, "[('DMSO_TF', 0.0, 'uM')]"),
            ("smp_G", "plate2", "Trametinib", "[('Trametinib', 0.05, 'uM')]"), ("smp_H", "plate2", "Flutamide", "[('Flutamide', 5.0, 'uM')]")]
    sample_meta = pd.DataFrame(rows, columns=["sample", "plate", "drug", "drugname_drugconc"])
    cells = {"sample": [], "cell_line_id": [], "genes": [], "expressions": []}
    base = rng.gamma(0.5, 2.0, size=len(universe))
    for s, _, drug, _ in rows:
        for _ in range(30):
            for cl in ("CVCL_0023", "CVCL_0320"):
                lam = base * (1.5 if (drug != DMSO_LABEL and rng.random() < 0.3) else 1.0)
                counts = rng.poisson(lam)
                nz = np.where(counts > 0)[0]
                cells["sample"].append(s); cells["cell_line_id"].append(cl)
                cells["genes"].append([0] + (nz + 3).tolist()); cells["expressions"].append([0.0] + counts[nz].astype(float).tolist())
    return {"sample_metadata": sample_meta, "drug_metadata": drug_meta, "cell_line_metadata": cell_line_meta, "gene_metadata": gene_meta}, cells


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import torch

    if args.dry_run:
        args.mock_model = True
        tmp = tempfile.mkdtemp(prefix="posctrl17_dry_")
        args.cache_dir = str(Path(tmp) / "cache")
        args.output_json = str(Path(tmp) / "summary_positive_control_tahoe.json")
        args.max_cells_per_sample, args.num_rollouts = 0, 2
        LOG.info("DRY RUN -> outputs under %s", tmp)
    elif not args.mock_model and not torch.cuda.is_available():
        LOG.warning("No CUDA GPU detected; the real bf16 model will be extremely slow on CPU.")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tahoe_genes, mean_delta, decoder = load_tahoe_assets(args)
    op3_genes = [g.upper() for g in json.loads((Path(args.benchmark_dir) / "genes.json").read_text())]

    # ---- metadata & targets ----
    if args.dry_run:
        meta, synth_cells = make_synthetic_tahoe(args, tahoe_genes, op3_genes, args.seed)
        for name, cols in (("sample_metadata", SAMPLE_META_COLS), ("drug_metadata", DRUG_META_COLS),
                           ("cell_line_metadata", CELL_LINE_META_COLS), ("gene_metadata", GENE_META_COLS)):
            require_columns(meta[name], cols, name)
        args.drugs = "Belinostat,Trametinib,Flutamide"
        tahoe_genes = meta["gene_metadata"]["gene_symbol"].tolist()
        mean_delta = mean_delta[: len(tahoe_genes)] if len(mean_delta) >= len(tahoe_genes) else np.zeros(len(tahoe_genes), dtype=np.float32)
    else:
        meta = load_metadata(args)
    targets = select_targets(args, meta)
    cvcl = targets["cvcl"]

    gm = meta["gene_metadata"]
    sym_to_uidx = {g: i for i, g in enumerate(tahoe_genes)}
    tok_ids = gm["token_id"].to_numpy(dtype=np.int64)
    token_to_uidx = np.full(int(tok_ids.max()) + 1, -1, dtype=np.int64)
    for tid, sym in zip(tok_ids, gm["gene_symbol"].astype(str).str.upper()):
        if sym in sym_to_uidx:
            token_to_uidx[tid] = sym_to_uidx[sym]
    LOG.info("Mapped %d/%d Tahoe decoder genes to gene_metadata token ids.", int((token_to_uidx >= 0).sum()), len(tahoe_genes))
    eval_idx = np.array([sym_to_uidx[g] for g in op3_genes if g in sym_to_uidx], dtype=np.int64)
    LOG.info("OP3 evaluation genes present in Tahoe universe: %d/%d", len(eval_idx), len(op3_genes))
    if len(eval_idx) == 0:
        raise RuntimeError("No OP3 evaluation genes map into the Tahoe decoder universe.")

    # ---- pseudobulks (cached) ----
    pb_path = cache_dir / f"pseudobulk_{cvcl}.npz"
    acc = PseudobulkAccumulator(len(tahoe_genes), token_to_uidx, targets["samples"], cvcl, args.max_cells_per_sample, args.seed)
    if pb_path.exists():
        z = np.load(pb_path, allow_pickle=True)
        for i, s in enumerate(z["samples"]):
            if str(s) in acc.full:
                acc.full[str(s)] = z["counts_full"][i].astype(np.float64)
                acc.half[str(s)] = z["counts_half"][i].astype(np.float64)
                acc.n_cells[str(s)] = int(z["n_cells"][i])
        LOG.info("Loaded cached pseudobulks for %d wells from %s", len(z["samples"]), pb_path)
    todo = [s for s in targets["samples"] if acc.n_cells[s] == 0]
    if todo:
        if args.dry_run:
            acc.add_cells(synth_cells["sample"], synth_cells["cell_line_id"], synth_cells["genes"], synth_cells["expressions"])
        elif args.reader == "parquet_index":
            index = build_shard_index(args, targets["plates"], cache_dir / "shard_index.json")
            if args.index_only:
                LOG.info("--index_only: shard index written; exiting.")
                return
            fetch_pseudobulks_parquet(args, targets, acc, index)
        else:
            fetch_pseudobulks_datasets_stream(args, targets, acc)
        samples = sorted(acc.full)
        np.savez_compressed(pb_path, samples=np.array(samples, dtype=object),
                            counts_full=np.stack([acc.full[s] for s in samples]).astype(np.float32),
                            counts_half=np.stack([acc.half[s] for s in samples]).astype(np.float32),
                            n_cells=np.array([acc.n_cells[s] for s in samples]), genes=np.array(tahoe_genes, dtype=object), cvcl=np.array([cvcl], dtype=object))
        LOG.info("Saved pseudobulks -> %s", pb_path)
    low = {s: n for s, n in acc.n_cells.items() if n < args.min_cells}
    if low:
        LOG.warning("%d wells have < %d %s cells and are dropped: %s", len(low), args.min_cells, cvcl, dict(list(low.items())[:10]))

    # ---- normalise, plate-matched controls, truth LFC, prompts ----
    sm = meta["sample_metadata"].set_index("sample")
    dmso_by_plate: Dict[str, List[str]] = {}
    for s in targets["dmso"]["sample"]:
        if acc.n_cells[s] >= args.min_cells:
            dmso_by_plate.setdefault(str(sm.loc[s, "plate"]), []).append(s)
    ctrl_plate = {p: np.mean([normalize_log_cp10k(acc.full[s]) for s in ss], axis=0) for p, ss in dmso_by_plate.items()}
    ctrl_half = {p: np.stack([np.mean([normalize_log_cp10k(acc.half[s][h]) for s in ss], axis=0) for h in (0, 1)]) for p, ss in dmso_by_plate.items()}
    drug_smiles = dict(zip(meta["drug_metadata"]["drug"].astype(str), meta["drug_metadata"]["canonical_smiles"].astype(str)))

    conds = []
    for _, r in targets["treated"].iterrows():
        s, plate = str(r["sample"]), str(r["plate"])
        if acc.n_cells[s] < args.min_cells:
            continue
        if plate not in ctrl_plate:
            LOG.warning("Well %s on %s has no usable DMSO control on that plate; skipped.", s, plate)
            continue
        drug = str(r["drug"])
        smi = drug_smiles.get(drug, "")
        if not smi or smi.lower() == "nan":
            LOG.warning("No canonical_smiles for drug '%s'; prompt will carry an empty SMILES.", drug)
            smi = ""
        dose = float(r["dose_uM"])
        ctrl = ctrl_plate[plate]
        base = np.maximum(0.0, ctrl + mean_delta).astype(np.float32)
        expr = normalize_log_cp10k(acc.full[s])
        prompt = build_cellgemma_prompt(build_drug_perturbation_text(drug, smi, dose), tahoe_genes, ctrl, base, top_k=1000)
        half_lfc = np.stack([normalize_log_cp10k(acc.half[s][h]) - ctrl_half[plate][h] for h in (0, 1)])
        conds.append({"key": f"{args.cell_line}__{drug}__{dose:g}uM__{plate}__{s}", "sample": s, "plate": plate, "drug": drug,
                      "dose_uM": dose, "n_cells": int(acc.n_cells[s]), "ctrl": ctrl, "base": base, "true_lfc": expr - ctrl,
                      "base_lfc": base - ctrl, "half_lfc": half_lfc, "prompt": prompt})
    if not conds:
        raise RuntimeError("No scorable treated wells after filtering.")
    LOG.info("%d scorable (drug, dose, plate) conditions; prompt length %d chars", len(conds), len(conds[0]["prompt"]))

    # ---- model rollouts (checkpointed) ----
    out_npz = Path(args.output_npz or f"results/tahoe_positive_control_{args.cell_line.replace(' ', '_')}.npz")
    if args.dry_run:
        out_npz = Path(args.output_json).with_name("tahoe_positive_control_dry.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out_npz.with_suffix(".partial.npz")
    roll_path = out_npz.with_name(out_npz.name.replace(".npz", ".rollouts.jsonl.gz"))
    n, g = len(conds), len(tahoe_genes)
    pred = np.zeros((n, g), dtype=np.float32)
    done = np.zeros(n, dtype=bool)
    rollouts: Dict[str, List[str]] = {}
    keys = [c["key"] for c in conds]
    if ckpt.exists():
        z = np.load(ckpt, allow_pickle=True)
        if list(z["keys"]) == keys:
            pred[:] = z["pred_lfc"]; done[:] = z["done_mask"]
            LOG.info("Resuming rollouts: %d/%d done", int(done.sum()), n)
    if roll_path.exists():
        with gzip.open(roll_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if line.strip():
                    o = json.loads(line); rollouts[o["sample_key"]] = o["rollouts"]
    ext = MockExtractor(tahoe_genes, args.seed) if args.mock_model else CellGemmaPriorExtractor(CellGemmaConfig(model_id=args.model_id, load_mode=args.load_mode)).load()
    pending = [i for i in range(n) if not done[i]]
    t0 = time.time()
    for b in range(0, len(pending), args.gen_batch_size):
        js = pending[b : b + args.gen_batch_size]
        outs = ext.generate_official_rollouts_batched([conds[j]["prompt"] for j in js], num_rollouts=args.num_rollouts,
                                                      temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        for j, texts in zip(js, outs):
            rollouts[keys[j]] = texts
            pred[j] = np.mean([decoder.reconstruct_from_text(t, tahoe_genes, conds[j]["ctrl"], conds[j]["base"])[1] for t in texts], axis=0)
            done[j] = True
        rate = (b + len(js)) / max(time.time() - t0, 1e-3)
        LOG.info("  rollouts [%d/%d] %.2f prompts/s ETA %.1f min", int(done.sum()), n, rate, (n - int(done.sum())) / max(rate, 1e-6) / 60)
        if (b + len(js)) % args.checkpoint_every < args.gen_batch_size or int(done.sum()) == n:
            np.savez_compressed(ckpt, keys=np.array(keys, dtype=object), pred_lfc=pred, done_mask=done)
            with gzip.open(roll_path, "wt", encoding="utf-8") as gz:
                for k_str, r_list in rollouts.items():
                    gz.write(json.dumps({"sample_key": k_str, "rollouts": r_list}) + "\n")

    # ---- scoring ----
    true = np.stack([c["true_lfc"] for c in conds]).astype(np.float32)
    base_pred = np.stack([c["base_lfc"] for c in conds]).astype(np.float32)
    results = {"gene_space": {}, "by_dose": {}, "replicate_ceiling": {}, "per_condition": []}
    for space, idx in (("op3_3000_eval_genes", eval_idx), ("tahoe_full_universe", np.arange(g))):
        results["gene_space"][space] = score_block(pred[:, idx], true[:, idx], base_pred[:, idx])
        results["by_dose"][space] = {}
        for dose in sorted({c["dose_uM"] for c in conds}):
            m = np.array([c["dose_uM"] == dose for c in conds])
            if m.sum() >= 2:
                results["by_dose"][space][f"{dose:g}uM"] = score_block(pred[m][:, idx], true[m][:, idx], base_pred[m][:, idx])
    # technical split-half ceiling (2 random cell halves per well, each vs matching DMSO half)
    halves = np.stack([c["half_lfc"] for c in conds], axis=1)  # (2, N, G)
    for space, idx in (("op3_3000_eval_genes", eval_idx), ("tahoe_full_universe", np.arange(g))):
        cr = estimate_donor_noise_ceiling(halves[:, :, idx], top_de_k=50)
        results["replicate_ceiling"][space] = {
            "type": "split_half_technical (2 random cell halves per well; centered residuals like OP3 donor ceiling)",
            "n_conditions": cr.n_compounds, "r_half_vs_half_all": cr.r_lodo_all, "r_half_vs_half_top50": cr.r_lodo_top50,
            "spearman_brown_oracle_all": cr.r_oracle_kdonor_all, "spearman_brown_oracle_top50": cr.r_oracle_kdonor_top50,
        }
    plate_pairs = []
    by_cond: Dict[Tuple[str, float], List[int]] = {}
    for i, c in enumerate(conds):
        by_cond.setdefault((c["drug"], c["dose_uM"]), []).append(i)
    for (drug, dose), ii in by_cond.items():
        for a in range(len(ii)):
            for b2 in range(a + 1, len(ii)):
                plate_pairs.append({"drug": drug, "dose_uM": dose, "plates": [conds[ii[a]]["plate"], conds[ii[b2]]["plate"]],
                                    "r_uncentered_all_op3genes": round(float(rowwise_pearson_delta(true[ii[a]][None, eval_idx], true[ii[b2]][None, eval_idx], 0)[0]), 4),
                                    "r_uncentered_top50_op3genes": round(float(rowwise_pearson_delta(true[ii[a]][None, eval_idx], true[ii[b2]][None, eval_idx], 50)[0]), 4)})
    results["replicate_ceiling"]["plate_replicate_pairs"] = {"n_pairs": len(plate_pairs), "mean_r_all": round(float(np.mean([p["r_uncentered_all_op3genes"] for p in plate_pairs])), 4) if plate_pairs else None,
                                                             "mean_r_top50": round(float(np.mean([p["r_uncentered_top50_op3genes"] for p in plate_pairs])), 4) if plate_pairs else None, "pairs": plate_pairs}
    r_all = rowwise_pearson_delta(pred[:, eval_idx], true[:, eval_idx], 0)
    r_50 = rowwise_pearson_delta(pred[:, eval_idx], true[:, eval_idx], 50)
    for i, c in enumerate(conds):
        results["per_condition"].append({"key": c["key"], "drug": c["drug"], "dose_uM": c["dose_uM"], "plate": c["plate"], "n_cells": c["n_cells"],
                                         "pearson_all_op3genes": round(float(r_all[i]), 4), "pearson_top50_op3genes": round(float(r_50[i]), 4),
                                         "n_rollout_tokens": [len(t.split()) for t in rollouts[c["key"]]]})
    summary = {
        "dataset": f"{args.hf_repo} | cell_line={args.cell_line} ({cvcl}) | drugs={sorted({c['drug'] for c in conds})}",
        "model": "mock" if args.mock_model else f"{args.model_id} ({args.load_mode}) + decoders/tahoe",
        "n_conditions": n, "n_unique_drugs": len({c["drug"] for c in conds}), "n_plates": len({c["plate"] for c in conds}),
        "normalisation": "pseudobulk raw UMI sum over 19,720 Tahoe decoder genes -> log1p(CP10k) (scripts/01 recipe); plate-matched DMSO_TF control",
        "model_card_reference_pearson_delta": {"tahoe_unseen_pert_cell": 0.76, "tahoe_unseen_perturbation": 0.56, "tahoe_unseen_cell_line": 0.73, "tahoe_mean_shift_baseline": "0.26-0.59"},
        "results": results, "config": {a: getattr(args, a) for a in vars(args)},
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, indent=2, default=str))
    np.savez_compressed(out_npz, keys=np.array(keys, dtype=object), genes=np.array(tahoe_genes, dtype=object), op3_eval_gene_idx=eval_idx,
                        pred_lfc=pred.astype(np.float16), true_lfc=true.astype(np.float16), mean_shift_baseline_lfc=base_pred.astype(np.float16),
                        drugs=np.array([c["drug"] for c in conds], dtype=object), doses=np.array([c["dose_uM"] for c in conds]),
                        plates=np.array([c["plate"] for c in conds], dtype=object), n_cells=np.array([c["n_cells"] for c in conds]))
    if ckpt.exists():
        ckpt.unlink()
    LOG.info("Saved %s and %s", args.output_json, out_npz)
    print(json.dumps({k: v for k, v in results["gene_space"].items()}, indent=2))


if __name__ == "__main__":
    main()
