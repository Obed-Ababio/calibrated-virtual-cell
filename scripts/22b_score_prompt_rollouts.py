"""Score CellGemma rollouts (from scripts/22) on any bundle with the GDPx scorer (all 5 decoders, zero-shot + centered + k=64 retrained).

    python scripts/22b_score_prompt_rollouts.py --rollouts results/cellarity_cellgemma_bf16.rollouts.jsonl.gz \
        --bundle benchmarks/cellarity_primary --tag cellarity_primary --out results/summary_cellarity_primary_cellgemma.json
"""
from __future__ import annotations
import argparse, gzip, importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
spec = importlib.util.spec_from_file_location("s13", Path(__file__).resolve().parent / "13_score_ginkgo_complete.py"); s13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s13)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--rollouts", required=True); ap.add_argument("--bundle", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); b = Path(a.bundle)
    npz = next(iter(sorted(b.glob("*_lfc.npz")))); meta = b / "splits_and_ceiling.json"
    rmap = {}
    for l in gzip.open(a.rollouts, "rt", encoding="utf-8"):
        if l.strip():
            r = json.loads(l); rmap[r["prompt_id"]] = r["rollouts"]
    res = s13.score_cellgemma_dataset(a.tag, npz, meta, rmap)
    Path(a.out).write_text(json.dumps(res, indent=2, default=float)); print("->", a.out)


if __name__ == "__main__":
    main()
