"""Generic CellGemma-E4B rollout runner for any prompts jsonl (bf16, batched, resumable).

    python scripts/22_run_prompts_gpu.py --prompts benchmarks/cellarity_prompts_all.jsonl.gz \
        --out results/cellarity_cellgemma_bf16.rollouts.jsonl.gz --num_rollouts 3 --max_new_tokens 1024
--dry_run writes mock rollouts on CPU (no weights) so the downstream scorer can be exercised.
"""
from __future__ import annotations
import argparse, gzip, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--num_rollouts", type=int, default=3); ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--load_mode", default="bf16"); ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    recs = [json.loads(l) for l in gzip.open(a.prompts, "rt", encoding="utf-8") if l.strip()]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.jsonl"); done = {}
    if partial.exists():
        for l in partial.open():
            if l.strip():
                r = json.loads(l); done[r["prompt_id"]] = r
        print(f"resuming: {len(done)} prompts already done")
    todo = [r for r in recs if r["prompt_id"] not in done]
    if a.dry_run:
        rng = random.Random(0)
        genes = ["IL1B", "CXCL8", "FOS", "JUN", "MYC", "EGR1", "ISG15", "IFI6", "HSPA1A", "DDIT3"]
        gen = lambda prompts: [[" ".join(("+" if rng.random() < 0.5 else "-") + rng.choice(genes) for _ in range(20)) for _ in range(a.num_rollouts)] for _ in prompts]
    else:
        from src.models.cellgemma_extractor import CellGemmaConfig, CellGemmaPriorExtractor
        ext = CellGemmaPriorExtractor(CellGemmaConfig(load_mode=a.load_mode)).load()
        gen = lambda prompts: ext.generate_official_rollouts_batched(prompts, num_rollouts=a.num_rollouts, temperature=a.temperature, max_new_tokens=a.max_new_tokens)
    t0 = time.time()
    with partial.open("a") as pf:
        for s in range(0, len(todo), a.batch_size):
            batch = todo[s:s + a.batch_size]
            for r, ro in zip(batch, gen([r["wrapped_prompt"] for r in batch])):
                rec = {k: r[k] for k in ("prompt_id", "dataset", "sample_key", "cell_type", "compound")}; rec["rollouts"] = ro
                done[r["prompt_id"]] = rec; pf.write(json.dumps(rec) + "\n")
            pf.flush(); n = s + len(batch)
            if n % (a.batch_size * 4) == 0 or n == len(todo):
                el = time.time() - t0; print(f"  [{len(done)}/{len(recs)}] {n/max(el,1e-3):.2f} prompts/s | elapsed {el/60:.1f} min", flush=True)
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        for r in recs:
            gz.write(json.dumps(done[r["prompt_id"]]) + "\n")
    partial.unlink(missing_ok=True); print(f"saved {len(recs)} rollout records -> {out}")


if __name__ == "__main__":
    main()
