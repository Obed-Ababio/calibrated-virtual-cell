"""Ship the local STATE caches (needed by scripts/18*, 19*) to a PRIVATE HF dataset so GPU pods can download them.

    HF_TOKEN=<write token> python hub/upload_state_cache.py --repo Obed-Ababio/cvc-state-cache
Pods then run:  huggingface-cli download Obed-Ababio/cvc-state-cache --repo-type dataset --local-dir data/state_cache
"""
import argparse, os
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = ["op3_dmso_se.h5ad", "op3_dmso_se_batched.h5ad", "op3_overlap18_real_se.h5ad", "op3_overlap18_real.h5ad",
         "matched_perts.json", "matched_perts.tsv", "paths.json"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--include_zeroshot", action="store_true", help="also upload the 590 MB op3_state_zeroshot.h5ad")
    a = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    files = FILES + (["op3_state_zeroshot.h5ad"] if a.include_zeroshot else [])
    for f in files:
        p = ROOT / "data" / "state_cache" / f
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f, repo_id=a.repo, repo_type="dataset")
            print("uploaded", f, p.stat().st_size // 1_000_000, "MB")
        else:
            print("missing", f)

if __name__ == "__main__":
    main()
