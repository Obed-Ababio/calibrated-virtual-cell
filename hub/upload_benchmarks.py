"""Upload the benchmark bundles (+ card, croissant, datasheet, result summaries) to a Hugging Face dataset repo.

    HF_TOKEN=<write token> python hub/upload_benchmarks.py --repo Obed-Ababio/primary-tissue-perturbation-benchmarks
"""
import argparse, os, shutil, tempfile
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copytree(ROOT / "benchmarks", td / "benchmarks")
        shutil.copy(ROOT / "hub" / "README_dataset_card.md", td / "README.md")
        shutil.copy(ROOT / "benchmarks" / "croissant.json", td / "croissant.json")
        shutil.copy(ROOT / "docs" / "DATASHEET.md", td / "DATASHEET.md")
        (td / "results").mkdir()
        for f in (ROOT / "results").glob("summary_*.json"):
            shutil.copy(f, td / "results" / f.name)
        api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(td), commit_message="benchmark bundles + card + summaries")
    print("uploaded to", f"https://huggingface.co/datasets/{a.repo}")

if __name__ == "__main__":
    main()
