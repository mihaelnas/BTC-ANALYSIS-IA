#!/usr/bin/env python3
"""
Publish the trained model and its Model Card to the Hugging Face Model Hub.

Usage:
    hf auth login
    python scripts/publish_model.py --repo-id <user>/lob-predictor-btcusdt --dry-run
    python scripts/publish_model.py --repo-id <user>/lob-predictor-btcusdt

The repository id can also be set with the HF_MODEL_REPO environment variable.
Run it again after each new training to publish a new version.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from huggingface_hub import CommitOperationAdd, HfApi

from config.settings import DOCS_DIR, MODELS_DIR

PLACEHOLDER = "<utilisateur>/lob-predictor-btcusdt"


def collect_files(repo_id: str, models_dir: Path, card_path: Path) -> dict[str, bytes]:
    """Return the files to upload, keyed by their name in the repository."""
    sources = [models_dir / "lgbm_model.txt", models_dir / "lgbm_model.json", card_path]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Fichiers introuvables : {', '.join(missing)}")

    model, metadata, card = sources
    readme = card.read_text(encoding="utf-8").replace(PLACEHOLDER, repo_id)
    return {
        model.name: model.read_bytes(),
        metadata.name: metadata.read_bytes(),
        "README.md": readme.encode("utf-8"),
    }


def publish(repo_id: str, files: dict[str, bytes], message: str, private: bool) -> str:
    """Upload all files in a single commit and return its URL."""
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=content)
        for name, content in files.items()
    ]
    return api.create_commit(repo_id, operations, commit_message=message).commit_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish the model to Hugging Face")
    parser.add_argument("--repo-id", default=os.getenv("HF_MODEL_REPO"))
    parser.add_argument("--message", default="Publie une nouvelle version du modèle")
    parser.add_argument("--private", action="store_true", help="Create a private repository")
    parser.add_argument("--dry-run", action="store_true", help="List files without uploading")
    args = parser.parse_args()

    if not args.repo_id:
        parser.error("indiquez --repo-id ou la variable HF_MODEL_REPO")

    try:
        files = collect_files(args.repo_id, MODELS_DIR, DOCS_DIR / "model_card.md")
    except FileNotFoundError as exc:
        print(exc)
        return 1

    for name, content in files.items():
        print(f"{name} ({len(content) / 1024:.0f} Ko)")

    if args.dry_run:
        print("Essai à blanc : rien n'a été envoyé.")
        return 0

    print(publish(args.repo_id, files, args.message, args.private))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
