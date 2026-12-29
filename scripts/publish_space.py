#!/usr/bin/env python3
"""
Publish the Gradio demo to a Hugging Face Space (free ZeroGPU hardware).

Usage:
    hf auth login
    python scripts/publish_space.py --space-id <user>/btc-lob-predictor \\
        --model-repo <user>/lob-predictor-btcusdt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def collect_files(root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Return local files keyed by their path in the Space repository."""
    files = {name: root / "space" / name for name in ("app.py", "requirements.txt", "README.md")}
    for package in ("config", "src"):
        for path in sorted((root / package).rglob("*.py")):
            files[path.relative_to(root).as_posix()] = path
    return files


def publish(space_id: str, model_repo: str, files: dict[str, Path]) -> str:
    """Create the Space if needed, set its model variable and upload the files."""
    api = HfApi()
    api.create_repo(
        space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        exist_ok=True,
    )
    api.add_space_variable(space_id, "HF_MODEL_REPO", model_repo)
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in files.items()
    ]
    api.create_commit(
        space_id, operations, repo_type="space", commit_message="Met à jour la démo"
    )
    return f"https://huggingface.co/spaces/{space_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the demo to a Hugging Face Space")
    parser.add_argument("--space-id", required=True)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--dry-run", action="store_true", help="List files without uploading")
    args = parser.parse_args()

    files = collect_files()
    print("\n".join(files))

    if args.dry_run:
        print("Essai à blanc : rien n'a été envoyé.")
        return

    print(publish(args.space_id, args.model_repo, files))


if __name__ == "__main__":
    main()
