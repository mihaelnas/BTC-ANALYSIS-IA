#!/usr/bin/env python3
"""
Build and publish the static Space (Python runs in the visitor's browser).

Usage:
    python scripts/publish_static_space.py --model-repo <user>/lob-predictor-btcusdt --build-only
    python scripts/publish_static_space.py --model-repo <user>/lob-predictor-btcusdt \\
        --space-id <user>/btc-lob-predictor
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build(model_repo: str, output: Path, root: Path = PROJECT_ROOT) -> list[str]:
    """Assemble the Space folder and return the Python files the page loads."""
    sources = [root / "config" / name for name in ("__init__.py", "settings.py")]
    sources.append(root / "src" / "__init__.py")
    sources += sorted((root / "src" / "features").glob("*.py"))

    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    for name in ("index.html", "README.md", "predict.py"):
        shutil.copy(root / "space_static" / name, output / name)

    sample = root / "examples" / "sample_orderbook.parquet"
    if sample.exists():
        shutil.copy(sample, output / sample.name)

    files = ["predict.py"]
    for source in sources:
        relative = source.relative_to(root)
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, output / relative)
        files.append(relative.as_posix())

    config = {"model_repo": model_repo, "files": files}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the static Space")
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--space-id")
    parser.add_argument("--build-only", action="store_true", help="Build without uploading")
    args = parser.parse_args()

    output = PROJECT_ROOT / "build" / "space"
    build(args.model_repo, output)
    print(f"Space assemblé dans {output}")
    if args.build_only:
        return
    if not args.space_id:
        parser.error("--space-id est requis pour publier")

    api = HfApi()
    api.create_repo(args.space_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(repo_id=args.space_id, repo_type="space", folder_path=output)
    print(f"https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
