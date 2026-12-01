#!/usr/bin/env python3
"""
Download all project models specified in docs/RAG_INDEXING_EMBEDDING_SPEC.md
into models/ via the Hugging Face Hub API (models/ is gitignored).
"""

from __future__ import annotations

from pathlib import Path
import time
from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

MODELS = [
    ("BAAI/bge-reranker-v2-m3", MODELS_DIR / "bge-reranker-v2-m3"),
    ("Qwen/Qwen3.5-4B", MODELS_DIR / "Qwen3.5-4B"),
    ("google/gemma-4-E4B-it", MODELS_DIR / "gemma-4-E4B-it"),
]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, local_dir in MODELS:
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Downloading {repo_id} -> {local_dir} ===", flush=True)
        t0 = time.time()
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            ignore_patterns=["onnx/*", "imgs/*", "*.ot", "*.h5"],
        )
        dt = time.time() - t0
        total_gb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / (1024**3)
        print(f"Finished {repo_id}: {total_gb:.2f} GB in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
