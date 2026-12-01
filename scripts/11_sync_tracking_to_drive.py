#!/usr/bin/env python3
"""
Copy the AI3 experiment-tracking store to Google Drive (or any folder).

Colab VMs are ephemeral: the MLflow store lives in /content unless it is copied
out. This performs a *consistent* copy, so a run that is still finishing cannot
corrupt the database:

  * mlflow.db   -> copied through the SQLite backup API (never a raw file copy)
  * mlartifacts -> copied tree (logged artifacts: metrics JSON, curves, CSV/XLSX)
  * manifests   -> per-run manifests (the join key: mlflow run -> HF revision -> git SHA)

Usage
-----
    python scripts/11_sync_tracking_to_drive.py
    python scripts/11_sync_tracking_to_drive.py --source . --dest "G:/My Drive/AI_3_BotoGuard/tracking"
    python scripts/11_sync_tracking_to_drive.py --manifests-only

Defaults: --source <repo root>, --dest $AI3_TRACKING_DEST or
          G:/My Drive/AI_3_BotoGuard/tracking

Then inspect the runs with:
    mlflow ui --backend-store-uri "sqlite:///G:/My Drive/AI_3_BotoGuard/tracking/mlflow.db"
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = Path(os.environ.get("AI3_TRACKING_DEST", r"G:/My Drive/AI_3_BotoGuard/tracking"))


def copy_sqlite(src: Path, dest: Path) -> int:
    """Consistent copy of a live SQLite database via the backup API."""
    if not src.exists():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_suffix(dest.suffix + ".tmp")
    if staging.exists():
        staging.unlink()
    source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    try:
        target = sqlite3.connect(str(staging))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    staging.replace(dest)
    return dest.stat().st_size


def copy_tree(src: Path, dest: Path) -> tuple[int, int]:
    if not src.exists():
        return 0, 0
    files = 0
    total = 0
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, out)
        files += 1
        total += item.stat().st_size
    return files, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy the MLflow store + manifests to Drive.")
    parser.add_argument("--source", type=Path, default=ROOT, help="folder holding mlflow.db / mlartifacts / manifests")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="destination folder (e.g. the Drive mirror)")
    parser.add_argument("--manifests-only", action="store_true", help="skip the database and artifacts")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    dest = args.dest
    if not dest.exists():
        print(f"[WARN] destination does not exist: {dest}")
        try:
            dest.mkdir(parents=True, exist_ok=False)
            print(f"[OK] created {dest}")
        except Exception as exc:
            print(f"[ERROR] cannot create destination ({exc}); is Google Drive running?", file=sys.stderr)
            return 2

    print(f"source: {source}\ndest:   {dest}")

    if not args.manifests_only:
        db = source / "mlflow.db"
        if db.exists():
            size = copy_sqlite(db, dest / "mlflow.db")
            print(f"[OK] mlflow.db -> {size / 1024:.1f} KB (SQLite backup API)")
        else:
            print("[INFO] no mlflow.db at the source (nothing logged yet?)")

        files, total = copy_tree(source / "mlartifacts", dest / "mlartifacts")
        print(f"[OK] mlartifacts: {files} file(s), {total / 1024 / 1024:.2f} MB" if files else "[INFO] no mlartifacts/")

    files, total = copy_tree(source / "manifests", dest / "manifests")
    print(f"[OK] manifests: {files} file(s), {total / 1024:.1f} KB" if files else "[INFO] no manifests/")

    print("\ncompare runs:")
    print(f'  mlflow ui --backend-store-uri "sqlite:///{dest.as_posix()}/mlflow.db"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
