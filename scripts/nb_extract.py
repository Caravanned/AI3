#!/usr/bin/env python3
"""
Summarize a Jupyter notebook without dumping its raw JSON.

A .ipynb is a JSON document whose bulk is usually stored outputs (base64 images,
streams, tracebacks). Reading or grepping it directly burns context and makes
edits risky, because the cell structure is buried in one long document. This
tool projects only what is needed and never prints base64 payloads.

Usage
-----
    python scripts/nb_extract.py notebooks/03_Run_Qwen35_4B_RAG.ipynb
    python scripts/nb_extract.py notebooks/ --stats
    python scripts/nb_extract.py notebooks/03_Run_Qwen35_4B_RAG.ipynb --cells 6-9 --full
    python scripts/nb_extract.py "Web Outputs/03_Run_Qwen35_4B_RAG.ipynb" --images
    python scripts/nb_extract.py notebooks/05_Evaluate_RAGAS_and_Judge.ipynb --outputs
    python scripts/nb_extract.py notebooks/05_Evaluate_RAGAS_and_Judge.ipynb --check
    python scripts/nb_extract.py notebooks/05_Evaluate_RAGAS_and_Judge.ipynb --strip-to out.ipynb

Modes
-----
    --outline     (default) one line per cell: index, kind, exec count, outputs
    --full        full source of the selected cells
    --stats       structural and hygiene summary
    --check       --stats, but exits non-zero when hygiene problems are found
    --json        machine-readable projection of the selected cells

Selection and output options
----------------------------
    --cells 0,2,5-9       cell indices to show (applies to outline/full/json)
    --kind code|markdown|raw   restrict to one cell type
    --outputs             include truncated stored output text
    --outputs-full        include full stored output text
    --images              list image outputs with their byte size
    --strip-to PATH       write a copy with outputs and exec counts cleared
    --validate            run nbformat.validate() and report problems

Exit codes: 0 ok, 1 hygiene problems found (--check), 2 unreadable notebook.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import nbformat

ROOT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_TRUNCATE = 300
IMAGE_MIMES = (
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/svg+xml",
    "image/webp",
)


# --------------------------------------------------------------------------- #
# Loading and projection helpers
# --------------------------------------------------------------------------- #
def load_notebook(path: Path, validate: bool = False) -> Any:
    """Read a notebook with nbformat; raise SystemExit on unreadable input."""
    try:
        nb = nbformat.read(str(path), as_version=4)
    except Exception as exc:  # noqa: BLE001 - surface the real reason to the user
        print(f"[ERROR] cannot read {path}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if validate:
        try:
            nbformat.validate(nb)
            print(f"[OK] {path.name}: schema valid")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {path.name}: schema problem: {exc}", file=sys.stderr)
    return nb


def cell_source(cell: Any) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def first_content_line(text: str) -> str:
    """First non-blank line, preferring code over comments for code cells."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "(empty)"
    return lines[0]


def image_size_bytes(cell: Any) -> int:
    total = 0
    for out in cell.get("outputs", []) or []:
        data = out.get("data") or {}
        for mime in IMAGE_MIMES:
            payload = data.get(mime)
            if not payload:
                continue
            if isinstance(payload, list):
                payload = "".join(payload)
            # base64 payload carries 4 chars per 3 bytes
            total += (len(payload) * 3) // 4
    return total


def output_kinds(cell: Any) -> list[str]:
    kinds: list[str] = []
    for out in cell.get("outputs", []) or []:
        kinds.append(out.get("output_type", "?"))
    return kinds


def output_text(cell: Any, limit: int | None) -> Iterable[str]:
    """Yield printable output text, never base64 payloads."""
    for out in cell.get("outputs", []) or []:
        kind = out.get("output_type")
        if kind == "stream":
            body = out.get("text", "")
        elif kind == "error":
            body = f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
        elif kind in ("execute_result", "display_data"):
            data = out.get("data") or {}
            plain = data.get("text/plain", "")
            body = "".join(plain) if isinstance(plain, list) else str(plain)
            if not body:
                got = [m for m in data if m in IMAGE_MIMES]
                body = f"<{got[0] if got else 'rich output'}>"
        else:
            body = ""
        body = "".join(body) if isinstance(body, list) else str(body)
        body = body.strip()
        if not body:
            continue
        if limit is not None and len(body) > limit:
            body = body[:limit] + f" ...[+{len(body) - limit} chars]"
        yield body


def parse_cell_spec(spec: str | None, total: int) -> list[int]:
    """Parse '0,3,7-9' into a sorted list of valid indices."""
    if not spec:
        return list(range(total))
    picked: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo_s, hi_s = chunk.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            picked.update(range(max(lo, 0), min(hi, total - 1) + 1))
        else:
            idx = int(chunk)
            if 0 <= idx < total:
                picked.add(idx)
    return sorted(picked)


def cell_label(cell: Any) -> str:
    kind = cell.get("cell_type", "?")
    exec_count = cell.get("execution_count")
    n_out = len(cell.get("outputs", []) or [])
    img_bytes = image_size_bytes(cell)
    bits = [f"{kind:<8}"]
    bits.append(f"exec={str(exec_count) if exec_count is not None else '-':<4}")
    bits.append(f"outs={n_out}")
    if img_bytes:
        bits.append(f"img={img_bytes / 1024:.0f}KB")
    return " ".join(bits)


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def render_outline(path: Path, nb: Any, indices: list[int], kind: str | None, args: argparse.Namespace) -> None:
    print(f"\n===== {path.name}  ({len(nb.cells)} cells, nbformat {nb.get('nbformat')}.{nb.get('nbformat_minor')}) =====")
    for idx in indices:
        cell = nb.cells[idx]
        if kind and cell.get("cell_type") != kind:
            continue
        line = first_content_line(cell_source(cell))
        print(f"[{idx:>3}] {cell_label(cell)} | {line[:110]}")
        if args.outputs or args.outputs_full:
            limit = None if args.outputs_full else OUTPUT_TRUNCATE
            for text in output_text(cell, limit):
                for out_line in text.splitlines() or [""]:
                    print("        | " + out_line[:160])


def render_full(path: Path, nb: Any, indices: list[int], kind: str | None, args: argparse.Namespace) -> None:
    print(f"\n===== {path.name}  ({len(nb.cells)} cells) =====")
    for idx in indices:
        cell = nb.cells[idx]
        if kind and cell.get("cell_type") != kind:
            continue
        print(f"\n----- cell {idx} | {cell_label(cell)} -----")
        print(cell_source(cell).rstrip())
        if args.outputs or args.outputs_full:
            limit = None if args.outputs_full else OUTPUT_TRUNCATE
            for text in output_text(cell, limit):
                print("  [out] " + text.replace("\n", "\n  [out] "))
        if args.images:
            size = image_size_bytes(cell)
            if size:
                print(f"  [img] {size / 1024:.1f} KB")


def print_stats(path: Path, nb: Any) -> dict[str, Any]:
    cells = nb.cells
    code = [c for c in cells if c.get("cell_type") == "code"]
    md = [c for c in cells if c.get("cell_type") == "markdown"]
    raw = [c for c in cells if c.get("cell_type") == "raw"]
    empty = [i for i, c in enumerate(cells) if not cell_source(c).strip()]
    unexecuted = [i for i, c in enumerate(code) if c.get("execution_count") is None]
    with_outputs = [i for i, c in enumerate(cells) if c.get("outputs")]
    images = [(i, image_size_bytes(c)) for i, c in enumerate(cells) if image_size_bytes(c)]
    exec_nums = [c.get("execution_count") for c in code if c.get("execution_count") is not None]
    out_of_order = exec_nums != sorted(exec_nums)
    ids = [c.get("id") for c in cells if c.get("id")]
    dup_ids = len(ids) != len(set(ids))
    src_chars = sum(len(cell_source(c)) for c in cells)

    stats = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "cells": len(cells),
        "code": len(code),
        "markdown": len(md),
        "raw": len(raw),
        "source_chars": src_chars,
        "empty_cells": empty,
        "unexecuted_code": unexecuted,
        "cells_with_outputs": len(with_outputs),
        "image_outputs": images,
        "out_of_order_exec": out_of_order,
        "duplicate_cell_ids": dup_ids,
        "executed": len(code) - len(unexecuted),
    }
    return stats


def render_stats(path: Path, nb: Any) -> list[str]:
    s = print_stats(path, nb)
    print(f"\n===== {path.name} =====")
    print(f"  size           {s['bytes'] / 1024:.1f} KB ({s['source_chars'] / 1024:.1f} KB of source)")
    print(f"  cells          {s['cells']}  (code {s['code']}, markdown {s['markdown']}, raw {s['raw']})")
    print(f"  executed       {s['executed']}/{s['code']} code cells have an execution_count")
    print(f"  outputs        {s['cells_with_outputs']} cell(s) carry stored output")
    if s["image_outputs"]:
        total = sum(b for _, b in s["image_outputs"])
        print(f"  images         {len(s['image_outputs'])} output(s), {total / 1024:.0f} KB")

    problems: list[str] = []
    if s["unexecuted_code"]:
        problems.append(f"{len(s['unexecuted_code'])} code cell(s) never executed: {s['unexecuted_code'][:12]}")
    if s["empty_cells"]:
        problems.append(f"{len(s['empty_cells'])} empty cell(s): {s['empty_cells'][:12]}")
    if s["out_of_order_exec"]:
        problems.append("execution_count values are out of order (cells ran out of sequence)")
    if s["duplicate_cell_ids"]:
        problems.append("duplicate cell ids")
    for p in problems:
        print(f"  [problem] {p}")
    if not problems:
        print("  hygiene        OK (all code cells executed, no empty cells, ordered execution)")
    return problems


def render_json(path: Path, nb: Any, indices: list[int], kind: str | None) -> None:
    payload = {"file": str(path), "nbformat": nb.get("nbformat"), "cells": []}
    for idx in indices:
        cell = nb.cells[idx]
        if kind and cell.get("cell_type") != kind:
            continue
        payload["cells"].append({
            "index": idx,
            "type": cell.get("cell_type"),
            "execution_count": cell.get("execution_count"),
            "outputs": output_kinds(cell),
            "image_bytes": image_size_bytes(cell),
            "source": cell_source(cell),
        })
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def strip_notebook(src: Path, dst: Path) -> None:
    """Write a copy with outputs and execution counts cleared."""
    nb = load_notebook(src)
    for cell in nb.cells:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    dst.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(dst))
    print(f"[OK] wrote output-free copy -> {dst} ({dst.stat().st_size / 1024:.1f} KB)")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def collect_targets(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if not p.is_absolute():
            p = (Path.cwd() / p) if (Path.cwd() / p).exists() else (ROOT_DIR / p)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.ipynb")))
        elif p.exists():
            paths.append(p)
        else:
            print(f"[ERROR] not found: {raw}", file=sys.stderr)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize Jupyter notebooks without dumping raw JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("targets", nargs="+", help="notebook file(s) or a directory of .ipynb")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--outline", action="store_true", help="one line per cell (default)")
    mode.add_argument("--full", action="store_true", help="print full cell source")
    mode.add_argument("--stats", action="store_true", help="structural and hygiene summary")
    mode.add_argument("--check", action="store_true", help="--stats with non-zero exit on problems")
    mode.add_argument("--json", action="store_true", help="machine-readable projection")
    parser.add_argument("--cells", default=None, help="cell indices, e.g. 0,2,5-9")
    parser.add_argument("--kind", default=None, choices=["code", "markdown", "raw"], help="restrict cell type")
    parser.add_argument("--outputs", action="store_true", help="include truncated stored outputs")
    parser.add_argument("--outputs-full", action="store_true", help="include full stored outputs")
    parser.add_argument("--images", action="store_true", help="list image output sizes")
    parser.add_argument("--strip-to", default=None, metavar="PATH", help="write an output-free copy")
    parser.add_argument("--validate", action="store_true", help="run nbformat.validate()")
    args = parser.parse_args(argv)

    paths = collect_targets(args.targets)
    if not paths:
        print("[ERROR] no notebooks found", file=sys.stderr)
        return 2

    if args.strip_to:
        for p in paths:
            strip_notebook(p, Path(args.strip_to))
        return 0

    problems_found = False
    for p in paths:
        nb = load_notebook(p, validate=args.validate)
        indices = parse_cell_spec(args.cells, len(nb.cells))
        if args.stats or args.check:
            problems = render_stats(p, nb)
            problems_found = problems_found or bool(problems)
        elif args.json:
            render_json(p, nb, indices, args.kind)
        elif args.full:
            render_full(p, nb, indices, args.kind, args)
        else:
            render_outline(p, nb, indices, args.kind, args)

    if args.check and problems_found:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
