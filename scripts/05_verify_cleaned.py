#!/usr/bin/env python3
"""
Audit all three cleaned Markdown files under data/processed/cleaned/ for:
  1. Spelling / mixed-case OCR errors / glued words / punctuation spacing
  2. Unexpected non-ASCII symbols
  3. Residual garbled mid-line OCR fragments (e.g. short nonsense token runs)
  4. Structural completeness (Articles, Sections, Annexes, Tables, Footnotes)

Writes data/processed/cleaned/verification_report.md.
"""

from __future__ import annotations

from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEANED_DIR = ROOT_DIR / "data" / "processed" / "cleaned"
REPORT_PATH = CLEANED_DIR / "verification_report.md"

COMMON_SHORT_WORDS = {
    "a", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
    "all", "and", "any", "are", "but", "can", "day", "end", "for", "get", "had",
    "has", "her", "him", "his", "how", "its", "law", "may", "new", "not", "now",
    "off", "one", "our", "out", "own", "per", "put", "set", "she", "the", "two",
    "use", "was", "way", "who", "why", "you",
    "eb", "ip", "sc", "eo", "pp", "ss", "sa", "ng", "na", "ni", "at", "ay", "o",
}

ALLOWED_CAMEL = {"MacOS", "YouTube", "JavaScript", "PowerPoint"}


def audit_file(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    mixed_case_hits: list[tuple[int, str]] = []
    camel_hits: list[tuple[int, str]] = []
    punct_space_hits: list[tuple[int, str]] = []
    non_ascii_hits: list[tuple[int, str]] = []
    garble_line_hits: list[tuple[int, str]] = []

    for idx, ln in enumerate(lines, start=1):
        s = ln.strip()
        if not s or s.startswith("<!--"):
            continue

        # 1. Mixed-case OCR typos like SECTIoON
        for m in re.finditer(r"\b[A-Z]{2,}[a-z]+[A-Z]+\b", s):
            mixed_case_hits.append((idx, m.group(0)))

        # 2. Glued camelCase words
        for m in re.finditer(r"\b[a-z]{3,}[A-Z][a-z]{2,}\b", s):
            if m.group(0) not in ALLOWED_CAMEL:
                camel_hits.append((idx, m.group(0)))

        # 3. Missing space after punctuation (skip URLs / filenames / decimals)
        for m in re.finditer(r"[a-z]{2,}[.,;:][A-Za-z]{2,}", s):
            tok = m.group(0)
            if tok in ("en.pdf", "comelec.gov", "gov.ph"):
                continue
            punct_space_hits.append((idx, tok))

        # 4. Unexpected non-ASCII chars
        for m in re.finditer(r"[^\x00-\x7F\u2013\u2014\u2018\u2019\u201c\u201d\u2022\u00a7\u20b1\u00f1\u00d1\u2610\u2611\u2612\u00b0\u00bd\u2074]", s):
            non_ascii_hits.append((idx, f"{m.group(0)!r} in: {s[:80]}"))

        # 5. Mid-line nonsense short-token clusters (e.g. 'daon dc d det d e')
        if not s.startswith("|"):
            for m in re.finditer(r"(?:\b[a-zA-Z]{1,3}\s+){4,}[a-zA-Z]{1,3}\b", s):
                run_words = [w.lower() for w in m.group(0).split()]
                non_common = [w for w in run_words if w not in COMMON_SHORT_WORDS and not w.isdigit()]
                if len(non_common) >= 2:
                    garble_line_hits.append((idx, s[:120]))
                    break

    # Structural continuity checks
    structure: dict[str, object] = {}
    if "Philippines_1987" in path.name:
        arts = re.findall(r"^## (ARTICLE [IVXLC]+\..*|Preamble)$", text, re.M)
        secs = re.findall(r"^### (Sec \d+)$", text, re.M)
        structure = {
            "articles": len(arts),
            "sections": len(secs),
            "leaks": sum(1 for k in ("constituteproject.org", "Topic index") if k in text),
        }
    elif "11086" in path.name:
        secs = sorted({int(x) for x in re.findall(r"^### SECTION (\d+)$", text, re.M)})
        missing = [i for i in range(1, 43) if i not in secs]
        structure = {
            "sections_range": f"{min(secs)}..{max(secs)} ({len(secs)} detected)",
            "missing_section_headers": missing,
            "tables": text.count("Table Summary:"),
            "footnotes": len(re.findall(r"^- \[p\. \d+\]", text, re.M)),
        }
    else:
        arts = re.findall(r"^## (ARTICLE [IVXLC]+\b.*)$", text, re.M)
        secs = sorted({int(x) for x in re.findall(r"^### SEC\. (\d+)$", text, re.M)})
        missing = [i for i in range(1, 104) if i not in secs]
        annexes = [
            m for m in ["ANNEX A", "ANNEX B", "ANNEX C", "ANNEX D", "ANNEX E", "ANNEX F", "ANNEX F-1", "ANNEX F-2", "ANNEX G", "ANNEX H", "ANNEX I", "C.E. Forms A30", "C.E. Form A35", "C.E. Form A39", "C.E. Form A40"]
            if m in text
        ]
        structure = {
            "articles": len(arts),
            "sections_range": f"{min(secs)}..{max(secs)} ({len(secs)} detected)",
            "missing_section_headers": missing,
            "annexes_and_forms_present": len(annexes),
            "tables": text.count("Table Summary:"),
        }

    return {
        "file": path.name,
        "lines": len(lines),
        "mixed_case": mixed_case_hits,
        "camel": camel_hits,
        "punct_space": punct_space_hits,
        "non_ascii": non_ascii_hits,
        "garble_lines": garble_line_hits,
        "structure": structure,
    }


def main() -> None:
    files = [
        CLEANED_DIR / "Philippines_1987-en_cleaned.md",
        CLEANED_DIR / "comres_11086_2024_cleaned.md",
        CLEANED_DIR / "comres_11076_2024_cleaned.md",
    ]
    results = [audit_file(p) for p in files]

    md: list[str] = [
        "# Cleaned Extracts Verification Report",
        "",
        "## Summary Matrix",
        "",
        "| File | Lines | Mixed-Case Typos | Glued Words | Punctuation Spacing | Stray Non-ASCII | Remaining Garbled Segments |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| `{r['file']}` | {r['lines']} | {len(r['mixed_case'])} | {len(r['camel'])} | "
            f"{len(r['punct_space'])} | {len(r['non_ascii'])} | {len(r['garble_lines'])} |"
        )

    md.extend(["", "## Per-File Details & Remaining Source-Scan Artifacts", ""])
    for r in results:
        md.append(f"### `{r['file']}`")
        md.append("- **Structural checks:** " + ", ".join(f"`{k}`={v}" for k, v in r["structure"].items()))
        for key, label in [
            ("mixed_case", "Mixed-case typos"),
            ("camel", "Glued words"),
            ("punct_space", "Punctuation spacing"),
            ("non_ascii", "Stray non-ASCII"),
            ("garble_lines", "Remaining OCR-damaged lines (from source scan)"),
        ]:
            hits = r[key]
            if hits:
                md.append(f"- **{label} ({len(hits)}):**")
                for ln, val in hits[:15]:
                    md.append(f"  - L{ln}: `{val}`")
            else:
                md.append(f"- **{label}:** 0")
        md.append("")

    REPORT_PATH.write_text("\n".join(md).strip() + "\n", encoding="utf-8")
    print(f"Wrote verification report to {REPORT_PATH}")
    for r in results:
        print(
            f"{r['file']}: mixed={len(r['mixed_case'])}, camel={len(r['camel'])}, "
            f"punct={len(r['punct_space'])}, non_ascii={len(r['non_ascii'])}, garble_segs={len(r['garble_lines'])}"
        )


if __name__ == "__main__":
    main()
