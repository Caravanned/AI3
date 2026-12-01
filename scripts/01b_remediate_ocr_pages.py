#!/usr/bin/env python3
"""
Priority 0 Remediation: Re-OCR ONLY the flagged/damaged pages of comres_11086_2024.pdf
and comres_11076_2024.pdf using GPU-accelerated onnxruntime-gpu + Docling RapidOCR
(lang=["en"], model_size="medium"), then splice repaired pages back into data/extracted/*.json & *.md.
"""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = ROOT_DIR / "data" / "extracted"

# Ensure NVIDIA CUDA/cuDNN pip wheel DLL directories are on PATH before importing onnxruntime
def setup_cuda_dlls() -> None:
    site_packages = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    nvidia_dir = site_packages / "nvidia"
    if nvidia_dir.exists():
        for bin_dir in sorted({p.parent for p in nvidia_dir.rglob("*.dll")}):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"[warn] ort.preload_dlls() raised: {exc}", flush=True)
    print("ONNX Runtime providers:", ort.get_available_providers(), flush=True)


setup_cuda_dlls()

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.base import CoordOrigin
from docling_core.types.doc.document import ListItem, SectionHeaderItem, TableItem
from docling_core.types.doc.labels import DocItemLabel

# Dynamically load helpers from scripts/01_extract_pdfs.py
_spec = importlib.util.spec_from_file_location("extract01", ROOT_DIR / "scripts" / "01_extract_pdfs.py")
assert _spec and _spec.loader
extract01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(extract01)

COMMON_SHORT_WORDS = {
    "a", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
    "all", "and", "any", "are", "but", "can", "day", "end", "for", "get", "had",
    "has", "her", "him", "his", "how", "its", "law", "may", "new", "not", "now",
    "off", "one", "our", "out", "own", "per", "put", "set", "she", "the", "two",
    "use", "was", "way", "who", "why", "you",
    "eb", "ip", "sc", "eo", "pp", "ss", "sa", "ng", "na", "ni", "at", "ay", "o",
}

FORCE_PAGES = {
    "comres_11086_2024.pdf": {7, 29},
    "comres_11076_2024.pdf": {11},
}

# Exact pages corresponding to missing section headers + remaining garbled clauses in verification_report.md
PRIORITY_PAGES = {
    "comres_11086_2024.pdf": [7, 9, 16, 20, 27, 29],
    "comres_11076_2024.pdf": [11, 12, 29, 33, 35, 39, 44, 62, 63],
}


def has_residual_garble(text: str) -> bool:
    if re.search(r"(?:\b[a-zA-Z]{1,2}\s+){4,}", text):
        return True
    for m in re.finditer(r"(?:\b[a-zA-Z]{1,3}\s+){4,}[a-zA-Z]{1,3}\b", text):
        run_words = [w.lower() for w in m.group(0).split()]
        non_common = [w for w in run_words if w not in COMMON_SHORT_WORDS and not w.isdigit()]
        if len(non_common) >= 2:
            return True
    return False


def collect_target_pages(pdf_name: str, data: dict[str, Any]) -> list[int]:
    pages: set[int] = set(FORCE_PAGES.get(pdf_name, set()))
    for w in data.get("qa_warnings", []):
        if w.get("page"):
            pages.add(int(w["page"]))
    for b in data.get("blocks", []):
        if b.get("type") != "table" and has_residual_garble(b.get("text", "")):
            pages.add(int(b["page"]))
            if b.get("page_end"):
                pages.add(int(b["page_end"]))
    return sorted(p for p in pages if 1 <= p <= int(data["pages_total"]))


def build_gpu_medium_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(num_threads=8),
    )
    pipeline_options.table_structure_options.do_cell_matching = True
    pipeline_options.ocr_options = RapidOcrOptions(
        force_full_page_ocr=True,
        lang=["en"],
        model_size="medium",
        rapidocr_params={"EngineConfig.onnxruntime.use_cuda": True},
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def extract_subset_blocks(
    pdf_path: Path,
    target_pages: list[int],
    converter: DocumentConverter,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    src = pymupdf.open(str(pdf_path))
    sub = pymupdf.open()
    for pno in target_pages:
        sub.insert_pdf(src, from_page=pno - 1, to_page=pno - 1)
    tmp_pdf = EXTRACTED_DIR / f"_tmp_remediate_{pdf_path.stem}.pdf"
    sub.save(str(tmp_pdf))
    sub.close()
    src.close()

    try:
        t0 = time.time()
        print(f"Re-OCR {pdf_path.name} ({len(target_pages)} pages: {target_pages}) ...", flush=True)
        result = converter.convert(str(tmp_pdf))
        doc = result.document
        print(f"  -> Docling GPU en/medium finished {len(target_pages)} pages in {time.time() - t0:.2f}s", flush=True)
    finally:
        tmp_pdf.unlink(missing_ok=True)

    page_heights = {pno: page.size.height for pno, page in doc.pages.items()}
    repair_counts: Counter[str] = Counter()
    new_blocks: list[dict[str, Any]] = []
    new_tables: list[dict[str, Any]] = []
    new_footnotes: list[dict[str, Any]] = []

    for item, _level in doc.iterate_items():
        prov = item.prov[0] if getattr(item, "prov", None) else None
        sub_pno = prov.page_no if prov else 1
        orig_pno = target_pages[sub_pno - 1] if 1 <= sub_pno <= len(target_pages) else target_pages[0]
        page_h = page_heights.get(sub_pno, 940.0)

        top_y = None
        if prov is not None:
            bbox_tl = (
                prov.bbox.to_top_left_origin(page_h)
                if prov.bbox.coord_origin == CoordOrigin.BOTTOMLEFT
                else prov.bbox
            )
            top_y = bbox_tl.t

        label = getattr(item, "label", None)
        if label == DocItemLabel.PICTURE:
            continue

        if isinstance(item, TableItem):
            md_tbl = item.export_to_markdown(doc=doc).strip()
            html_tbl = item.export_to_html(doc=doc).strip()
            if not md_tbl:
                continue
            md_fixed = extract01.apply_ocr_repairs(md_tbl, repair_counts)
            html_fixed = extract01.apply_ocr_repairs(html_tbl, repair_counts)
            new_tables.append({"page": orig_pno, "markdown": md_fixed, "html": html_fixed})
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "table", "text": md_fixed})
            continue

        raw_text = (getattr(item, "text", "") or "").strip()
        if not raw_text:
            continue
        text = extract01.apply_ocr_repairs(raw_text, repair_counts)

        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            if extract01.ANNEX_PROMOTE_RE.search(text) and not extract01.is_running_noise(text):
                new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "heading", "level": 2, "text": text.strip('" ')})
            continue
        if extract01.is_running_noise(text):
            continue

        is_bottom_fn = top_y is not None and top_y > page_h * 0.78 and bool(extract01.FOOTNOTE_LINE_RE.match(text))
        if label == DocItemLabel.FOOTNOTE or is_bottom_fn:
            new_footnotes.append({"page": orig_pno, "text": text})
            continue

        if label == DocItemLabel.CHECKBOX_SELECTED:
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "checkbox", "checked": True, "text": f"- [x] {text}"})
            continue
        if label == DocItemLabel.CHECKBOX_UNSELECTED:
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "checkbox", "checked": False, "text": f"- [ ] {text}"})
            continue

        if isinstance(item, SectionHeaderItem) or label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER):
            h_level = 2 if re.match(r"^(ARTICLE|ANNEX|RESOLUTION|C\.?\s*E\.?\s*Form)", text, re.I) else 3
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "heading", "level": h_level, "text": text})
        elif isinstance(item, ListItem) or label == DocItemLabel.LIST_ITEM:
            marker = (getattr(item, "marker", "") or "").strip()
            list_text = f"{marker} {text}" if marker and not text.startswith(marker) else text
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "list_item", "text": list_text})
        else:
            new_blocks.append({"page": orig_pno, "page_end": orig_pno, "type": "paragraph", "text": text})

    return new_blocks, new_tables, new_footnotes, repair_counts


def splice_and_save(cfg: dict[str, str], converter: DocumentConverter, priority_only: bool = False) -> dict[str, Any]:
    pdf_path = ROOT_DIR / cfg["filename"]
    stem = pdf_path.stem
    json_path = EXTRACTED_DIR / f"{stem}.json"
    md_path = EXTRACTED_DIR / f"{stem}.md"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    target_pages = (
        PRIORITY_PAGES.get(cfg["filename"], [])
        if priority_only
        else collect_target_pages(cfg["filename"], data)
    )
    target_set = set(target_pages)

    new_blocks, new_tables, new_footnotes, new_repairs = extract_subset_blocks(pdf_path, target_pages, converter)

    # Per-page regression guard: only replace a page if new OCR does not drop any SECTION/SEC. header
    sec_hdr_re = re.compile(r"^(?:SECT[iIl1oO]{1,3}ON|SEC)\.?\s*(\d+)\b", re.I)
    old_by_page: dict[int, list[dict[str, Any]]] = {}
    for b in data["blocks"]:
        old_by_page.setdefault(int(b["page"]), []).append(b)
    new_by_page: dict[int, list[dict[str, Any]]] = {}
    for b in new_blocks:
        new_by_page.setdefault(int(b["page"]), []).append(b)

    accepted_pages: set[int] = set()
    by_page_blocks: dict[int, list[dict[str, Any]]] = {}
    for p in sorted(set(old_by_page.keys()) | set(new_by_page.keys())):
        if p not in target_set:
            by_page_blocks[p] = old_by_page.get(p, [])
            continue
        old_blks = old_by_page.get(p, [])
        new_blks = new_by_page.get(p, [])
        old_secs = {m.group(1) for b in old_blks if (m := sec_hdr_re.match(b.get("text", "").strip()))}
        new_secs = {m.group(1) for b in new_blks if (m := sec_hdr_re.match(b.get("text", "").strip()))}
        if not new_blks or (old_secs - new_secs):
            print(f"  [guard] Kept original P{p} (new OCR would drop sections {sorted(old_secs - new_secs)})", flush=True)
            by_page_blocks[p] = old_blks
        else:
            accepted_pages.add(p)
            by_page_blocks[p] = new_blks
    target_set = accepted_pages

    merged_raw: list[dict[str, Any]] = []
    for p in sorted(by_page_blocks.keys()):
        merged_raw.extend(by_page_blocks[p])

    # Re-run cross-page sentence rejoining
    final_blocks: list[dict[str, Any]] = []
    page_joins = 0
    for blk in merged_raw:
        if final_blocks and extract01.should_rejoin_across_pages(final_blocks[-1], blk):
            final_blocks[-1]["text"] = extract01.join_broken_text(final_blocks[-1]["text"], blk["text"])
            final_blocks[-1]["page_end"] = blk["page"]
            page_joins += 1
        else:
            bc = dict(blk)
            bc["page_end"] = bc.get("page_end", bc["page"])
            final_blocks.append(bc)

    # Rebuild tables & footnotes lists cleanly
    tables_meta = [t for t in data.get("tables", []) if int(t["page"]) not in target_set] + new_tables
    tables_meta.sort(key=lambda t: int(t["page"]))
    for idx, t in enumerate(tables_meta, start=1):
        t["table_id"] = idx

    footnotes_meta = [fn for fn in data.get("footnotes", []) if int(fn["page"]) not in target_set] + new_footnotes
    footnotes_meta.sort(key=lambda fn: int(fn["page"]))
    for idx, fn in enumerate(footnotes_meta, start=1):
        fn["id"] = idx

    # Recompute QA warnings across all blocks
    qa_warnings: list[dict[str, Any]] = []
    for b in final_blocks:
        qa_warnings.extend(extract01.detect_qa_warnings(b["text"], int(b["page"])))

    # Render Markdown
    md_lines = [
        f"# {cfg['title']}",
        "",
        f"<!-- Source: {pdf_path.name} | Pages: {data['pages_total']} | Scope: {cfg['effective_scope']} | Remediated pages: {len(target_pages)} -->",
        "",
    ]
    articles_count = 0
    annexes_count = 0
    for blk in final_blocks:
        btype = blk["type"]
        txt = blk["text"]
        if btype == "heading":
            if re.match(r"^ARTICLE\b", txt, re.I):
                articles_count += 1
            if re.match(r"^\"?ANNEX\b", txt, re.I):
                annexes_count += 1
            prefix = "#" * blk.get("level", 2)
            md_lines.extend([f"{prefix} {txt}", ""])
        elif btype == "table":
            md_lines.extend([txt, ""])
        elif btype in ("list_item", "checkbox"):
            md_lines.append(txt)
        else:
            if md_lines and md_lines[-1] != "":
                md_lines.append("")
            md_lines.extend([txt, ""])

    if footnotes_meta:
        md_lines.extend(["", "## Footnotes", ""])
        for fn in footnotes_meta:
            md_lines.append(f"- **[p. {fn['page']}]** {fn['text']}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    # Merge repair counts
    merged_repairs = Counter(data.get("ocr_fixes_applied", {}))
    merged_repairs.update(new_repairs)

    data.update({
        "extraction_method": "docling_rapidocr_gpu_medium_remediated",
        "remediated_pages": target_pages,
        "articles_count": articles_count,
        "annexes_count": annexes_count,
        "tables_count": len(tables_meta),
        "tables": tables_meta,
        "footnotes_count": len(footnotes_meta),
        "footnotes": footnotes_meta,
        "page_boundary_joins": page_joins,
        "ocr_fixes_applied": dict(merged_repairs),
        "qa_warnings": qa_warnings,
        "blocks": final_blocks,
    })
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved remediated {stem}: tables={len(tables_meta)}, footnotes={len(footnotes_meta)}, warnings={len(qa_warnings)} (remediated {len(target_pages)} pages)", flush=True)
    return {"name": cfg["filename"], "md_path": md_path, "json_path": json_path, "summary": data}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Priority 0 OCR remediation for flagged COMELEC pages.")
    parser.add_argument("--priority-only", action="store_true", help="Re-OCR only the surgical priority pages (missing headers + top garbled lines).")
    args = parser.parse_args()

    converter = build_gpu_medium_converter()
    const_json = EXTRACTED_DIR / "Philippines_1987-en.json"
    results = [{
        "name": "Philippines_1987-en.pdf",
        "md_path": EXTRACTED_DIR / "Philippines_1987-en.md",
        "json_path": const_json,
        "summary": json.loads(const_json.read_text(encoding="utf-8")),
    }]
    for cfg in extract01.COMELEC_CONFIGS:
        results.append(splice_and_save(cfg, converter, priority_only=args.priority_only))

    report_path = extract01.generate_extraction_report(results, EXTRACTED_DIR)
    print(f"Updated extraction report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
