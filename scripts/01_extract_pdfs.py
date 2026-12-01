#!/usr/bin/env python3
"""
Phase 1: Layout-Aware PDF Extraction for COMELEC Resolutions and the 1987 Constitution.

Outputs under data/extracted/:
  - Philippines_1987-en_cropped.pdf
  - Philippines_1987-en.md / .json
  - comres_11076_2024.md / .json
  - comres_11086_2024.md / .json
  - extraction_report.md
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from typing import Any

import pymupdf
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.base import CoordOrigin
from docling_core.types.doc.document import ListItem, SectionHeaderItem, TableItem, TextItem
from docling_core.types.doc.labels import DocItemLabel

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "extracted"

CONSTITUTION_PDF = ROOT_DIR / "Philippines_1987-en.pdf"
CONSTITUTION_BODY_START_1IDX = 7
CONSTITUTION_BODY_END_1IDX = 57  # inclusive, 51 pages
CONSTITUTION_CROP_RECT = pymupdf.Rect(180.0, 34.0, 580.0, 745.0)

COMELEC_CONFIGS = [
    {
        "filename": "comres_11086_2024.pdf",
        "title": "COMELEC Resolution No. 11086 (IRR of the Fair Election Act, RA 9006)",
        "effective_scope": "12 May 2025 National, Local, and BARMM Parliamentary Elections",
    },
    {
        "filename": "comres_11076_2024.pdf",
        "title": "COMELEC Resolution No. 11076 (General Instructions for Electoral Boards)",
        "effective_scope": "12 May 2025 National, Local, and BARMM Parliamentary Elections",
    },
]

# Conservative, deterministic OCR homoglyph & glued-word repairs (never altering section numbers, dates, or peso values)
OCR_REPAIR_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("greek_epsilon_beta_to_EB", re.compile(r"ΕΒ"), "EB"),
    ("greek_epsilon_to_E", re.compile(r"Ε(?=[A-Z0-9])"), "E"),
    ("greek_alpha_to_A", re.compile(r"Α(?=[A-Z0-9])"), "A"),
    ("greek_beta_to_B", re.compile(r"Β(?=[A-Z0-9])"), "B"),
    ("cyrillic_A_to_A", re.compile(r"А"), "A"),
    ("cyrillic_E_to_E", re.compile(r"Е"), "E"),
    ("cyrillic_O_to_O", re.compile(r"О"), "O"),
    ("glued_ARTICLE_roman", re.compile(r"\bARTICLE([IVX]+)\b"), r"ARTICLE \1"),
    ("glued_CountingMachines", re.compile(r"\bCountingMachines\b"), "Counting Machines"),
    ("glued_SEALINGOF", re.compile(r"\bSEALINGOF\b"), "SEALING OF"),
    ("glued_ANDS_PPP", re.compile(r"\bANDS-PPP\b"), "AND S-PPP"),
    ("glued_PDLVoting", re.compile(r"\bPDLVoting\b"), "PDL Voting"),
    ("glued_halfof", re.compile(r"\bhalfof\b"), "half of"),
    ("glued_day_month", re.compile(r"\b(\d{1,2})(January|February|March|April|May|June|July|August|September|October|November|December)\b"), r"\1 \2"),
    ("glued_Per_PP_typo", re.compile(r"\bPer PP\b"), "per PPP"),
    ("double_space_collapse", re.compile(r"[ \t]{2,}"), " "),
]

RUNNING_NOISE_PATTERNS = [
    re.compile(r"^(?:Resolution\s*No\.?\s*110(?:76|86)\s*){1,}$", re.I),
    re.compile(r"^Page\s+\d+\s+of\s+(?:54|31|22)$", re.I),
    re.compile(r"^2025\s+NLBPE\s+(?:General\s+Instructions|IRR\s+of\s+the\s+Fair\s+Election\s+Act).*$", re.I),
    re.compile(r"^ACM\s+OPERATION\s+PROCEDURES$", re.I),
    re.compile(r"^ITD\s*-?\s*ADMIN$", re.I),
    re.compile(r"^RECEIVED$", re.I),
    re.compile(r"^BY:\s*.*TIME:.*$", re.I),
    re.compile(r"^REF:\s*$", re.I),
    re.compile(r"^11-121124-A019$"),
    re.compile(r"^225\s+ETTEN\s+UTOMATION.*$", re.I),
    re.compile(r"^MAKABAGONG\s+HALALAN.*$", re.I),
]

ANNEX_PROMOTE_RE = re.compile(
    r"(?:\"?\s*ANNEX\s+[A-Z](?:-\d+)?\"?|C\.?\s*E\.?\s*Form\s+No\.?\s*A\d+(?:/A\d+)?)",
    re.I,
)

FOOTNOTE_LINE_RE = re.compile(
    r"^(\d{1,2})\s+(?:R\.?\s*A\.?\s*(?:No\.?)?|Republic\s+Act|An\s+Act|Supra|Ibid|See\b|Section\b|Omnibus|COMELEC|B\.?\s*P\.?)\b",
    re.I,
)

TERMINAL_PUNCT_RE = re.compile(r"[.;:?!\"\u201d)\]]\s*$")
BLOCK_START_STOPPER_RE = re.compile(
    r"^(?:#|[-*]|\d+[.)]|\([a-z0-9]+\)|[a-z]\.|[ivx]+\.|ARTICLE\b|SEC(?:TION)?\.?\b|ANNEX\b|C\.?\s*E\.?\s*Form\b|WHEREAS\b|NOW\s*,?\s*THEREFORE\b|SO\s+ORDERED\b|CERTIFICATION\b|NOTE:|FROM\s+THE\b)",
    re.I,
)


def apply_ocr_repairs(text: str, repair_counts: Counter[str]) -> str:
    """Apply conservative, logged OCR repairs without altering legal figures or wording."""
    out = text
    for name, pattern, repl in OCR_REPAIR_RULES:
        new_out, n = pattern.subn(repl, out)
        if n > 0:
            repair_counts[name] += n
            out = new_out
    return out.strip()


def detect_qa_warnings(text: str, page_no: int) -> list[dict[str, Any]]:
    """Flag suspicious OCR artifacts for review without silently fabricating text."""
    warnings: list[dict[str, Any]] = []
    # 1. Spaced single-letter sequences like 'ret o ( o n'
    m_spaced = re.search(r"(?:\b[a-zA-Z]\s+){4,}[a-zA-Z]\b", text)
    if m_spaced:
        warnings.append({
            "page": page_no,
            "type": "spaced_single_letters",
            "snippet": text[max(0, m_spaced.start() - 25) : m_spaced.end() + 25],
        })
    # 1b. Garbled short 1-2 letter token runs
    m_short = re.search(r"(?:\b[a-zA-Z]{1,2}\s+){4,}", text)
    if m_short and not m_spaced:
        warnings.append({
            "page": page_no,
            "type": "garbled_short_tokens",
            "snippet": text[max(0, m_short.start() - 25) : m_short.end() + 25],
        })
    # 2. Unexpected non-ASCII symbols (excluding standard smart quotes, dashes, section/peso/checkboxes, Spanish/Filipino ñ)
    m_nonascii = re.search(r"[^\x00-\x7F\u2013\u2014\u2018\u2019\u201c\u201d\u2022\u00a7\u20b1\u00f1\u00d1\u2610\u2611\u2612\u00b0]", text)
    if m_nonascii:
        warnings.append({
            "page": page_no,
            "type": "unusual_non_ascii",
            "char": m_nonascii.group(0),
            "snippet": text[max(0, m_nonascii.start() - 25) : m_nonascii.end() + 25],
        })
    return warnings


def should_rejoin_across_pages(prev_block: dict[str, Any], curr_block: dict[str, Any]) -> bool:
    """True when two consecutive prose or list-item blocks span a page break mid-sentence."""
    if prev_block.get("type") not in ("paragraph", "list_item"):
        return False
    if curr_block.get("type") not in ("paragraph", "list_item"):
        return False
    if curr_block.get("page", 0) <= prev_block.get("page", 0):
        return False
    prev_text = prev_block["text"].rstrip()
    curr_text = curr_block["text"].lstrip()
    if not prev_text or not curr_text:
        return False
    if TERMINAL_PUNCT_RE.search(prev_text):
        return False
    if BLOCK_START_STOPPER_RE.match(curr_text):
        return False
    return True


def join_broken_text(prev_text: str, curr_text: str) -> str:
    """Rejoin text split across line or page break, removing soft end-of-line hyphens."""
    p = prev_text.rstrip()
    c = curr_text.lstrip()
    if p.endswith("-") and len(p) >= 2 and p[-2].isalpha() and c and c[0].islower():
        return p[:-1] + c
    return f"{p} {c}"


def extract_constitution(pdf_path: Path, out_dir: Path) -> dict[str, Any]:
    """Pre-crop Philippines_1987-en.pdf via PyMuPDF and extract clean Markdown/JSON."""
    t0 = time.time()
    print(f"[1/3] Extracting Constitution: {pdf_path.name}", flush=True)
    src = pymupdf.open(str(pdf_path))
    total_pages = len(src)

    cropped_doc = pymupdf.open()
    cropped_doc.insert_pdf(
        src,
        from_page=CONSTITUTION_BODY_START_1IDX - 1,
        to_page=CONSTITUTION_BODY_END_1IDX - 1,
    )
    for page in cropped_doc:
        page.set_cropbox(CONSTITUTION_CROP_RECT)

    cropped_pdf_path = out_dir / "Philippines_1987-en_cropped.pdf"
    cropped_doc.save(str(cropped_pdf_path))
    cropped_doc.close()

    # Re-open cropped PDF to verify/extract strictly from cropped bounds
    c_doc = pymupdf.open(str(cropped_pdf_path))
    raw_blocks: list[dict[str, Any]] = []

    for idx, page in enumerate(c_doc):
        orig_page_no = CONSTITUTION_BODY_START_1IDX + idx
        text_dict = page.get_text("dict")
        for blk in text_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            lines_data = blk.get("lines", [])
            if not lines_data:
                continue

            # Group lines in the block by heading vs body
            para_lines: list[str] = []
            for ln in lines_data:
                spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                line_text = "".join(s["text"] for s in ln["spans"]).strip()
                line_text = re.sub(r"\s+", " ", line_text)
                if not line_text:
                    continue

                max_size = max(s["size"] for s in spans)
                is_bold = any(bool(s["flags"] & 16) for s in spans)

                is_top_heading = is_bold and max_size >= 15.5
                is_sec_heading = is_bold and 10.4 <= max_size <= 14.0 and bool(re.match(r"^Sec\s+\d+", line_text))
                is_sub_heading = is_bold and 12.0 <= max_size < 15.5 and not is_sec_heading

                if is_top_heading or is_sub_heading or is_sec_heading:
                    if para_lines:
                        raw_blocks.append({
                            "page": orig_page_no,
                            "type": "paragraph",
                            "text": " ".join(para_lines),
                        })
                        para_lines = []
                    if is_top_heading:
                        btype = "title" if line_text == "Preamble" else "article_heading"
                    elif is_sub_heading:
                        btype = "sub_heading"
                    else:
                        btype = "section_heading"
                    raw_blocks.append({"page": orig_page_no, "type": btype, "text": line_text})
                else:
                    para_lines.append(line_text)

            if para_lines:
                raw_blocks.append({
                    "page": orig_page_no,
                    "type": "paragraph",
                    "text": " ".join(para_lines),
                })

    c_doc.close()
    src.close()

    # Merge multi-line article titles (e.g. ARTICLE II wrapped across two lines)
    merged_headings: list[dict[str, Any]] = []
    for blk in raw_blocks:
        if (
            merged_headings
            and blk["type"] in ("article_heading", "sub_heading")
            and merged_headings[-1]["type"] == "article_heading"
            and blk["page"] == merged_headings[-1]["page"]
        ):
            merged_headings[-1]["text"] += " " + blk["text"]
        else:
            merged_headings.append(blk)

    # Rejoin sentences split across page boundaries
    final_blocks: list[dict[str, Any]] = []
    page_joins = 0
    for blk in merged_headings:
        if final_blocks and should_rejoin_across_pages(final_blocks[-1], blk):
            final_blocks[-1]["text"] = join_broken_text(final_blocks[-1]["text"], blk["text"])
            final_blocks[-1]["page_end"] = blk["page"]
            page_joins += 1
        else:
            blk_copy = dict(blk)
            blk_copy["page_end"] = blk["page"]
            final_blocks.append(blk_copy)

    # Render Markdown
    md_lines = [
        "# The 1987 Constitution of the Republic of the Philippines",
        "",
        "<!-- Source: Philippines_1987-en.pdf | Extracted pages: 7-57 of 62 (cover, TOC, topic index, running headers/footers, and margin topic tags removed) -->",
        "",
    ]
    articles_count = 0
    sections_count = 0
    for blk in final_blocks:
        t = blk["type"]
        txt = blk["text"]
        if t == "title":
            md_lines.extend([f"## {txt}", ""])
        elif t == "article_heading":
            articles_count += 1
            md_lines.extend([f"## {txt}", ""])
        elif t == "sub_heading":
            md_lines.extend([f"### {txt}", ""])
        elif t == "section_heading":
            sections_count += 1
            md_lines.extend([f"### {txt}", ""])
        else:
            # Format numbered sub-clauses cleanly
            if re.match(r"^\d+\.\s+", txt):
                md_lines.extend([txt, ""])
            else:
                md_lines.extend([txt, ""])

    md_text = "\n".join(md_lines).strip() + "\n"
    md_path = out_dir / "Philippines_1987-en.md"
    md_path.write_text(md_text, encoding="utf-8")

    dropped_pages = list(range(1, CONSTITUTION_BODY_START_1IDX)) + list(
        range(CONSTITUTION_BODY_END_1IDX + 1, total_pages + 1)
    )
    payload = {
        "source_file": pdf_path.name,
        "law_or_resolution": "1987 Constitution of the Republic of the Philippines",
        "effective_scope": "Supreme organic law (ratified February 2, 1987)",
        "extraction_method": "pymupdf_coordinate_crop",
        "pages_total": total_pages,
        "pages_extracted": CONSTITUTION_BODY_END_1IDX - CONSTITUTION_BODY_START_1IDX + 1,
        "pages_extracted_range": [CONSTITUTION_BODY_START_1IDX, CONSTITUTION_BODY_END_1IDX],
        "pages_dropped": dropped_pages,
        "crop_rect_pts": [
            CONSTITUTION_CROP_RECT.x0,
            CONSTITUTION_CROP_RECT.y0,
            CONSTITUTION_CROP_RECT.x1,
            CONSTITUTION_CROP_RECT.y1,
        ],
        "articles_count": articles_count,
        "sections_count": sections_count,
        "tables_count": 0,
        "tables": [],
        "footnotes_count": 0,
        "footnotes": [],
        "page_boundary_joins": page_joins,
        "ocr_fixes_applied": {},
        "qa_warnings": [],
        "blocks": final_blocks,
    }
    json_path = out_dir / "Philippines_1987-en.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"  -> Done in {elapsed:.2f}s | extracted={payload['pages_extracted']}/{total_pages}p | articles={articles_count}, sections={sections_count}, page_joins={page_joins}",
        flush=True,
    )
    return {
        "name": pdf_path.name,
        "md_path": md_path,
        "json_path": json_path,
        "cropped_pdf_path": cropped_pdf_path,
        "summary": payload,
    }


def is_running_noise(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    return any(p.match(cleaned) for p in RUNNING_NOISE_PATTERNS)


def build_docling_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(num_threads=8),
    )
    pipeline_options.table_structure_options.do_cell_matching = True
    pipeline_options.ocr_options = RapidOcrOptions(
        force_full_page_ocr=True,
        lang=["en"],
        model_size="small",
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def extract_comelec_pdf(
    pdf_path: Path,
    out_dir: Path,
    converter: DocumentConverter,
    meta: dict[str, str],
) -> dict[str, Any]:
    """Extract scanned COMELEC Resolution PDF via Docling + RapidOCR + structure normalization."""
    t0 = time.time()
    print(f"Extracting COMELEC PDF via Docling: {pdf_path.name} ...", flush=True)
    result = converter.convert(str(pdf_path))
    doc = result.document

    page_heights = {pno: page.size.height for pno, page in doc.pages.items()}
    total_pages = len(doc.pages)

    repair_counts: Counter[str] = Counter()
    qa_warnings: list[dict[str, Any]] = []
    raw_blocks: list[dict[str, Any]] = []
    tables_meta: list[dict[str, Any]] = []
    footnotes_meta: list[dict[str, Any]] = []

    for item, level in doc.iterate_items():
        prov = item.prov[0] if getattr(item, "prov", None) else None
        page_no = prov.page_no if prov else 0
        page_h = page_heights.get(page_no, 940.0)

        top_y = None
        if prov is not None:
            bbox_tl = (
                prov.bbox.to_top_left_origin(page_h)
                if prov.bbox.coord_origin == CoordOrigin.BOTTOMLEFT
                else prov.bbox
            )
            top_y = bbox_tl.t

        label = getattr(item, "label", None)

        # Skip picture placeholders unless OCR captured annex markers inside
        if label == DocItemLabel.PICTURE:
            continue

        # Tables
        if isinstance(item, TableItem):
            md_tbl = item.export_to_markdown(doc=doc).strip()
            html_tbl = item.export_to_html(doc=doc).strip()
            if not md_tbl:
                continue
            md_tbl_fixed = apply_ocr_repairs(md_tbl, repair_counts)
            html_tbl_fixed = apply_ocr_repairs(html_tbl, repair_counts)
            table_id = len(tables_meta) + 1
            tables_meta.append({
                "table_id": table_id,
                "page": page_no,
                "markdown": md_tbl_fixed,
                "html": html_tbl_fixed,
            })
            raw_blocks.append({
                "page": page_no,
                "type": "table",
                "table_id": table_id,
                "text": md_tbl_fixed,
            })
            qa_warnings.extend(detect_qa_warnings(md_tbl_fixed, page_no))
            continue

        # Textual items
        raw_text = getattr(item, "text", "") or ""
        raw_text = raw_text.strip()
        if not raw_text:
            continue

        text = apply_ocr_repairs(raw_text, repair_counts)

        # Running headers & footers: promote Annex/Form margin markers, drop noise
        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            if ANNEX_PROMOTE_RE.search(text) and not is_running_noise(text):
                raw_blocks.append({
                    "page": page_no,
                    "type": "heading",
                    "level": 2,
                    "text": text.strip('" '),
                })
            continue

        if is_running_noise(text):
            continue

        # Footnote isolation (Docling FOOTNOTE label OR bottom-of-page legal citation)
        is_bottom_footnote = (
            top_y is not None
            and top_y > page_h * 0.78
            and bool(FOOTNOTE_LINE_RE.match(text))
        )
        if label == DocItemLabel.FOOTNOTE or is_bottom_footnote:
            footnotes_meta.append({
                "id": len(footnotes_meta) + 1,
                "page": page_no,
                "text": text,
            })
            continue

        # Checkboxes
        if label == DocItemLabel.CHECKBOX_SELECTED:
            raw_blocks.append({
                "page": page_no,
                "type": "checkbox",
                "checked": True,
                "text": f"- [x] {text}",
            })
            continue
        if label == DocItemLabel.CHECKBOX_UNSELECTED:
            raw_blocks.append({
                "page": page_no,
                "type": "checkbox",
                "checked": False,
                "text": f"- [ ] {text}",
            })
            continue

        qa_warnings.extend(detect_qa_warnings(text, page_no))

        # Headings / Lists / Paragraphs
        if isinstance(item, SectionHeaderItem) or label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER):
            h_level = 2 if re.match(r"^(ARTICLE|ANNEX|RESOLUTION|C\.?\s*E\.?\s*Form)", text, re.I) else 3
            raw_blocks.append({
                "page": page_no,
                "type": "heading",
                "level": h_level,
                "text": text,
            })
        elif isinstance(item, ListItem) or label == DocItemLabel.LIST_ITEM:
            marker = getattr(item, "marker", "") or ""
            # Avoid duplicating marker if already in text
            if marker and not text.startswith(marker.strip()):
                list_text = f"{marker.strip()} {text}"
            else:
                list_text = text
            raw_blocks.append({
                "page": page_no,
                "type": "list_item",
                "text": list_text,
            })
        else:
            raw_blocks.append({
                "page": page_no,
                "type": "paragraph",
                "text": text,
            })

    # Rejoin prose paragraphs broken mid-sentence across pages
    final_blocks: list[dict[str, Any]] = []
    page_joins = 0
    for blk in raw_blocks:
        if final_blocks and should_rejoin_across_pages(final_blocks[-1], blk):
            final_blocks[-1]["text"] = join_broken_text(final_blocks[-1]["text"], blk["text"])
            final_blocks[-1]["page_end"] = blk["page"]
            page_joins += 1
        else:
            blk_copy = dict(blk)
            blk_copy["page_end"] = blk["page"]
            final_blocks.append(blk_copy)

    # Render clean Markdown
    md_lines = [
        f"# {meta['title']}",
        "",
        f"<!-- Source: {pdf_path.name} | Pages: {total_pages} | Scope: {meta['effective_scope']} -->",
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

    md_text = "\n".join(md_lines).strip() + "\n"
    stem = pdf_path.stem
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"

    md_path.write_text(md_text, encoding="utf-8")

    payload = {
        "source_file": pdf_path.name,
        "law_or_resolution": meta["title"],
        "effective_scope": meta["effective_scope"],
        "extraction_method": "docling_rapidocr_force_full_page_ocr",
        "pages_total": total_pages,
        "pages_extracted": total_pages,
        "pages_dropped": [],
        "articles_count": articles_count,
        "annexes_count": annexes_count,
        "tables_count": len(tables_meta),
        "tables": tables_meta,
        "footnotes_count": len(footnotes_meta),
        "footnotes": footnotes_meta,
        "page_boundary_joins": page_joins,
        "ocr_fixes_applied": dict(repair_counts),
        "qa_warnings": qa_warnings,
        "blocks": final_blocks,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"  -> Done in {elapsed:.2f}s | pages={total_pages} | tables={len(tables_meta)} | footnotes={len(footnotes_meta)} | page_joins={page_joins} | warnings={len(qa_warnings)}",
        flush=True,
    )
    return {
        "name": pdf_path.name,
        "md_path": md_path,
        "json_path": json_path,
        "summary": payload,
    }


def extract_excerpt(md_text: str, pattern: str, max_chars: int = 900) -> str:
    """Pull a verbatim excerpt starting at the first regex match in md_text."""
    m = re.search(pattern, md_text, re.I | re.M)
    if not m:
        return md_text[:max_chars].strip()
    snippet = md_text[m.start() : m.start() + max_chars].strip()
    return snippet


def generate_extraction_report(results: list[dict[str, Any]], out_dir: Path) -> Path:
    """Generate data/extracted/extraction_report.md with metrics and verbatim excerpts."""
    lines: list[str] = [
        "# Phase 1 Extraction Report",
        "",
        "## Output Files in `data/extracted/`",
        "",
        "| File | Path | Size |",
        "|---|---|---|",
    ]
    for path in sorted(out_dir.iterdir()):
        if path.name == "extraction_report.md":
            continue
        size_kb = path.stat().st_size / 1024.0
        rel = f"data/extracted/{path.name}"
        lines.append(f"| `{path.name}` | `{rel}` | {size_kb:.1f} KB |")

    lines.extend(["", "## Per-Document Extraction Summary", ""])
    lines.append(
        "| Document | Total Pages | Extracted | Dropped | Tables | Footnotes | Page-Break Joins | OCR Fixes | QA Warnings |"
    )
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")

    for r in results:
        s = r["summary"]
        dropped = (
            f"{len(s['pages_dropped'])} ({s['pages_dropped'][:3]}...{s['pages_dropped'][-2:]})"
            if s["pages_dropped"]
            else "0"
        )
        total_fixes = sum(s["ocr_fixes_applied"].values())
        lines.append(
            f"| `{s['source_file']}` | {s['pages_total']} | {s['pages_extracted']} | {dropped} | "
            f"{s['tables_count']} | {s['footnotes_count']} | {s['page_boundary_joins']} | "
            f"{total_fixes} | {len(s['qa_warnings'])} |"
        )

    lines.extend(["", "## OCR Repairs & QA Warnings", ""])
    for r in results:
        s = r["summary"]
        lines.append(f"### `{s['source_file']}`")
        if s["ocr_fixes_applied"]:
            lines.append("- **OCR fixes applied:** " + ", ".join(f"`{k}`={v}" for k, v in s["ocr_fixes_applied"].items()))
        else:
            lines.append("- **OCR fixes applied:** None (native vector text or zero matches)")
        if s["qa_warnings"]:
            lines.append(f"- **QA warnings ({len(s['qa_warnings'])} total, showing up to 8):**")
            for w in s["qa_warnings"][:8]:
                lines.append(f"  - p.{w['page']} [{w['type']}]: `{w['snippet']}`")
        else:
            lines.append("- **QA warnings:** 0")
        lines.append("")

    # Verbatim sample excerpts from each extracted Markdown file
    md_by_name = {r["md_path"].name: r["md_path"].read_text(encoding="utf-8") for r in results}

    lines.extend(["## Verbatim Sample Excerpts", ""])

    if "Philippines_1987-en.md" in md_by_name:
        const_md = md_by_name["Philippines_1987-en.md"]
        lines.extend([
            "### 1. `Philippines_1987-en.md` — Preamble & Article I",
            "```markdown",
            extract_excerpt(const_md, r"## Preamble", 950),
            "```",
            "",
            "### 2. `Philippines_1987-en.md` — Article V (Suffrage)",
            "```markdown",
            extract_excerpt(const_md, r"## ARTICLE V\.", 750),
            "```",
            "",
        ])

    if "comres_11076_2024.md" in md_by_name:
        r76_md = md_by_name["comres_11076_2024.md"]
        lines.extend([
            "### 3. `comres_11076_2024.md` — Body Article I Excerpt",
            "```markdown",
            extract_excerpt(r76_md, r"ARTICLE\s+I", 850),
            "```",
            "",
            "### 4. `comres_11076_2024.md` — Extracted Table Excerpt",
            "```markdown",
            extract_excerpt(r76_md, r"\|.*CEF\s*NO\.", 1100),
            "```",
            "",
            "### 5. `comres_11076_2024.md` — Bilingual Form & Checkboxes Excerpt",
            "```markdown",
            extract_excerpt(r76_md, r"- \[ \]|ANNEX\s+D\b", 900),
            "```",
            "",
        ])

    if "comres_11086_2024.md" in md_by_name:
        r86_md = md_by_name["comres_11086_2024.md"]
        lines.extend([
            "### 6. `comres_11086_2024.md` — Resolution Body Excerpt",
            "```markdown",
            extract_excerpt(r86_md, r"RESOLUTION\s+NO\.|WHEREAS", 900),
            "```",
            "",
            "### 7. `comres_11086_2024.md` — Table & Footnotes Excerpt",
            "```markdown",
            extract_excerpt(r86_md, r"^\|[^\n]+\|\n\|[-:| ]+\|", 850),
            "```",
            "",
            "```markdown",
            extract_excerpt(r86_md, r"## Footnotes", 750),
            "```",
            "",
        ])

    report_path = out_dir / "extraction_report.md"
    report_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 PDF extraction only.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip PDFs whose .json already exists.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 1. Constitution
    const_json = OUT_DIR / "Philippines_1987-en.json"
    if args.skip_existing and const_json.exists() and (OUT_DIR / "Philippines_1987-en.md").exists():
        print("Skipping Philippines_1987-en.pdf (existing outputs found)", flush=True)
        results.append({
            "name": "Philippines_1987-en.pdf",
            "md_path": OUT_DIR / "Philippines_1987-en.md",
            "json_path": const_json,
            "cropped_pdf_path": OUT_DIR / "Philippines_1987-en_cropped.pdf",
            "summary": json.loads(const_json.read_text(encoding="utf-8")),
        })
    else:
        results.append(extract_constitution(CONSTITUTION_PDF, OUT_DIR))

    # 2. COMELEC Resolutions via Docling
    converter: DocumentConverter | None = None
    for idx, cfg in enumerate(COMELEC_CONFIGS, start=2):
        pdf_path = ROOT_DIR / cfg["filename"]
        stem = pdf_path.stem
        out_json = OUT_DIR / f"{stem}.json"
        out_md = OUT_DIR / f"{stem}.md"
        if args.skip_existing and out_json.exists() and out_md.exists():
            print(f"[{idx}/3] Skipping {cfg['filename']} (existing outputs found)", flush=True)
            results.append({
                "name": cfg["filename"],
                "md_path": out_md,
                "json_path": out_json,
                "summary": json.loads(out_json.read_text(encoding="utf-8")),
            })
            continue
        if converter is None:
            print("Initializing Docling converter (RapidOCR force_full_page_ocr=True)...", flush=True)
            converter = build_docling_converter()
        print(f"[{idx}/3] Starting {cfg['filename']}...", flush=True)
        results.append(extract_comelec_pdf(pdf_path, OUT_DIR, converter, cfg))

    report_path = generate_extraction_report(results, OUT_DIR)
    print(f"Extraction report written to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
