#!/usr/bin/env python3
"""
Phase 2 Step 1: Hierarchical Legal Chunking from data/extracted/*.json -> data/processed/rag_chunks.jsonl.

Reads strictly from data/extracted/ (never re-parses raw PDFs).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = ROOT_DIR / "data" / "extracted"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUT_CHUNKS = PROCESSED_DIR / "rag_chunks.jsonl"

MAX_CHUNK_CHARS = 2200

CONSTITUTION_HIGH_ARTICLES = {"III", "V", "VI", "VII", "IX", "X"}

ROLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Electoral Board", re.compile(r"\b(?:Electoral Board|EB\b|Chairperson|Poll Clerk|Third Member)\b", re.I)),
    ("DESO", re.compile(r"\b(?:DESO|DepEd Supervising Official)\b", re.I)),
    ("Support Staff", re.compile(r"\b(?:Support Staff|PPP SS|IP-SVR SS|PDL-SS)\b", re.I)),
    ("Watchers", re.compile(r"\bwatchers?\b", re.I)),
    ("Voters", re.compile(r"\bvoters?\b", re.I)),
    ("Candidates", re.compile(r"\bcandidates?\b", re.I)),
    ("Political Parties", re.compile(r"\b(?:political part(?:y|ies)|party-list|coalition)\b", re.I)),
    ("Mass Media", re.compile(r"\b(?:mass media|broadcast|television|radio|newspaper|social media|online)\b", re.I)),
    ("Election Officer", re.compile(r"\b(?:Election Officer|EO\b|PES\b|RED\b)\b", re.I)),
    ("SEB-PDL", re.compile(r"\b(?:SEB-PDL|Special Electoral Board|PDL-SPP|Detention Center)\b", re.I)),
    ("IP/PWD/SC", re.compile(r"\b(?:Indigenous People|IP\b|Person(?:s)? with Disability|PWD|Senior Citizen|SC\b|APP\b|PPP\b|AVC\b)\b", re.I)),
]

TAGALOG_MARKERS_RE = re.compile(
    r"\b(?:Gawad|Kapahintulutan|Pagpapaubaya|Panunumpa|Halalan|Makabagong|Pahintulot|Botante)\b",
    re.I,
)

SECTION_11086_RE = re.compile(r"^SECT[iIl1oO]{1,3}ON\.?\s*(\d+)\b(.*)$", re.I)
SECTION_11076_RE = re.compile(r"^(?:SECTION|SEC)\.?\s*(\d+)\b(.*)$", re.I)
ARTICLE_RE = re.compile(r"^ARTICLE\s+([IVXLC]+)\b(.*)$", re.I)

OCR_SPELLING_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bSECT[iIl1oO]{1,3}ON\b", re.I), "SECTION"),
    (re.compile(r"\bCONSÚU?ELO B\. D[ÍI]OLA\b"), "CONSUELO B. DIOLA"),
    (re.compile(r"É"), "E"),
    (re.compile(r"″"), '"'),
    (re.compile(r"日\s+"), ""),
    (re.compile(r"\btheOffice\b"), "the Office"),
    (re.compile(r"\bGENERALPROVISIONS\b"), "GENERAL PROVISIONS"),
    (re.compile(r"\bOFVOTING\b"), "OF VOTING"),
    (re.compile(r"\bVOTINGIN\b"), "VOTING IN"),
    (re.compile(r"\bMISCELLANEOUSPROVISIONS\b"), "MISCELLANEOUS PROVISIONS"),
    (re.compile(r"\bSOCORRO B\.INTING\b"), "SOCORRO B. INTING"),
    (re.compile(r"\bNELSONJ\. CELIS\b"), "NELSON J. CELIS"),
    (re.compile(r"\bjudgmènt\b"), "judgment"),
    (re.compile(r"\bDIAGNÓSTIC\b"), "DIAGNOSTIC"),
    (re.compile(r"▪\s*"), "- "),
    (re.compile(r'RECEIPT™\'?'), 'RECEIPT" '),
    (re.compile(r"TRANŠMISSION"), "TRANSMISSION"),
    (re.compile(r"\bBANGSAMOROPARLIAMENTARY\b"), "BANGSAMORO PARLIAMENTARY"),
    (re.compile(r"\bBARMMELECTIONS\b"), "BARMM ELECTIONS"),
    (re.compile(r"\bOfficialBallots\b"), "Official Ballots"),
    (re.compile(r"\bestablishedprecincts\b"), "established precincts"),
    (re.compile(r"\bconstitutedgovernment\b"), "constituted government"),
    (re.compile(r"\bCountingMachine\b"), "Counting Machine"),
    (re.compile(r"\bTEMPORARYAPPOINTMENT\b"), "TEMPORARY APPOINTMENT"),
    (re.compile(r"\bCERTIFICATEOF\b"), "CERTIFICATE OF"),
    (re.compile(r"\bPROTESTAND\b"), "PROTEST AND"),
    (re.compile(r"\bNGKAPAHINTULUTAN\b"), "NG KAPAHINTULUTAN"),
    (re.compile(r"\bWAIVERAND\b"), "WAIVER AND"),
    (re.compile(r"\bTHEAVC\b"), "THE AVC"),
    (re.compile(r"\bSVROF\b"), "SVR OF"),
    (re.compile(r"\bprintedor\b"), "printed or"),
    (re.compile(r"\bgovernmentowned\b"), "government-owned"),
    (re.compile(r"\bIhave\b"), "I have"),
    (re.compile(r"\bvoterregisteredunder\b"), "voter registered under"),
    (re.compile(r"\btheNational\b"), "the National"),
    (re.compile(r"\btheMinutes\b"), "the Minutes"),
    (re.compile(r"\btheMembers\b"), "the Members"),
    (re.compile(r"\btheVoting\b"), "the Voting"),
    (re.compile(r"\bthisResolution\b"), "this Resolution"),
    (re.compile(r"\bandAuthorization\b"), "and Authorization"),
    (re.compile(r"(?<=[a-z]),(?=[A-Za-z])"), ", "),
    (re.compile(r"\b(Promulgated):([A-Za-z])"), r"\1: \2"),
    (re.compile(r"\b([ivx]+)\.([A-Z][a-z])"), r"\1. \2"),
]


def normalize_ocr_spelling(text: str) -> str:
    """Apply deterministic OCR spelling, accent, and spacing normalizations."""
    out = text
    for pat, repl in OCR_SPELLING_RULES:
        out = pat.sub(repl, out)
    return out


def detect_roles(text: str) -> list[str]:
    return [role for role, pat in ROLE_PATTERNS if pat.search(text)]


def detect_language(text: str) -> str:
    return "en-tl" if TAGALOG_MARKERS_RE.search(text) else "en"


def serialize_markdown_table(md_table: str) -> str:
    """Create a deterministic row-serialized summary right below a Markdown table."""
    lines = [ln.strip() for ln in md_table.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return ""
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows: list[str] = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if not any(cells):
            continue
        # Detect merged section-banner rows where all cells are identical
        non_empty = [c for c in cells if c]
        if len(non_empty) >= 2 and len(set(non_empty)) == 1:
            rows.append(f"[Category: {non_empty[0]}]")
            continue
        pairs = []
        for idx, val in enumerate(cells):
            if not val:
                continue
            hdr = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx+1}"
            pairs.append(f"{hdr}: {val}")
        if pairs:
            rows.append("; ".join(pairs))
    if not rows:
        return ""
    return "Table Summary:\n" + "\n".join(f"- {r}" for r in rows)


def split_oversized_table_block(blk: dict[str, Any], max_chars: int = MAX_CHUNK_CHARS) -> list[dict[str, Any]]:
    """Split an oversized Markdown table block along category banners or row groups, repeating the header row."""
    raw_txt = blk["text"].strip()
    est_len = len(raw_txt) + len(serialize_markdown_table(raw_txt))
    if est_len <= max_chars:
        return [blk]

    lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 5:
        return [blk]
    hdr, sep = lines[0], lines[1]
    data_rows = lines[2:]

    sub_tables: list[list[str]] = []
    cur_rows: list[str] = []
    cur_len = len(hdr) + len(sep) + 4

    for row in data_rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        non_empty = [c for c in cells if c]
        is_banner = len(non_empty) >= 2 and len(set(non_empty)) == 1
        row_est = len(row) * 2 + 20  # account for both MD row and serialized Table Summary line

        # Start a new sub-table at category banners (if current has rows) or when size limit exceeded
        if cur_rows and ((is_banner and cur_len > max_chars * 0.45) or (cur_len + row_est > max_chars)):
            sub_tables.append(cur_rows)
            cur_rows = [row]
            cur_len = len(hdr) + len(sep) + row_est
        else:
            cur_rows.append(row)
            cur_len += row_est

    if cur_rows:
        sub_tables.append(cur_rows)

    out_blocks: list[dict[str, Any]] = []
    for rows in sub_tables:
        nb = dict(blk)
        nb["text"] = "\n".join([hdr, sep] + rows)
        out_blocks.append(nb)
    return out_blocks


def split_blocks_at_boundaries(
    blocks: list[dict[str, Any]],
    boundary_re: re.Pattern[str],
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[list[dict[str, Any]]]:
    """Split an oversized block list into sub-chunks at structural boundaries (sub-splitting large tables first)."""
    expanded: list[dict[str, Any]] = []
    for b in blocks:
        if b.get("type") == "table":
            expanded.extend(split_oversized_table_block(b, max_chars=max_chars))
        else:
            expanded.append(b)

    def est_blk_len(b: dict[str, Any]) -> int:
        t = b["text"].strip()
        if b.get("type") == "table":
            return len(t) + len(serialize_markdown_table(t)) + 20
        return len(t) + 2

    total_len = sum(est_blk_len(b) for b in expanded)
    if total_len <= max_chars or len(expanded) <= 1:
        return [expanded]

    broad_boundary_re = re.compile(r"^(?:\([a-z0-9]+\)|[A-Z]\.|[a-z]\.|\d+\.|NOTE:|##)", re.I)

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    curr_len = 0

    for blk in expanded:
        txt = blk["text"].strip()
        blen = est_blk_len(blk)
        is_tbl = blk.get("type") == "table"
        is_boundary = is_tbl or bool(boundary_re.match(txt)) or bool(broad_boundary_re.match(txt))
        # Also allow paragraph-boundary split if current chunk already exceeds max_chars
        if current and ((is_boundary and curr_len + blen > max_chars) or (curr_len >= max_chars)):
            groups.append(current)
            current = [blk]
            curr_len = blen
        else:
            current.append(blk)
            curr_len += blen

    if current:
        groups.append(current)
    return groups


def render_chunk_text(blocks: list[dict[str, Any]], footnotes: list[dict[str, Any]] | None = None) -> tuple[str, bool]:
    """Render block dicts into chunk text, appending row-serialized summaries to tables."""
    parts: list[str] = []
    has_table = False
    for blk in blocks:
        txt = normalize_ocr_spelling(blk["text"].strip())
        if not txt:
            continue
        if blk.get("type") == "table":
            has_table = True
            parts.append(txt)
            summary = serialize_markdown_table(txt)
            if summary:
                parts.append(summary)
        else:
            parts.append(txt)
    if footnotes:
        fn_lines = [f"- [p. {fn['page']}] {normalize_ocr_spelling(fn['text'])}" for fn in footnotes]
        parts.append("Footnotes:\n" + "\n".join(fn_lines))
    return "\n\n".join(parts).strip(), has_table


def make_chunk_record(
    chunk_id: str,
    section_key: str,
    source_file: str,
    law_or_resolution: str,
    effective_scope: str,
    article: str,
    section: str,
    blocks: list[dict[str, Any]],
    relevance_tier: str,
    footnotes: list[dict[str, Any]] | None = None,
    qa_warnings_by_page: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    pages = []
    for b in blocks:
        if b.get("page"):
            pages.append(int(b["page"]))
        if b.get("page_end"):
            pages.append(int(b["page_end"]))
    page_range = [min(pages), max(pages)] if pages else [1, 1]

    text, has_table = render_chunk_text(blocks, footnotes=footnotes)
    warnings: list[dict[str, Any]] = []
    if qa_warnings_by_page:
        for p in range(page_range[0], page_range[1] + 1):
            warnings.extend(qa_warnings_by_page.get(p, []))

    return {
        "chunk_id": chunk_id,
        "section_key": section_key,
        "source_file": source_file,
        "law_or_resolution": law_or_resolution,
        "effective_scope": effective_scope,
        "article": article,
        "section": section,
        "page_range": page_range,
        "roles": detect_roles(text),
        "language": detect_language(text),
        "relevance_tier": relevance_tier,
        "has_table": has_table,
        "footnotes": footnotes or [],
        "qa_warnings": warnings,
        "text": text,
    }


def chunk_constitution(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk Philippines_1987-en.json by Preamble -> Article -> Section."""
    chunks: list[dict[str, Any]] = []
    src = data["source_file"]
    law = data["law_or_resolution"]
    scope = data["effective_scope"]

    current_article = "Preamble"
    current_art_roman = "Preamble"
    current_sub_heading = ""
    current_section = "Preamble"
    buf: list[dict[str, Any]] = []

    def flush_group() -> None:
        nonlocal buf
        if not buf:
            return
        if current_art_roman == "Preamble":
            sec_key = "const_1987::Preamble"
            tier = "high"
        elif current_art_roman == "I" and current_section == "Article Text":
            sec_key = "const_1987::ARTICLE I"
            tier = "high"
        else:
            sec_key = f"const_1987::ARTICLE {current_art_roman}::{current_section}"
            tier = "high" if current_art_roman in CONSTITUTION_HIGH_ARTICLES else "background"

        sub_groups = split_blocks_at_boundaries(buf, re.compile(r"^\d+\.\s+"), MAX_CHUNK_CHARS)
        for idx, grp in enumerate(sub_groups, start=1):
            suffix = f"_part{idx}" if len(sub_groups) > 1 else ""
            safe_sec = re.sub(r"[^A-Za-z0-9]+", "_", f"{current_art_roman}_{current_section}").strip("_")
            cid = f"const1987_{safe_sec}{suffix}"
            prefix_line = f"{current_article}" + (f" ({current_sub_heading})" if current_sub_heading else "")
            if current_section not in ("Preamble", "Article Text"):
                prefix_line += f" — {current_section}"
            header_blk = {"page": grp[0]["page"], "page_end": grp[0].get("page_end", grp[0]["page"]), "type": "heading", "text": prefix_line}
            chunks.append(
                make_chunk_record(
                    chunk_id=cid,
                    section_key=sec_key,
                    source_file=src,
                    law_or_resolution=law,
                    effective_scope=scope,
                    article=current_article,
                    section=current_section,
                    blocks=[header_blk] + grp,
                    relevance_tier=tier,
                )
            )
        buf = []

    for blk in data["blocks"]:
        btype = blk["type"]
        txt = blk["text"].strip()
        if btype == "title":
            flush_group()
            current_article = "Preamble"
            current_art_roman = "Preamble"
            current_sub_heading = ""
            current_section = "Preamble"
        elif btype == "article_heading":
            flush_group()
            # Clean duplicated trailing sub-heading artifact on Article II if present
            txt_clean = re.sub(r"(STATE POLICIES)\s+PRINCIPLES\b.*$", r"\1", txt).strip()
            current_article = txt_clean
            m_art = ARTICLE_RE.match(txt_clean)
            current_art_roman = m_art.group(1).upper() if m_art else txt_clean
            current_sub_heading = ""
            current_section = "Article Text"
        elif btype == "sub_heading":
            # Only treat as sub_heading within Article (e.g. PRINCIPLES / STATE POLICIES)
            if current_section == "Article Text":
                current_sub_heading = txt
            else:
                flush_group()
                current_sub_heading = txt
        elif btype == "section_heading":
            flush_group()
            current_section = txt
        else:
            buf.append(blk)

    flush_group()
    return chunks


def chunk_comres_11086(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk comres_11086_2024.json by Preamble and SECTION N (splitting long sections by (a), (b), ...)."""
    chunks: list[dict[str, Any]] = []
    src = data["source_file"]
    law = data["law_or_resolution"]
    scope = data["effective_scope"]

    fn_by_page: dict[int, list[dict[str, Any]]] = {}
    for fn in data.get("footnotes", []):
        fn_by_page.setdefault(int(fn["page"]), []).append(fn)

    warn_by_page: dict[int, list[dict[str, Any]]] = {}
    for w in data.get("qa_warnings", []):
        warn_by_page.setdefault(int(w["page"]), []).append(w)

    current_section = "Preamble"
    current_sec_key = "comres_11086::Preamble"
    buf: list[dict[str, Any]] = []

    def flush_section() -> None:
        nonlocal buf
        if not buf:
            return
        sub_groups = split_blocks_at_boundaries(buf, re.compile(r"^\([a-z]\)\s+"), MAX_CHUNK_CHARS)
        for idx, grp in enumerate(sub_groups, start=1):
            pages_in_grp = sorted({int(b["page"]) for b in grp if b.get("page")})
            grp_fns = []
            for p in pages_in_grp:
                grp_fns.extend(fn_by_page.get(p, []))
            suffix = f"_part{idx}" if len(sub_groups) > 1 else ""
            safe_sec = re.sub(r"[^A-Za-z0-9]+", "_", current_section).strip("_")
            cid = f"comres11086_{safe_sec}{suffix}"
            chunks.append(
                make_chunk_record(
                    chunk_id=cid,
                    section_key=current_sec_key,
                    source_file=src,
                    law_or_resolution=law,
                    effective_scope=scope,
                    article="General Provisions",
                    section=current_section,
                    blocks=grp,
                    relevance_tier="high",
                    footnotes=grp_fns,
                    qa_warnings_by_page=warn_by_page,
                )
            )
        buf = []

    for blk in data["blocks"]:
        txt = blk["text"].strip()
        m_sec = SECTION_11086_RE.match(txt)
        if m_sec and blk["type"] in ("paragraph", "heading", "list_item"):
            flush_section()
            sec_num = m_sec.group(1)
            current_section = f"SECTION {sec_num}"
            current_sec_key = f"comres_11086::SECTION_{sec_num}"
            norm_blk = dict(blk)
            norm_blk["text"] = f"SECTION {sec_num}{m_sec.group(2)}"
            buf.append(norm_blk)
        elif txt.upper() in ("CERTIFICATION", "SO ORDERED.") and current_section != "Signatories & Certification":
            flush_section()
            current_section = "Signatories & Certification"
            current_sec_key = "comres_11086::Signatories"
            buf.append(blk)
        else:
            buf.append(blk)

    flush_section()
    return chunks


def get_annex_info_11076(page_no: int) -> tuple[str, str]:
    """Deterministic Annex/Form grouping for comres_11076 pages 55-98."""
    if page_no == 55:
        return "ANNEX A", "Written Order to PNP"
    if 56 <= page_no <= 77:
        return "ANNEX B", "ACM Operation Procedures"
    if 78 <= page_no <= 79:
        return "ANNEX C", "List of Supplies and Materials for Election Day"
    if 80 <= page_no <= 81:
        return "ANNEX D / D-1", "Waiver and Authorization Form (Gawad ng Kapahintulutan/Pagpapaubaya)"
    if 82 <= page_no <= 83:
        return "ANNEX E", "Election Forms, Documents and Supplies for PPP and S-PPP"
    if page_no == 84:
        return "ANNEX F", "PPP and S-PPP Voter Turnout Form"
    if page_no == 85:
        return "ANNEX F-1", "PDL-SPP and Escorted PDL Voter Turnout Form"
    if page_no == 86:
        return "ANNEX F-2", "IP Voter Turnout Form (AVC and SPP)"
    if 87 <= page_no <= 89:
        return "ANNEX G", "Election Forms, Documents and Supplies for PDL-SPP"
    if 90 <= page_no <= 92:
        return "ANNEX H", "Election Forms, Documents and Supplies for AVC and E-SPP"
    if 93 <= page_no <= 94:
        return "ANNEX I", "Election Forms, Documents and Supplies for SVR of C-SPP"
    if page_no == 95:
        return "C.E. Forms A30 / A31", "Temporary Appointment and Oath of EB/Support Staff"
    if page_no == 96:
        return "C.E. Form A35", "Certificate of Challenge/Protest and Decision of the Board"
    if page_no == 97:
        return "C.E. Form A39", "Oath of Voter Challenged for Illegal Acts"
    return "C.E. Form A40", "Oath to Identify a Challenged Voter"


def chunk_comres_11076(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk comres_11076_2024.json by Article->Section (P1-54) and Annex/Procedure (P55-98)."""
    chunks: list[dict[str, Any]] = []
    src = data["source_file"]
    law = data["law_or_resolution"]
    scope = data["effective_scope"]

    warn_by_page: dict[int, list[dict[str, Any]]] = {}
    for w in data.get("qa_warnings", []):
        warn_by_page.setdefault(int(w["page"]), []).append(w)

    # Split blocks into Main Resolution (P1-54) vs Annexes & Procedures (P55-98)
    main_blocks = [b for b in data["blocks"] if int(b["page"]) <= 54]
    annex_blocks = [b for b in data["blocks"] if int(b["page"]) >= 55]

    # --- Part A: Pages 1-54 ---
    current_article = "Preamble"
    current_art_key = "Preamble"
    current_section = "Preamble"
    current_sec_key = "comres_11076::Preamble"
    buf: list[dict[str, Any]] = []

    def flush_main() -> None:
        nonlocal buf
        if not buf:
            return
        sub_groups = split_blocks_at_boundaries(buf, re.compile(r"^\([a-z]\)\s+"), MAX_CHUNK_CHARS)
        for idx, grp in enumerate(sub_groups, start=1):
            suffix = f"_part{idx}" if len(sub_groups) > 1 else ""
            safe_id = re.sub(r"[^A-Za-z0-9]+", "_", f"{current_art_key}_{current_section}").strip("_")
            cid = f"comres11076_{safe_id}{suffix}"
            chunks.append(
                make_chunk_record(
                    chunk_id=cid,
                    section_key=current_sec_key,
                    source_file=src,
                    law_or_resolution=law,
                    effective_scope=scope,
                    article=current_article,
                    section=current_section,
                    blocks=grp,
                    relevance_tier="high",
                    qa_warnings_by_page=warn_by_page,
                )
            )
        buf = []

    pending_art_intro: list[dict[str, Any]] = []

    for blk in main_blocks:
        txt = blk["text"].strip()
        m_art = ARTICLE_RE.match(txt)
        m_sec = SECTION_11076_RE.match(txt)
        if m_art and blk["type"] == "heading":
            flush_main()
            current_article = normalize_ocr_spelling(txt)
            current_art_key = f"ARTICLE_{m_art.group(1).upper()}"
            current_section = "Article Intro"
            current_sec_key = f"comres_11076::{current_art_key}::Intro"
            # Hold standalone Article heading to prepend to its first section (avoids 20-char orphan chunks)
            pending_art_intro = [blk]
        elif m_sec and blk["type"] in ("paragraph", "heading", "list_item"):
            flush_main()
            sec_num = m_sec.group(1)
            current_section = f"SEC. {sec_num}"
            current_sec_key = f"comres_11076::{current_art_key}::SEC_{sec_num}"
            if pending_art_intro:
                buf.extend(pending_art_intro)
                pending_art_intro = []
            buf.append(blk)
        elif txt.upper() in ("SO ORDERED.", "CERTIFICATION") and current_section != "Signatories & Certification":
            flush_main()
            current_section = "Signatories & Certification"
            current_sec_key = "comres_11076::Signatories"
            buf.append(blk)
        else:
            if pending_art_intro:
                # Non-section subtitle immediately under Article header (e.g. 'PERSONS DEPRIVED OF LIBERTY (PDL) VOTING')
                pending_art_intro.append(blk)
            else:
                buf.append(blk)
    if pending_art_intro:
        buf.extend(pending_art_intro)
        pending_art_intro = []
    flush_main()

    # --- Part B: Pages 55-98 (Annexes & Procedures) ---
    # Group blocks by Annex/Form unit first
    annex_groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    for blk in annex_blocks:
        annex_code, annex_title = get_annex_info_11076(int(blk["page"]))
        if annex_groups and annex_groups[-1][0] == annex_code:
            annex_groups[-1][2].append(blk)
        else:
            annex_groups.append((annex_code, annex_title, [blk]))

    for annex_code, annex_title, grp_blocks in annex_groups:
        safe_annex = re.sub(r"[^A-Za-z0-9]+", "_", annex_code).strip("_")
        if annex_code == "ANNEX B":
            # Sub-chunk Annex B by Sec. / major procedure headings + top-level numbered steps
            sub_sec = "Sec. 1-2 (Scope & FTS)"
            sub_buf: list[dict[str, Any]] = []
            part_counter: dict[str, int] = {}

            def flush_annex_b() -> None:
                nonlocal sub_buf
                if not sub_buf:
                    return
                step_groups = split_blocks_at_boundaries(sub_buf, re.compile(r"^\d+\.\s+"), MAX_CHUNK_CHARS)
                for s_idx, s_grp in enumerate(step_groups, start=1):
                    part_counter[sub_sec] = part_counter.get(sub_sec, 0) + 1
                    safe_sub = re.sub(r"[^A-Za-z0-9]+", "_", sub_sec).strip("_")
                    sec_key = f"comres_11076::ANNEX_B::{safe_sub}"
                    cid = f"comres11076_ANNEX_B_{safe_sub}_part{part_counter[sub_sec]}"
                    chunks.append(
                        make_chunk_record(
                            chunk_id=cid,
                            section_key=sec_key,
                            source_file=src,
                            law_or_resolution=law,
                            effective_scope=scope,
                            article=f"{annex_code}: {annex_title}",
                            section=sub_sec,
                            blocks=s_grp,
                            relevance_tier="high",
                            qa_warnings_by_page=warn_by_page,
                        )
                    )
                sub_buf = []

            for b in grp_blocks:
                t = b["text"].strip()
                if b["type"] == "heading" and t in ("FINAL TESTING AND SEALING OF ACM", "ELECTION DAY"):
                    flush_annex_b()
                    sub_sec = t.title()
                    sub_buf.append(b)
                elif re.match(r"^Sec\.?\s*4\b", t, re.I):
                    flush_annex_b()
                    sub_sec = "Sec. 4 (Additional Procedures)"
                    sub_buf.append(b)
                else:
                    sub_buf.append(b)
            flush_annex_b()
        else:
            sec_key = f"comres_11076::{safe_annex}"
            sub_groups = split_blocks_at_boundaries(grp_blocks, re.compile(r"^(?:[A-Z]\.|I+\.|##)"), MAX_CHUNK_CHARS)
            for idx, s_grp in enumerate(sub_groups, start=1):
                suffix = f"_part{idx}" if len(sub_groups) > 1 else ""
                cid = f"comres11076_{safe_annex}{suffix}"
                chunks.append(
                    make_chunk_record(
                        chunk_id=cid,
                        section_key=sec_key,
                        source_file=src,
                        law_or_resolution=law,
                        effective_scope=scope,
                        article=f"{annex_code}: {annex_title}",
                        section=annex_code,
                        blocks=s_grp,
                        relevance_tier="high",
                        qa_warnings_by_page=warn_by_page,
                    )
                )

    return chunks


def clean_chunk_text_for_md(text: str, garble_counter: list[int]) -> str:
    """Strip OCR-garbled lines and empty table rows while keeping tables, summaries, checkboxes, and footnotes."""
    garble_re = re.compile(r"(?:\b[a-zA-Z]{1,2}\s+){4,}")
    spaced_re = re.compile(r"(?:\b[a-zA-Z]\s+){4,}[a-zA-Z]\b")
    out_lines: list[str] = []
    for raw in text.splitlines():
        ln = raw.rstrip()
        stripped = ln.strip()
        if not stripped:
            out_lines.append("")
            continue
        if garble_re.search(stripped) or spaced_re.search(stripped):
            garble_counter[0] += 1
            continue
        if stripped.startswith("|") and not re.search(r"[A-Za-z0-9\-]", stripped):
            continue
        if stripped.startswith("|") and not re.search(r"[A-Za-z0-9]", stripped) and "---" not in stripped:
            continue
        # Normalize SECTiON / SECTioN -> SECTION
        ln = re.sub(r"\bSECT[iIl1]{1,2}ON\b", "SECTION", ln, flags=re.I)
        out_lines.append(ln)
    # Collapse 3+ consecutive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return cleaned


def export_cleaned_markdown(all_chunks: list[dict[str, Any]], cleaned_dir: Path) -> None:
    """Export cleaned, human-inspectable Markdown files per source PDF under data/processed/cleaned/."""
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for ch in all_chunks:
        by_src.setdefault(ch["source_file"], []).append(ch)

    for src_file, chunks in by_src.items():
        stem = Path(src_file).stem
        out_path = cleaned_dir / f"{stem}_cleaned.md"
        law = chunks[0]["law_or_resolution"]
        scope = chunks[0]["effective_scope"]
        garble_counter = [0]

        lines: list[str] = [
            f"# {law}",
            "",
            f"<!-- Cleaned Export | Source: {src_file} | Scope: {scope} | Hierarchical Chunks: {len(chunks)} -->",
            "",
        ]
        prev_art = None
        prev_sec = None

        for ch in chunks:
            art = ch["article"]
            sec = ch["section"]
            if art != prev_art:
                lines.extend([f"## {art}", ""])
                prev_art = art
                prev_sec = None
            if sec and sec != art and sec != prev_sec and sec not in ("Article Text", "Article Intro"):
                lines.extend([f"### {sec}", ""])
                prev_sec = sec

            body = clean_chunk_text_for_md(ch["text"], garble_counter)
            # Avoid repeating Constitution's synthetic first line if it duplicates the emitted heading
            if src_file == "Philippines_1987-en.pdf":
                body_lines = body.splitlines()
                if body_lines and (body_lines[0].startswith(art) or body_lines[0] == "Preamble"):
                    body = "\n".join(body_lines[1:]).lstrip()
            if body:
                lines.extend([body, ""])

        out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"Exported cleaned Markdown: {out_path} ({size_kb:.1f} KB | garbled_lines_stripped={garble_counter[0]})"
        )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_dir = PROCESSED_DIR / "cleaned"

    const_data = json.loads((EXTRACTED_DIR / "Philippines_1987-en.json").read_text(encoding="utf-8"))
    r86_data = json.loads((EXTRACTED_DIR / "comres_11086_2024.json").read_text(encoding="utf-8"))
    r76_data = json.loads((EXTRACTED_DIR / "comres_11076_2024.json").read_text(encoding="utf-8"))

    all_chunks = (
        chunk_constitution(const_data)
        + chunk_comres_11086(r86_data)
        + chunk_comres_11076(r76_data)
    )

    # Ensure unique chunk_ids
    seen_ids: set[str] = set()
    for ch in all_chunks:
        base = ch["chunk_id"]
        cid = base
        k = 2
        while cid in seen_ids:
            cid = f"{base}_{k}"
            k += 1
        ch["chunk_id"] = cid
        seen_ids.add(cid)

    with OUT_CHUNKS.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    export_cleaned_markdown(all_chunks, cleaned_dir)

    by_src: dict[str, int] = {}
    for ch in all_chunks:
        by_src[ch["source_file"]] = by_src.get(ch["source_file"], 0) + 1
    tables_chunks = sum(1 for ch in all_chunks if ch["has_table"])
    fn_chunks = sum(1 for ch in all_chunks if ch["footnotes"])
    print(f"Wrote {len(all_chunks)} hierarchical chunks to {OUT_CHUNKS}")
    print(f"Counts by source: {by_src}")
    print(f"Chunks with tables: {tables_chunks} | Chunks with footnotes: {fn_chunks}")

    # Print 3 sample chunks (1 Constitution, 1 COMELEC 11086 with footnote/table, 1 COMELEC 11076 Annex)
    samples = [
        next(c for c in all_chunks if c["source_file"] == "Philippines_1987-en.pdf" and "ARTICLE V" in c["article"]),
        next(c for c in all_chunks if c["source_file"] == "comres_11086_2024.pdf" and c["has_table"]),
        next(c for c in all_chunks if c["source_file"] == "comres_11076_2024.pdf" and "ANNEX E" in c["article"]),
    ]
    for s in samples:
        print(f"\n--- SAMPLE CHUNK: {s['chunk_id']} ({s['section_key']}) ---")
        print(f"article={s['article']} | section={s['section']} | pages={s['page_range']} | roles={s['roles']} | lang={s['language']} | tier={s['relevance_tier']}")
        print(s["text"][:600])


if __name__ == "__main__":
    main()
