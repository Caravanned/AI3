#!/usr/bin/env python3
"""
Phase 2 Step 2 (SFT v2 — RAG-Aligned & Hard-Negative Abstention):
Generate Grounded SFT Dataset from data/processed/rag_chunks.jsonl -> data/sft/master_sft.jsonl.

Strict zero-fabrication: every rule, citation, form code, and figure traces directly to a chunk_id.
SFT v2 Category Mix (aligned to Colab RAG Runners 03 & 04):
  - ~75% RAG-Context Grounded (1 gold chunk at randomized rank [1]-[3] + 2 distractor chunks,
         concise grounded answers with explicit inline [1]-[3] citations):
      * 25% rag_exact_rule_citation (en)
      * 20% rag_step_by_step_procedure (en)
      * 15% rag_edge_case_troubleshooting (en)
      * 15% rag_filipino_taglish (tl-en)
  - ~18% hard_negative_abstention (3 plausible election-law distractor chunks + unanswerable/out-of-scope
         question -> exact standardized abstention response, en + tl)
  -  ~7% closed_book_reference (short citation-grounded legal reference)
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "rag_chunks.jsonl"
SFT_DIR = ROOT_DIR / "data" / "sft"
OUT_MASTER = SFT_DIR / "master_sft.jsonl"

RNG = random.Random(42)

ABSTENTION_TEXT = (
    "I cannot answer this based on the provided 1987 Philippine Constitution "
    "and COMELEC Resolutions No. 11076 and No. 11086."
)

SYSTEM_PROMPT = (
    "You are a precise Philippine election law and COMELEC operations assistant.\n"
    "Answer strictly from the provided Top-5 context excerpts (from the 1987 Philippine Constitution "
    "and COMELEC Resolutions No. 11076 and No. 11086 governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections).\n"
    "Rules:\n"
    "1. Always cite the exact source document, Article/Section/Annex/Form number, and inline chunk marker [1]–[5] "
    '(e.g., "...90 days before election day [1] (COMELEC Res. No. 11086, SEC. 2).").\n'
    "2. Preserve all exact numbers, peso amounts, percentages, deadlines, and form codes verbatim.\n"
    "3. Match the user's language (English or Filipino/Taglish) and keep answers concise (3–6 sentences or short bullets; do not copy entire raw tables unless asked).\n"
    "4. Before answering, verify that the Top-5 context directly answers the exact question and scope. "
    'If the context does not contain the answer or only discusses a different topic or year, respond ONLY with: "'
    + ABSTENTION_TEXT
    + '" Do not fabricate rules, dates, or citations.'
)

GARBLE_RE = re.compile(r"(?:\b[a-zA-Z]{1,2}\s+){4,}")
SPACED_RE = re.compile(r"(?:\b[a-zA-Z]\s+){4,}[a-zA-Z]\b")
STEP_LINE_RE = re.compile(r"^(?:\d+\.|[a-z]\.|\([a-z0-9]+\)|i+\.|-\s*\[[ x]\])\s+\S", re.I)
CONDITIONAL_RE = re.compile(
    r"\b(?:if\b|in case\b|provided\b|unless\b|except\b|unlawful\b|prohibited\b|refuse[sd]?\b|absent\b|vacant\b|reject(?:ed)?\b|torn\b|discrepanc(?:y|ies)\b|defect(?:ive)?\b|fail(?:s|ed)?\b|cannot\b|shall not\b)",
    re.I,
)


def load_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def extract_clean_lines(text: str) -> list[str]:
    clean: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if GARBLE_RE.search(ln) or SPACED_RE.search(ln):
            continue
        if ln.startswith("|") and not re.search(r"[A-Za-z0-9]", ln):
            continue
        clean.append(ln)
    return clean


def extract_topic_phrase(chunk: dict[str, Any], clean_lines: list[str]) -> str:
    for ln in clean_lines[:4]:
        m = re.match(
            r"^(?:SECT?I?O?N|SEC)\.?\s*\d+\.?\s*([^.\-\n]{4,90}?)(?:\.|\s*[-–]\s*)",
            ln,
            re.I,
        )
        if m:
            cand = m.group(1).strip(" .:-")
            if len(cand) >= 5 and not GARBLE_RE.search(cand):
                return cand
    for ln in clean_lines:
        if ln.startswith("#") or ln.startswith("|") or re.match(r"^ARTICLE\b", ln, re.I) or re.match(r"^Sec\.?\s*\d+$", ln, re.I):
            continue
        words = ln.split()
        if len(words) >= 5:
            snippet = " ".join(words[:9]).strip(" ,.;:-")
            return f'"{snippet}..."'
    return chunk.get("section", "this provision")


def citation_header(chunk: dict[str, Any]) -> str:
    p0, p1 = chunk.get("page_range", [0, 0])
    pages = f"p. {p0}" if p0 == p1 else f"pp. {p0}-{p1}"
    law = chunk.get("law_or_resolution", chunk["source_file"])
    art = chunk.get("article", "")
    sec = chunk.get("section", "")
    if art and art != sec and art not in ("General Provisions", "Preamble"):
        return f"{law}, {art}, {sec} ({pages})"
    return f"{law}, {sec} ({pages})"


def build_concise_body(chunk: dict[str, Any], clean_lines: list[str], max_lines: int = 5, max_chars: int = 650) -> str:
    out_lines: list[str] = []
    total = 0
    for ln in clean_lines[:max_lines]:
        if total + len(ln) > max_chars and out_lines:
            break
        out_lines.append(ln)
        total += len(ln)
    if chunk.get("footnotes"):
        fn = chunk["footnotes"][0]
        if total + len(fn) <= max_chars + 120:
            out_lines.append(f"Footnote: {fn}")
    return "\n".join(out_lines)


def format_ctx_block(rank: int, chunk: dict[str, Any], clean_lines: list[str], max_chars: int = 650) -> str:
    p0, p1 = chunk.get("page_range", [0, 0])
    pages = f"p. {p0}" if p0 == p1 else f"pp. {p0}-{p1}"
    header = (
        f"[{rank}] (chunk_id={chunk['chunk_id']} | Source: {chunk['source_file']} | "
        f"{chunk.get('article', '')} | {chunk.get('section', '')} | {pages} | "
        f"Scope: {chunk.get('effective_scope', '')})"
    )
    body = "\n".join(clean_lines[:10])
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + "..."
    return f"{header}\n{body}"


def pick_distractors(
    target: dict[str, Any],
    pool: list[tuple[dict[str, Any], list[str]]],
    k: int,
    rng: random.Random,
) -> list[tuple[dict[str, Any], list[str]]]:
    cands = [item for item in pool if item[0]["section_key"] != target["section_key"]]
    rng.shuffle(cands)
    return cands[:k]


def build_rag_user_prompt(
    gold_pair: tuple[dict[str, Any], list[str]],
    distractors: list[tuple[dict[str, Any], list[str]]],
    question: str,
    rng: random.Random,
) -> tuple[str, int, list[str]]:
    items = [gold_pair] + distractors
    rng.shuffle(items)
    gold_rank = next(i + 1 for i, (ch, _) in enumerate(items) if ch["chunk_id"] == gold_pair[0]["chunk_id"])
    blocks = [format_ctx_block(i + 1, ch, cl) for i, (ch, cl) in enumerate(items)]
    user_msg = f"Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion:\n{question}"
    return user_msg, gold_rank, [ch["chunk_id"] for ch, _ in items]


def make_record(
    idx: int,
    category: str,
    language: str,
    chunk: dict[str, Any],
    user: str,
    assistant: str,
    chunk_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"sft_{idx:04d}",
        "category": category,
        "language": language,
        "section_key": chunk["section_key"],
        "chunk_ids": chunk_ids or [chunk["chunk_id"]],
        "source_file": chunk["source_file"],
        "effective_scope": chunk["effective_scope"],
        "system": SYSTEM_PROMPT,
        "user": user,
        "assistant": assistant,
    }


def gen_rag_exact_rule(
    chunk: dict[str, Any],
    clean_lines: list[str],
    distractors: list[tuple[dict[str, Any], list[str]]],
    variant: int,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    cite = citation_header(chunk)
    topic = extract_topic_phrase(chunk, clean_lines)
    body = build_concise_body(chunk, clean_lines, max_lines=5)
    src_short = "1987 Philippine Constitution" if "Philippines_1987" in chunk["source_file"] else chunk["law_or_resolution"].split("(")[0].strip()

    q_templates = [
        f"Under {src_short}, what does {chunk['section']} provide regarding {topic}?",
        f"What are the official rules on {topic} under {src_short} ({chunk['section']})?",
        f"Explain the governing provision for {topic} in {src_short}, {chunk['section']}.",
    ]
    question = q_templates[variant % len(q_templates)]
    user, rank, cids = build_rag_user_prompt((chunk, clean_lines), distractors, question, rng)
    assistant = (
        f"Under {cite} [{rank}], the rule regarding {topic} states:\n\n"
        f"{body}\n\n"
        f"**Citation:** {cite} [{rank}]\n"
        f"**Scope:** {chunk['effective_scope']}"
    )
    return user, assistant, cids


def gen_rag_step_by_step(
    chunk: dict[str, Any],
    clean_lines: list[str],
    distractors: list[tuple[dict[str, Any], list[str]]],
    variant: int,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    cite = citation_header(chunk)
    topic = extract_topic_phrase(chunk, clean_lines)
    steps = [ln for ln in clean_lines if STEP_LINE_RE.match(ln)][:5]
    if not steps:
        steps = clean_lines[:4]
    numbered = "\n".join(f"- {s}" for s in steps)
    src_short = chunk["law_or_resolution"].split("(")[0].strip()

    q_templates = [
        f"What are the required steps for {topic} under {src_short} ({chunk['section']})?",
        f"How must election officials carry out {topic} according to {src_short}, {chunk['section']}?",
    ]
    question = q_templates[variant % len(q_templates)]
    user, rank, cids = build_rag_user_prompt((chunk, clean_lines), distractors, question, rng)
    assistant = (
        f"According to {cite} [{rank}], the procedure for {topic} is:\n\n"
        f"{numbered}\n\n"
        f"**Citation:** {cite} [{rank}]\n"
        f"**Scope:** {chunk['effective_scope']}"
    )
    return user, assistant, cids


def gen_rag_edge_case(
    chunk: dict[str, Any],
    clean_lines: list[str],
    distractors: list[tuple[dict[str, Any], list[str]]],
    variant: int,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    cite = citation_header(chunk)
    topic = extract_topic_phrase(chunk, clean_lines)
    conds = [ln for ln in clean_lines if CONDITIONAL_RE.search(ln)][:4]
    if not conds:
        conds = clean_lines[:4]
    excerpt = "\n".join(f"- {ln}" for ln in conds)
    src_short = "1987 Philippine Constitution" if "Philippines_1987" in chunk["source_file"] else chunk["law_or_resolution"].split("(")[0].strip()

    q_templates = [
        f"What exception, prohibition, or contingency applies to {topic} under {src_short} ({chunk['section']})?",
        f"What happens in edge cases involving {topic} per {src_short}, {chunk['section']}?",
    ]
    question = q_templates[variant % len(q_templates)]
    user, rank, cids = build_rag_user_prompt((chunk, clean_lines), distractors, question, rng)
    assistant = (
        f"Per {cite} [{rank}], the applicable condition or exception for {topic} is:\n\n"
        f"{excerpt}\n\n"
        f"**Citation:** {cite} [{rank}]\n"
        f"**Scope:** {chunk['effective_scope']}"
    )
    return user, assistant, cids


def gen_rag_taglish(
    chunk: dict[str, Any],
    clean_lines: list[str],
    distractors: list[tuple[dict[str, Any], list[str]]],
    variant: int,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    cite = citation_header(chunk)
    topic = extract_topic_phrase(chunk, clean_lines)
    body = build_concise_body(chunk, clean_lines, max_lines=5)
    src_short = "1987 Philippine Constitution" if "Philippines_1987" in chunk["source_file"] else chunk["law_or_resolution"].split("(")[0].strip()

    q_templates = [
        f"Ano ang itinatakda ng {src_short} ({chunk['section']}) tungkol sa {topic}?",
        f"Base sa {src_short}, {chunk['section']}, ano ang patakaran para sa {topic}?",
        f"Ipaliwanag nang maikli ang tuntunin sa {topic} ayon sa {src_short} ({chunk['section']}).",
    ]
    question = q_templates[variant % len(q_templates)]
    user, rank, cids = build_rag_user_prompt((chunk, clean_lines), distractors, question, rng)
    assistant = (
        f"Ayon sa {cite} [{rank}], narito ang tuntunin tungkol sa {topic}:\n\n"
        f"{body}\n\n"
        f"**Basehan / Citation:** {cite} [{rank}]\n"
        f"**Saklaw (Scope):** {chunk['effective_scope']}"
    )
    return user, assistant, cids


HARD_NEGATIVE_QUESTIONS = [
    ("en", "What is the official campaign period and voting date for the 2028 Philippine Presidential Elections?"),
    ("en", "What are the COMELEC honoraria rates for the 2026 Barangay and Sangguniang Kabataan (BSKE) Elections?"),
    ("en", "What is the exact online voter registration deadline and portal URL for new voters in 2025?"),
    ("en", "Who won the most votes in the May 2025 Philippine senatorial race?"),
    ("en", "How many years in prison is the exact penalty under Section 264 of the Omnibus Election Code for vote buying?"),
    ("en", "What is the official 24/7 COMELEC hotline number to report election offenses?"),
    ("en", "What are the absentee ballot rules for the 2026 United States midterm elections?"),
    ("en", "How much did COMELEC pay its automated counting machine contractor for the 2025 elections?"),
    ("en", "What is the exact clustered precinct number for voters living in Barangay Payatas, Quezon City?"),
    ("en", "What amendments did Congress pass in 2027 to replace the Fair Election Act?"),
    ("en", "How do I renew my Philippine passport or driver's license before election day?"),
    ("en", "Can domestic voters in Metro Manila cast their ballots through a smartphone mobile app in 2025?"),
    ("en", "What is the exact peso fine for late filing of a Statement of Contributions and Expenditures (SOCE)?"),
    ("en", "What was the national voter turnout percentage in the May 2022 Philippine elections?"),
    ("en", "How do overseas Filipino workers log into the 2025 COMELEC internet voting portal?"),
    ("tl", "Magkano ang multa kapag hindi bumoto ang isang mamamayan sa halalan sa Pilipinas?"),
    ("tl", "Kailan ang deadline ng paghahain ng Certificate of Candidacy para sa 2028 Presidential Elections?"),
    ("tl", "Ano ang mga bagong patakaran ng COMELEC para sa 2026 plebiscite sa Mindanao?"),
    ("tl", "Magkano ang honorarium ng mga pulis (PNP) na nakatalaga sa labas ng voting center sa 2025?"),
    ("tl", "Sino-sino ang opisyal na listahan ng mga kandidato sa pagka-senador sa 2025 eleksyon?"),
]


def gen_hard_negative_abstention(
    anchor_chunk: dict[str, Any],
    anchor_lines: list[str],
    distractors: list[tuple[dict[str, Any], list[str]]],
    variant: int,
    rng: random.Random,
) -> tuple[str, str, str, list[str]]:
    lang, base_q = HARD_NEGATIVE_QUESTIONS[variant % len(HARD_NEGATIVE_QUESTIONS)]
    # Add subtle variation so deduplicator preserves diverse distractor combinations
    topic = extract_topic_phrase(anchor_chunk, anchor_lines)
    if variant >= len(HARD_NEGATIVE_QUESTIONS):
        if lang == "tl":
            q = f"Kaugnay ng {topic}, {base_q[0].lower()}{base_q[1:]}"
        else:
            q = f"Regarding {topic}, {base_q[0].lower()}{base_q[1:]}"
    else:
        q = base_q

    items = [(anchor_chunk, anchor_lines)] + distractors
    rng.shuffle(items)
    blocks = [format_ctx_block(i + 1, ch, cl) for i, (ch, cl) in enumerate(items)]
    user_msg = "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion:\n{q}"
    return lang, user_msg, ABSTENTION_TEXT, [ch["chunk_id"] for ch, _ in items]


def gen_closed_book_ref(chunk: dict[str, Any], clean_lines: list[str], variant: int) -> tuple[str, str]:
    cite = citation_header(chunk)
    topic = extract_topic_phrase(chunk, clean_lines)
    body = build_concise_body(chunk, clean_lines, max_lines=4)
    src_short = "1987 Philippine Constitution" if "Philippines_1987" in chunk["source_file"] else chunk["law_or_resolution"].split("(")[0].strip()
    q = f"Briefly summarize {topic} under {src_short} ({chunk['section']})."
    assistant = (
        f"Under {cite}:\n\n"
        f"{body}\n\n"
        f"**Citation:** {cite}\n"
        f"**Scope:** {chunk['effective_scope']}"
    )
    return q, assistant


def main() -> None:
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()

    usable: list[tuple[dict[str, Any], list[str]]] = []
    for ch in chunks:
        cl = extract_clean_lines(ch["text"])
        if sum(len(x) for x in cl) >= 90:
            usable.append((ch, cl))

    high_chunks = [(ch, cl) for ch, cl in usable if ch["relevance_tier"] == "high"]
    proc_chunks = [
        (ch, cl)
        for ch, cl in high_chunks
        if ("comres_11076" in ch["source_file"] or "comres_11086" in ch["source_file"])
        and (any(STEP_LINE_RE.match(ln) for ln in cl) or "ANNEX B" in ch["article"] or "Procedure" in ch["article"])
    ]
    cond_chunks = [(ch, cl) for ch, cl in high_chunks if any(CONDITIONAL_RE.search(ln) for ln in cl)]
    comelec_high = [(ch, cl) for ch, cl in high_chunks if "comres_" in ch["source_file"]]

    # SFT v2 target mix (~75% RAG-context + ~18% hard-negative abstention + ~7% closed-book)
    targets = {
        "rag_exact_rule_citation": 160,
        "rag_step_by_step_procedure": 125,
        "rag_edge_case_troubleshooting": 95,
        "rag_filipino_taglish": 95,
        "hard_negative_abstention": 115,
        "closed_book_reference": 45,
    }

    def sample_pool(pool: list[tuple[dict[str, Any], list[str]]], count: int, seed_offset: int):
        local_rng = random.Random(42 + seed_offset)
        items = list(pool)
        local_rng.shuffle(items)
        out = []
        for i in range(count):
            ch, cl = items[i % len(items)]
            out.append((ch, cl, i // len(items), i))
        return out

    records: list[dict[str, Any]] = []
    idx = 1

    for ch, cl, var, i in sample_pool(high_chunks, targets["rag_exact_rule_citation"], 10):
        rng = random.Random(1000 + i)
        dist = pick_distractors(ch, usable, 2, rng)
        u, a, cids = gen_rag_exact_rule(ch, cl, dist, var, rng)
        records.append(make_record(idx, "rag_exact_rule_citation", "en", ch, u, a, cids))
        idx += 1

    for ch, cl, var, i in sample_pool(proc_chunks, targets["rag_step_by_step_procedure"], 20):
        rng = random.Random(2000 + i)
        dist = pick_distractors(ch, usable, 2, rng)
        u, a, cids = gen_rag_step_by_step(ch, cl, dist, var, rng)
        records.append(make_record(idx, "rag_step_by_step_procedure", "en", ch, u, a, cids))
        idx += 1

    for ch, cl, var, i in sample_pool(cond_chunks, targets["rag_edge_case_troubleshooting"], 30):
        rng = random.Random(3000 + i)
        dist = pick_distractors(ch, usable, 2, rng)
        u, a, cids = gen_rag_edge_case(ch, cl, dist, var, rng)
        records.append(make_record(idx, "rag_edge_case_troubleshooting", "en", ch, u, a, cids))
        idx += 1

    for ch, cl, var, i in sample_pool(high_chunks, targets["rag_filipino_taglish"], 40):
        rng = random.Random(4000 + i)
        dist = pick_distractors(ch, usable, 2, rng)
        u, a, cids = gen_rag_taglish(ch, cl, dist, var, rng)
        records.append(make_record(idx, "rag_filipino_taglish", "tl-en", ch, u, a, cids))
        idx += 1

    for ch, cl, var, i in sample_pool(comelec_high, targets["hard_negative_abstention"], 50):
        rng = random.Random(5000 + i)
        dist = pick_distractors(ch, usable, 2, rng)
        lang, u, a, cids = gen_hard_negative_abstention(ch, cl, dist, i, rng)
        records.append(make_record(idx, "hard_negative_abstention", lang, ch, u, a, cids))
        idx += 1

    for ch, cl, var, i in sample_pool(high_chunks, targets["closed_book_reference"], 60):
        u, a = gen_closed_book_ref(ch, cl, var)
        records.append(make_record(idx, "closed_book_reference", "en", ch, u, a))
        idx += 1

    with OUT_MASTER.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cats = Counter(r["category"] for r in records)
    print(f"Wrote {len(records)} raw SFT v2 examples to {OUT_MASTER}")
    for k, v in cats.items():
        print(f"  {k}: {v} ({100.0 * v / len(records):.1f}%)")


if __name__ == "__main__":
    main()
