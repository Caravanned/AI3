#!/usr/bin/env python3
"""
Phase 2 Step 3: Deduplicate, Audit Citation/Figure Grounding, Split by section_key (90/10),
and Export Qwen 3.5 & Gemma 4 TRL prompt+completion JSONL datasets + validation_report.md.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "rag_chunks.jsonl"
SFT_DIR = ROOT_DIR / "data" / "sft"
MASTER_PATH = SFT_DIR / "master_sft.jsonl"
QWEN_DIR = SFT_DIR / "qwen35"
GEMMA_DIR = SFT_DIR / "gemma4"
REPORT_PATH = SFT_DIR / "validation_report.md"

DEDUP_THRESHOLD = 0.85
VAL_RATIO = 0.10
SEED = 42

# Patterns for grounding audit
CITE_SECTION_RE = re.compile(r"\b(?:SECTION|SEC|Sec)\.?\s*(\d+)\b")
CITE_ARTICLE_RE = re.compile(r"\bARTICLE\s+([IVXLC]+)\b")
CITE_ANNEX_RE = re.compile(r"\bANNEX\s+([A-Z](?:-\d+)?)\b", re.I)
CITE_CEF_RE = re.compile(r"\b(?:C\.?\s*E\.?\s*Form\s+No\.?|CEF\s+No\.?)\s*(A\d+(?:/A\d+)?)\b", re.I)
CITE_PESO_RE = re.compile(r"(?:₱|\bPhp\b|\bPHP\b|\bpesos?\s*\(p?\s*)\s*(\d+(?:,\d{3})*(?:\.\d{2})?)", re.I)
CITE_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
THOUGHT_TAG_RE = re.compile(r"<\|?thought\|?>", re.I)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def deduplicate_prompts(records: list[dict[str, Any]], threshold: float = DEDUP_THRESHOLD) -> tuple[list[dict[str, Any]], int]:
    """Remove near-duplicate user prompts (>0.85 SequenceMatcher similarity) within same category/language."""
    kept: list[dict[str, Any]] = []
    kept_norms: list[tuple[str, set[str]]] = []
    dropped = 0

    for rec in records:
        norm = normalize_prompt(rec["user"])
        tokens = set(norm.split())
        is_dup = False
        # Fast exact & token-Jaccard pre-filter before SequenceMatcher
        for prev_norm, prev_tokens in kept_norms:
            if norm == prev_norm:
                is_dup = True
                break
            if not tokens or not prev_tokens:
                continue
            jacc = len(tokens & prev_tokens) / len(tokens | prev_tokens)
            if jacc >= 0.65:
                if SequenceMatcher(None, norm, prev_norm).ratio() > threshold:
                    is_dup = True
                    break
        if is_dup:
            dropped += 1
        else:
            kept.append(rec)
            kept_norms.append((norm, tokens))
    return kept, dropped


def audit_grounding(records: list[dict[str, Any]], chunks_by_id: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify every chunk_id exists and every cited section/article/annex/form/figure is grounded."""
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rec in records:
        cids = rec.get("chunk_ids", [])
        if not cids or any(cid not in chunks_by_id for cid in cids):
            rejected.append({"id": rec["id"], "reason": "missing_chunk_id"})
            continue

        # Combine authoritative corpus text + metadata for the linked chunk(s)
        haystack_parts = []
        for cid in cids:
            ch = chunks_by_id[cid]
            haystack_parts.extend([
                ch.get("law_or_resolution", ""),
                ch.get("effective_scope", ""),
                ch.get("article", ""),
                ch.get("section", ""),
                ch.get("text", ""),
            ])
        haystack = "\n".join(haystack_parts)
        haystack_lower = haystack.lower()
        ans = rec["assistant"]

        failures: list[str] = []

        # 1. Section citations
        for sec_num in CITE_SECTION_RE.findall(ans):
            if not re.search(rf"\b(?:SECTION|SEC|Sec)\.?\s*{re.escape(sec_num)}\b", haystack):
                failures.append(f"ungrounded_section:{sec_num}")

        # 2. Article citations
        for art_rom in CITE_ARTICLE_RE.findall(ans):
            if not re.search(rf"\bARTICLE\s+{re.escape(art_rom)}\b", haystack, re.I):
                failures.append(f"ungrounded_article:{art_rom}")

        # 3. Annex citations
        for anx in CITE_ANNEX_RE.findall(ans):
            if not re.search(rf"\bANNEX\s+{re.escape(anx)}\b", haystack, re.I):
                failures.append(f"ungrounded_annex:{anx}")

        # 4. Form codes
        for cef in CITE_CEF_RE.findall(ans):
            if cef.lower() not in haystack_lower:
                failures.append(f"ungrounded_cef:{cef}")

        # 5. Peso figures & percentages
        for peso in CITE_PESO_RE.findall(ans):
            if peso not in haystack:
                failures.append(f"ungrounded_peso:{peso}")

        for pct in CITE_PCT_RE.findall(ans):
            if pct not in haystack:
                failures.append(f"ungrounded_pct:{pct}")

        if failures:
            rejected.append({"id": rec["id"], "reason": "; ".join(failures)})
        else:
            verified.append(rec)

    return verified, rejected


def section_grouped_split(records: list[dict[str, Any]], val_ratio: float = VAL_RATIO, seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into train/val grouped strictly by section_key (zero leakage)."""
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_key[rec["section_key"]].append(rec)

    keys = sorted(by_key.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    target_val_count = max(1, round(len(records) * val_ratio))
    val_keys: set[str] = set()
    val_count = 0
    for k in keys:
        if val_count >= target_val_count:
            break
        val_keys.add(k)
        val_count += len(by_key[k])

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for k, grp in by_key.items():
        if k in val_keys:
            val_rows.extend(grp)
        else:
            train_rows.extend(grp)

    # Assert zero leakage
    train_key_set = {r["section_key"] for r in train_rows}
    val_key_set = {r["section_key"] for r in val_rows}
    assert train_key_set.isdisjoint(val_key_set), "LEAKAGE DETECTED between train and val section_keys!"
    return train_rows, val_rows


def strip_historical_thoughts(text: str) -> str:
    """Ensure no Gemma thought channel markers exist in exported conversation text."""
    return THOUGHT_TAG_RE.sub("", text).strip()


def format_qwen35(rec: dict[str, Any]) -> dict[str, Any]:
    """Export Qwen 3.5 TRL prompt+completion format matching apply_chat_template(..., enable_thinking=False)."""
    sys_msg = rec["system"]
    usr_msg = rec["user"]
    asst_msg = rec["assistant"]
    prompt = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    completion = f"{asst_msg}<|im_end|>\n"
    return {
        "prompt": prompt,
        "completion": completion,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
            {"role": "assistant", "content": asst_msg},
        ],
        "metadata": {
            "id": rec["id"],
            "category": rec["category"],
            "language": rec["language"],
            "section_key": rec["section_key"],
            "chunk_ids": rec["chunk_ids"],
            "source_file": rec["source_file"],
            "effective_scope": rec["effective_scope"],
            "enable_thinking": False,
        },
    }


def format_gemma4(rec: dict[str, Any]) -> dict[str, Any]:
    """Export Gemma 4 native turn-token TRL prompt+completion format."""
    sys_msg = strip_historical_thoughts(rec["system"])
    usr_msg = strip_historical_thoughts(rec["user"])
    asst_msg = strip_historical_thoughts(rec["assistant"])
    prompt = (
        f"<|turn>system\n{sys_msg}<turn|>\n"
        f"<|turn>user\n{usr_msg}<turn|>\n"
        f"<|turn>model\n"
    )
    completion = f"{asst_msg}<turn|>\n"
    return {
        "prompt": prompt,
        "completion": completion,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
            {"role": "assistant", "content": asst_msg},
        ],
        "metadata": {
            "id": rec["id"],
            "category": rec["category"],
            "language": rec["language"],
            "section_key": rec["section_key"],
            "chunk_ids": rec["chunk_ids"],
            "source_file": rec["source_file"],
            "effective_scope": rec["effective_scope"],
        },
    }


def main() -> None:
    chunks = load_jsonl(CHUNKS_PATH)
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    raw_sft = load_jsonl(MASTER_PATH)

    deduped, dup_dropped = deduplicate_prompts(raw_sft, DEDUP_THRESHOLD)
    verified, rejected = audit_grounding(deduped, chunks_by_id)

    # Balance verified pool to SFT v2 target proportions (~75% RAG-grounded, ~18% hard-negative abstention, ~7% closed-book)
    target_weights = {
        "rag_exact_rule_citation": 0.25,
        "rag_step_by_step_procedure": 0.20,
        "rag_edge_case_troubleshooting": 0.15,
        "rag_filipino_taglish": 0.15,
        "hard_negative_abstention": 0.18,
        "closed_book_reference": 0.07,
    }
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in verified:
        by_cat[r["category"]].append(r)
    max_total = int(min(len(by_cat[c]) / w for c, w in target_weights.items() if len(by_cat[c]) > 0))
    balanced: list[dict[str, Any]] = []
    rng_bal = random.Random(SEED)
    for cat, w in target_weights.items():
        pool = list(by_cat[cat])
        rng_bal.shuffle(pool)
        take = min(len(pool), round(max_total * w))
        balanced.extend(pool[:take])
    verified = balanced

    # Update master_sft.jsonl to verified, deduplicated canonical set
    write_jsonl(MASTER_PATH, verified)

    train_raw, val_raw = section_grouped_split(verified, VAL_RATIO, SEED)

    qwen_train = [format_qwen35(r) for r in train_raw]
    qwen_val = [format_qwen35(r) for r in val_raw]
    gemma_train = [format_gemma4(r) for r in train_raw]
    gemma_val = [format_gemma4(r) for r in val_raw]

    write_jsonl(QWEN_DIR / "train.jsonl", qwen_train)
    write_jsonl(QWEN_DIR / "val.jsonl", qwen_val)
    write_jsonl(GEMMA_DIR / "train.jsonl", gemma_train)
    write_jsonl(GEMMA_DIR / "val.jsonl", gemma_val)

    # Verification assertions on exported splits
    q_tr_keys = {r["metadata"]["section_key"] for r in qwen_train}
    q_va_keys = {r["metadata"]["section_key"] for r in qwen_val}
    g_tr_keys = {r["metadata"]["section_key"] for r in gemma_train}
    g_va_keys = {r["metadata"]["section_key"] for r in gemma_val}
    assert q_tr_keys.isdisjoint(q_va_keys)
    assert g_tr_keys.isdisjoint(g_va_keys)
    assert all("<think>\n\n</think>\n\n" in r["prompt"] and r["completion"].endswith("<|im_end|>\n") for r in qwen_train + qwen_val)
    assert all(r["prompt"].startswith("<|turn>system\n") and "<|turn>model\n" in r["prompt"] and r["completion"].endswith("<turn|>\n") for r in gemma_train + gemma_val)

    # Build validation_report.md
    chunk_by_src = Counter(c["source_file"] for c in chunks)
    cat_counts = Counter(r["category"] for r in verified)
    target_pcts = {
        "exact_rule_citation": 25.0,
        "step_by_step_procedure": 25.0,
        "edge_case_troubleshooting": 15.0,
        "filipino_taglish": 15.0,
        "rag_grounded_context": 15.0,
        "temporal_scope_refusal": 5.0,
    }

    lines = [
        "# Phase 2 Dataset Validation Report",
        "",
        "## 1. Corpus & Hierarchical Chunks (`data/processed/rag_chunks.jsonl`)",
        "",
        f"- **Total RAG chunks:** {len(chunks)}",
        f"- **Chunks by source:** " + ", ".join(f"`{k}`={v}" for k, v in sorted(chunk_by_src.items())),
        f"- **Chunks containing Markdown tables:** {sum(1 for c in chunks if c['has_table'])}",
        f"- **Chunks containing footnotes:** {sum(1 for c in chunks if c['footnotes'])}",
        "",
        "## 2. SFT Pipeline & Grounding Audit",
        "",
        f"- **Raw generated examples:** {len(raw_sft)}",
        f"- **Dropped as near-duplicates (`>{DEDUP_THRESHOLD:.2f}` similarity):** {dup_dropped}",
        f"- **Rejected by grounding audit:** {len(rejected)}",
        f"- **Final verified canonical examples (`data/sft/master_sft.jsonl`):** {len(verified)}",
        f"- **Section-grouped 90/10 split:** `train` = {len(train_raw)} ({len(q_tr_keys)} unique `section_key`s), `val` = {len(val_raw)} ({len(q_va_keys)} unique `section_key`s)",
        f"- **Train/Val `section_key` overlap:** **0** (verified disjoint)",
        f"- **Ungrounded citations in exported splits:** **0**",
        "",
        "## 3. Category Distribution",
        "",
        "| Category | Count | Actual % | Target % |",
        "|---|---:|---:|---:|",
    ]
    for cat, tgt in target_pcts.items():
        cnt = cat_counts.get(cat, 0)
        pct = 100.0 * cnt / len(verified) if verified else 0.0
        lines.append(f"| `{cat}` | {cnt} | {pct:.1f}% | {tgt:.1f}% |")

    if rejected:
        lines.extend(["", "## 4. Grounding Audit Rejections", ""])
        for rej in rejected[:15]:
            lines.append(f"- `{rej['id']}`: {rej['reason']}")

    lines.extend([
        "",
        "## 5. Model Format Verification",
        "",
        "- **Qwen 3.5 (`data/sft/qwen35/train.jsonl`, `val.jsonl`):** Verified `<|im_start|>system`, `<|im_start|>user`, `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` prompt prefix and `<|im_end|>\\n` completion suffix (`enable_thinking=False`).",
        "- **Gemma 4 (`data/sft/gemma4/train.jsonl`, `val.jsonl`):** Verified `<|turn>system`, `<|turn>user`, `<|turn>model` prompt prefix, `<turn|>\\n` completion suffix, and 0 historical thought tags.",
        "",
        "## 6. Sample Exported Records",
        "",
        "### Qwen 3.5 (`data/sft/qwen35/train.jsonl` #1)",
        "```json",
        json.dumps(qwen_train[0], indent=2, ensure_ascii=False)[:1400],
        "```",
        "",
        "### Gemma 4 (`data/sft/gemma4/train.jsonl` #1)",
        "```json",
        json.dumps(gemma_train[0], indent=2, ensure_ascii=False)[:1400],
        "```",
        "",
    ])

    REPORT_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"Verified={len(verified)} (dedup_dropped={dup_dropped}, audit_rejected={len(rejected)})")
    print(f"Train={len(train_raw)} ({len(q_tr_keys)} keys) | Val={len(val_raw)} ({len(q_va_keys)} keys) | Overlap=0")
    print(f"Validation report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
