# Phase 2 Dataset Validation Report

## 1. Corpus & Hierarchical Chunks (`data/processed/rag_chunks.jsonl`)

- **Total RAG chunks:** 551
- **Chunks by source:** `Philippines_1987-en.pdf`=308, `comres_11076_2024.pdf`=183, `comres_11086_2024.pdf`=60
- **Chunks containing Markdown tables:** 40
- **Chunks containing footnotes:** 9

## 2. SFT Pipeline & Grounding Audit

- **Raw generated examples:** 635
- **Dropped as near-duplicates (`>0.85` similarity):** 1
- **Rejected by grounding audit:** 0
- **Final verified canonical examples (`data/sft/master_sft.jsonl`):** 625
- **Section-grouped 90/10 split:** `train` = 543 (213 unique `section_key`s), `val` = 82 (22 unique `section_key`s)
- **Train/Val `section_key` overlap:** **0** (verified disjoint)
- **Ungrounded citations in exported splits:** **0**

## 3. Category Distribution

| Category | Count | Actual % | Target % |
|---|---:|---:|---:|
| `exact_rule_citation` | 0 | 0.0% | 25.0% |
| `step_by_step_procedure` | 0 | 0.0% | 25.0% |
| `edge_case_troubleshooting` | 0 | 0.0% | 15.0% |
| `filipino_taglish` | 0 | 0.0% | 15.0% |
| `rag_grounded_context` | 0 | 0.0% | 15.0% |
| `temporal_scope_refusal` | 0 | 0.0% | 5.0% |

## 5. Model Format Verification

- **Qwen 3.5 (`data/sft/qwen35/train.jsonl`, `val.jsonl`):** Verified `<|im_start|>system`, `<|im_start|>user`, `<|im_start|>assistant\n<think>\n\n</think>\n\n` prompt prefix and `<|im_end|>\n` completion suffix (`enable_thinking=False`).
- **Gemma 4 (`data/sft/gemma4/train.jsonl`, `val.jsonl`):** Verified `<|turn>system`, `<|turn>user`, `<|turn>model` prompt prefix, `<turn|>\n` completion suffix, and 0 historical thought tags.

## 6. Sample Exported Records

### Qwen 3.5 (`data/sft/qwen35/train.jsonl` #1)
```json
{
  "prompt": "<|im_start|>system\nYou are a precise Philippine election law and COMELEC operations assistant.\nAnswer strictly from the provided Top-5 context excerpts (from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086 governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections).\nRules:\n1. Always cite the exact source document, Article/Section/Annex/Form number, and inline chunk marker [1]–[5] (e.g., \"...90 days before election day [1] (COMELEC Res. No. 11086, SEC. 2).\").\n2. Preserve all exact numbers, peso amounts, percentages, deadlines, and form codes verbatim.\n3. Match the user's language (English or Filipino/Taglish) and keep answers concise (3–6 sentences or short bullets; do not copy entire raw tables unless asked).\n4. Before answering, verify that the Top-5 context directly answers the exact question and scope. If the context does not contain the answer or only discusses a different topic or year, respond ONLY with: \"I cannot answer this based on the provided 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086.\" Do not fabricate rules, dates, or citations.<|im_end|>\n<|im_start|>user\nContext:\n[1] (chunk_id=comres11076_ARTICLE_XIII_SEC_99 | Source: comres_11076_2024.pdf | ARTICLE XIII MISCELLANEOUS PROVISIONS | SEC. 99 | p. 53 | Scope: 12 May 2025 National, Local, and BARMM Parliame
```

### Gemma 4 (`data/sft/gemma4/train.jsonl` #1)
```json
{
  "prompt": "<|turn>system\nYou are a precise Philippine election law and COMELEC operations assistant.\nAnswer strictly from the provided Top-5 context excerpts (from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086 governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections).\nRules:\n1. Always cite the exact source document, Article/Section/Annex/Form number, and inline chunk marker [1]–[5] (e.g., \"...90 days before election day [1] (COMELEC Res. No. 11086, SEC. 2).\").\n2. Preserve all exact numbers, peso amounts, percentages, deadlines, and form codes verbatim.\n3. Match the user's language (English or Filipino/Taglish) and keep answers concise (3–6 sentences or short bullets; do not copy entire raw tables unless asked).\n4. Before answering, verify that the Top-5 context directly answers the exact question and scope. If the context does not contain the answer or only discusses a different topic or year, respond ONLY with: \"I cannot answer this based on the provided 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086.\" Do not fabricate rules, dates, or citations.<turn|>\n<|turn>user\nContext:\n[1] (chunk_id=comres11076_ARTICLE_XIII_SEC_99 | Source: comres_11076_2024.pdf | ARTICLE XIII MISCELLANEOUS PROVISIONS | SEC. 99 | p. 53 | Scope: 12 May 2025 National, Local, and BARMM Parliamentary Electio
```
