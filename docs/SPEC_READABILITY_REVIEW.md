# Spec Readability Review

**Project:** Philippine Voting Process Helper NLP (`Botobot / Group 6`)
**Scope:** the four documents in `docs/`, assessed as *reading artifacts* — not for correctness (that is the metrics spec's job)
**Date:** 2026-12-01
**Verdict:** content is strong, structure is not. The metrics spec is a 28-minute read with no entry point, and its key register (17 findings) is a wall of 400-character table cells. Nothing here needs new analysis; it needs splitting, ordering, and a status column.

---

## 1. Measured baseline

Numbers below are computed from the files, not impressions.

| Document | Lines | Words | Read time | Headings | Table rows | Avg words/sentence | Lines > 200 chars | Longest line |
|---|---|---|---|---|---|---|---|---|
| `METRICS_READABILITY_AND_QUALITY_SPEC.md` | 479 | 6,098 | ~28 min | 53 | 157 (47%) | 27 | 99 | **850** |
| `NOTEBOOKS_TRAINER_RUNNER_SPEC.md` | 226 | 3,652 | ~17 min | 16 | 85 (49%) | 31 | 65 | **1,010** |
| `EVALUATION_REPORT_WEB_OUTPUTS.md` | 144 | 2,029 | ~9 min | 14 | 53 (49%) | **34** | 21 | 523 |
| `RAG_INDEXING_EMBEDDING_SPEC.md` | 183 | 2,966 | ~13 min | 19 | 46 (34%) | 23 | 42 | 781 |

Reference points: ~220 words/minute for technical reading; 20–25 words/sentence is comfortable; beyond ~30 is effortful; 25–30% table density is skimmable, ~50% is not.

## 2. Findings

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| R1 | HIGH | **No entry point.** The metrics spec opens with scope and non-goals; a reader must travel ~100 lines (≈6 min) before the first actionable finding. | `§0`–`§4` precede the findings table |
| R2 | HIGH | **The findings register is unskimmable.** 17 rows, each a 300–450 character paragraph inside a table cell. A table is being used as prose storage. | `§4`, longest line 850 chars |
| R3 | MEDIUM | **Sentences run long** in the two narrative documents, worst in the web-outputs report at 34 words/sentence. | measured above |
| R4 | MEDIUM | **Cross-document duplication.** The notebook spec describes the runner cells in full; the metrics spec then re-specifies the same metrics with different names. Two sources of truth for one behavior. | `§4.1` of the notebook spec vs `§5` of the metrics spec |
| R5 | HIGH | **No status per finding.** "Is F4 fixed yet?" cannot be answered without re-reading the prose. Findings are identified (F1–F17) but carry no state, no owner, no proof-of-done. | `§4` and `§12` |
| R6 | MEDIUM | **Appendices are orphaned.** Schemas and glossary live in appendices referenced only by name; no index, no jump list. | `Appendix A–D` |
| R7 | MEDIUM | **Label collision.** The readability work is called S1–S5, but those are sections 6–10; the evaluation suite notebook is also "05". Readers cannot tell whether "S3" means a spec area or a session. | `§6`–`§10` vs `notebooks/05` |
| R8 | LOW | **Resolved items are buried.** The RAG spec carries "**RESOLVED**" inside a heading; the metrics spec marks a resolved question with strikethrough. Two conventions for the same intent. | `§0` of the RAG spec; `§14.1` |

## 3. What already works

- **Evidence discipline.** Every finding cites a file, cell, or measured value. Keep it.
- **Tables for definitions.** The metric contract and per-set ceilings are exactly the right shape for tables (R2 is about *prose in tables*, not tables per se).
- **Numbered sections and stable IDs** (`F1`–`F17`, `M0`–`M16`, `S50`/`S100`) — these are what make a split possible without losing references.
- **The RAG spec is the readability model to copy:** 23 words/sentence, 34% tables, shortest of the four.

## 4. Recommended structure

Target: one 1-page index that routes readers, plus focused documents that each take under 10 minutes.

| New document | Content | Source today |
|---|---|---|
| `docs/README.md` (new) | One page: what the project is, the reading paths (new member / evaluator / paper author), status dashboard, document map | new |
| `docs/METRICS_CONTRACT.md` | Metric definitions, denominators, ceilings, evaluation sets | `§5` of the spec |
| `docs/FINDINGS_REGISTER.md` | F1–F17 as a **status table**: ID, severity, finding (≤120 chars), evidence link, status, owner, proof | `§4` + `§12` |
| `docs/READABILITY_SPEC.md` | Scorecard layout, precision rules, per-question table | `§6` |
| `docs/PERFORMANCE_SPEC.md` | Stage timing, VRAM, cost, caching | `§7` |
| `docs/EVALUATOR_QUALITY_SPEC.md` | Scoring rules, RAGAS/judge hardening, gates, human validation | `§8` |
| `docs/REPRODUCIBILITY_SPEC.md` | Generator rule, parameters, seeds, manifests, artifacts | `§9` + `§11` |
| `docs/ERROR_ANALYSIS_SPEC.md` | Failure taxonomy, stage matrix, narrative template | `§10` |
| `docs/IMPLEMENTATION_PLAN.md` | The session-chunked plan | new |

## 5. Writing rules to apply during the split

1. **≤ 25 words per sentence** in prose; split rather than chain clauses.
2. **Table cells ≤ 120 characters.** Anything longer becomes a bulleted line under the table.
3. **Status column on every finding.** States: `open` / `in progress` / `fixed (proof)` / `wontfix (reason)`.
4. **Answer first.** Each section opens with its conclusion in one sentence ("P@5 is ceiling-limited; report the normalized value").
5. **One canonical name per concept.** Spec areas become A1–A7 (avoiding S/N collisions); sessions become Session 0–6.
6. **Link, don't repeat.** If the notebook spec already defines a cell, the metrics spec links to it.
7. **Resolved items move to a "Resolved" section**, not strikethrough in place.

## 6. Priority order for the fix

| Order | Action | Effort | Why first |
|---|---|---|---|
| 1 | Create `docs/README.md` with status dashboard + reading paths | 1 h | Makes every later document findable |
| 2 | Split the findings into a status register | 2 h | Unblocks tracking progress (R5) |
| 3 | Split the metrics spec along the table in §4 | 3 h | Turns 28 min into five <10 min reads |
| 4 | Apply writing rules to the two narrative docs | 2 h | Highest sentence-length pain (R3) |
| 5 | Renumber to A1–A7 / Session 0–6 | 1 h | Removes the S-label collision (R7) |

This review changes no specification content. Every rule above is applied in **Session 6** of the implementation plan, deliberately *after* the tracking work, so that the plan's own progress is what the new status dashboard reports.
