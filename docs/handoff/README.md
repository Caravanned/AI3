# AI3 Handoff Package — read this first

**Project:** Philippine Voting Process Helper (RAG chatbot over the 1987 Constitution + COMELEC Resolutions 11076 / 11086)
**Course:** Mapúa University AI3 Machine Project — Botobot / Group 6
**Repo:** https://github.com/Caravanned/AI3 (mirrored here as `AI3_source.zip`)
**Prepared:** 2026-12-01 · last commit `6e6348c`
**Why handoff:** Google Colab is unavailable, and the next stage needs GPU capacity we don't have right now.

---

## Read in this order

| # | File | Why |
|---|---|---|
| 1 | `BRIEF.md` | What exists, what works, what is broken, where the bodies are buried |
| 2 | `TASKS.md` | The prioritized work queue with acceptance criteria — start at Task 1 |
| 3 | `ENVIRONMENTS.md` | Colab is down; here are the ways to run this elsewhere |
| 4 | `AGENT_BRIEF.md` | Paste-ready prompt if an AI agent is doing the work |
| 5 | `../` | The full specs: metric contract, evaluator quality, performance, plan, readability review |

## The 30-second version

The **data pipeline is finished and verified**: corpus extracted and OCR-remediated, 551 hierarchical chunks, hybrid index (bge-m3 dense + BM25 fused by RRF, bge-reranker stage 2), SFT datasets, and two trained LoRA adapters. The **RAG runners work** and have produced real predictions.

The **evaluation stage is where the work stopped**, and it is not trustworthy yet: metric definitions drift, the judge runs without a fixed temperature, RAGAS rows join by position, and every notebook ships unexecuted. `TASKS.md` prioritizes fixing that before any number is quoted.

**What was added most recently:** experiment tracking (MLflow runs + Hugging Face adapter lineage + run manifests). It is implemented and locally verified but **has not yet been exercised on a GPU** — that verification is Task 1, and it is short.

## Where the data lives

| Path (in this Drive folder) | Contents |
|---|---|
| `../../notebooks/` | The five current notebooks (01–02 trainers, 03–04 RAG runners, 05 evaluator) |
| `../../colab_upload/` | Ready-to-upload data folders + `ai3_tracking.py` for each notebook |
| `../../adapters/` | Trained LoRA adapters (v1 only; v2 adapters are in the repo working tree, not here) |
| `` | This package |
| `[not present]` | `../../data/index/` (index binaries) and `models/` (base weights) are git-ignored; see `ENVIRONMENTS.md` |

> `notebooks/03_Run_Qwen35_4B_RAG_EXECUTED_2026-11-26.ipynb` is preserved **in the Drive folder only** (not in git): it is the only executed RAG run and the source of the numbers in `../EVALUATION_REPORT_WEB_OUTPUTS.md`. Do not overwrite it.
