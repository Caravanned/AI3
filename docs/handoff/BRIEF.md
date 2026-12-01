# Project Brief — state, evidence, and traps

## 1. What this system is

A retrieval-augmented chatbot that answers questions about Philippine election law for the **12 May 2025** national/local/BARMM elections, grounded strictly in three documents:

| Source | Role |
|---|---|
| 1987 Philippine Constitution | constitutional provisions |
| COMELEC Resolution No. 11076 (33 MB, 54 pp + 44 pp annex) | election calendar, rules |
| COMELEC Resolution No. 11086 | implementing rules |

Answer language follows the question (English / Filipino / Taglish). Every answer must cite document + article/section + inline marker `[1]`–`[5]`. Unanswerable questions must be refused, not guessed.

## 2. Pipeline (complete)

```text
PDFs -> extraction (Docling + GPU OCR remediation, 58 scan-damaged pages)
     -> cleaning -> hierarchical chunking (551 chunks)
     -> hybrid index: bge-m3 dense (FAISS) + BM25 -> RRF k=60 -> bge-reranker-v2-m3 (Top-20 -> Top-5)
     -> SFT datasets -> LoRA/QLoRA fine-tuning -> RAG runners -> evaluation
```

| Artifact | Count / value |
|---|---|
| Verified chunks | 551 (max 3,015 chars, p95 2,195) |
| SFT master set | `../../data/sft/master_sft.jsonl` (721 examples; v2 split = 75% RAG-context + 18% abstention + 7% closed-book) |
| Test set (course minimum) | 50 questions: 40 answerable, 10 unanswerable |
| Extended test set | 100 questions: 80 answerable, 20 unanswerable |
| Adapters | Qwen/Qwen3.5-4B and google/gemma-4-E4B-it, 8-bit LoRA, 3 epochs |

## 3. What is verified

- Retrieval metrics on the frozen Top-5 cache: **R@5 = 0.825, MRR@5 = 0.721, Hit@5 = 0.825** on the 50-question set.
- **P@5 = 0.175**, which looks terrible and is not: see §5.
- Training completed with recorded metrics (`../../data/eval/*_train_metrics.json`), peak VRAM 9,023–13,903 MiB depending on model.
- Experiment tracking works: two runs logged, compared by metric, artifacts stored, manifests strict-JSON.

## 4. What is NOT trustworthy yet

| Problem | Consequence |
|---|---|
| Metric math implemented **three times** (runner, evaluator, retrieval script) | published numbers can disagree with the notebooks |
| LLM judge: no explicit temperature on the Gemini path, no schema validation, no retries | non-reproducible scores; malformed JSON silently becomes `None` |
| RAGAS results joined by **row order**, not by `id` | scores can attach to the wrong question |
| No notebook has ever been executed (all ship with `execution_count = null`) | zero execution evidence in the submission |
| Course-standard gates not enforced | a run on the wrong question set is accepted silently |
| Evaluation set chosen implicitly (100-file if present, else 50) | two runs can be compared across different sets |

All of this is specified — with fixes, acceptance criteria, and file-level detail — in `../METRICS_READABILITY_AND_QUALITY_SPEC.md` §4 (findings F1–F17) and §8 (evaluator quality).

## 5. The single most-misread number in this project

38 of the 40 answerable questions have **exactly one** gold chunk, and 2 have two. So the maximum achievable Precision@5 is:

```text
S50 (50 questions): (38 x 0.2 + 2 x 0.4) / 40 = 0.2100
S100 (100 questions): (78 x 0.2 + 2 x 0.4) / 80 = 0.2050
```

A raw `P@5 = 0.175` is therefore **83% of the ceiling**, not a failure. Always report `P@5 / ceiling` alongside the raw value. This is finding F1 and it invalidates any naive comparison of P@5 against R@5.

## 6. Course requirements (do not design around these by accident)

| Requirement | Standard |
|---|---|
| Unseen test questions | **50 minimum** (40 answerable / 10 unanswerable). More is allowed; 100 exists |
| Retrieval | Top-K = 5 |
| RAGAS | required: context precision, context recall, faithfulness, answer relevancy, answer correctness |
| LLM-as-a-Judge | required, 1–5 rubric: completeness, clarity/coherence |
| Human validation | ≥ 20% of judge evaluations (so 10 questions for S50, 20 for S100) |
| Reporting | results tables, quantitative analysis, discussion |

## 7. Traps that already cost time

1. **MLflow 3.x refuses the legacy file store** ("maintenance mode"). Use `sqlite:///<base>/mlflow.db`; the tracker already defaults to it.
2. **SQLite needs `alembic`.** Full `pip install mlflow` has it; `mlflow-skinny` does not.
3. **`BASE_DIR` wins the module import** in the tracking cells — the `ai3_tracking.py` next to the notebook is the one that runs. Refresh it with `../../scripts/08_prepare_colab_upload.py` after editing.
4. **Never point SQLite at a Drive mount while training.** Log locally, then run `../../scripts/11_sync_tracking_to_drive.py`.
5. **Notebooks are generated.** Hand-editing a `.ipynb` is lost on the next `python ../../scripts/07_generate_notebooks.py`. Change the generator.
6. **Adapter weights are not in git** (GitHub's 100 MB cap; each is 81–133 MB). Only `adapter_config.json` and curves are tracked.
