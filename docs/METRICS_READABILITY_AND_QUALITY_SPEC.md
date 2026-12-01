# Metrics, Performance & Quality Spec — Notebooks, Runs, and Evaluators

**Project:** Philippine Voting Process Helper NLP (`Botobot / Group 6`)
**Document type:** Specification only — **no implementation in this change**
**Date:** 2026-12-01
**Scope:** `notebooks/01`–`05`, the run artifacts they emit, and the evaluation suite (`05`, `scripts/09`, `scripts/10`)
**Related:** [NOTEBOOKS_TRAINER_RUNNER_SPEC.md](NOTEBOOKS_TRAINER_RUNNER_SPEC.md), [RAG_INDEXING_EMBEDDING_SPEC.md](RAG_INDEXING_EMBEDDING_SPEC.md), [EVALUATION_REPORT_WEB_OUTPUTS.md](EVALUATION_REPORT_WEB_OUTPUTS.md), [.agents/rules/ai3-rag-evaluation-requirements.md](../.agents/rules/ai3-rag-evaluation-requirements.md)  
**Execution:** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (session-chunked) · **Reading experience:** [SPEC_READABILITY_REVIEW.md](SPEC_READABILITY_REVIEW.md)

---

## 0. Status and intent

| Item            | Value                                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------------------- |
| Deliverable     | This spec sheet                                                                                         |
| Code changes    | **None.** No notebook, script, or evaluator is modified by this document                                |
| Review baseline | Working tree at commit `0d87503` (source-only snapshot)                                                 |
| Review inputs   | `Sample/` P.A. notebooks (course labs), `notebooks/01`–`05`, `scripts/01`–`10`, `data/eval/*`, `docs/*` |
| Approver        | Group 6 — decide on §14 open questions before Phase 1 starts                                            |

The goal is **not** to add more metrics. It is to make the metrics we already compute *legible, honest, comparable, and reproducible* — in the notebook cell a reader actually looks at, in the per-question tables, and in the IEEE tables exported for the paper.

---

## 1. Scope and non-goals

**In scope**

1. **Readability** — how metrics are named, laid out, rounded, annotated with denominators and units, and explained in the notebook that produces them.
2. **Performance** — how latency, throughput, VRAM, and cost are measured, split by stage, and reported with the caveats a reader needs.
3. **Quality** — correctness and defensibility of the evaluators (deterministic scoring, RAGAS, LLM-as-a-Judge, human validation), plus the hygiene that makes a run trustworthy (seeds, versions, manifests, execution evidence, requirement gates).

**Out of scope**

- Changing the RAG architecture, prompt, chunking, or retrieval algorithm.
- Re-training models or re-running the 50/100-question benchmark.
- Replacing RAGAS or the judge model choice (only its configuration and validation).
- The website/chatbot UI deliverable.

**Hard constraint discovered during review:** all five notebooks are **generated** by [scripts/07_generate_notebooks.py](../scripts/07_generate_notebooks.py) (87 KB). Any change made by hand inside a `.ipynb` is destroyed on the next regeneration. Every notebook-facing requirement below is therefore stated as a requirement on **the generator**, with the notebook shown only as the expected result.

---

## 2. Evidence base reviewed

| Artifact                                 | What it is                                                           | Why it matters here                                                                       |
| ---------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `Sample/P_A_1_1(1).ipynb`                | Course lab 1.1 — tokenisation, BoW                                   | Reference for lab-report metric presentation (mostly absent — see §3)                     |
| `Sample/P_A_1_2.ipynb`                   | Course lab 1.2 — GloVe/BPEmb/BiLSTM sentiment                        | `classification_report` tables + `accuracy()` helper; `enforce_reproducibility()` pattern |
| `Sample/P.A.1.3/P_A_1_3.ipynb`           | Course lab 1.3 — error analysis, confusion matrices, feature weights | The closest thing to an "error analysis" template we have                                 |
| `Sample/CustomChatbot_RAG_Mystral.ipynb` | The original 8-cell RAG prototype                                    | Already used as the runner baseline in our spec                                           |
| `notebooks/01`–`02`                      | LoRA trainers (9 cells each)                                         | Training metrics, VRAM, curves, `train_metrics.json`                                      |
| `notebooks/03`–`04`                      | RAG runners (11 cells each)                                          | Latency, abstention, per-question rows, `*_preds.jsonl`                                   |
| `notebooks/05`                           | Evaluator (9 cells)                                                  | Deterministic scorecard, RAGAS, judge, human sheet, IEEE export                           |
| `scripts/09`                             | Frozen Top-5 cache + retrieval metrics                               | The only place retrieval metrics are computed cleanly                                     |
| `scripts/10`                             | 100-question builder with validation                                 | Shows the validation style we want everywhere                                             |
| `data/eval/*`                            | Metric JSON/CSV/JSONL outputs                                        | Current artifact schemas and formatting                                                   |

---

## 3. Lessons from the Sample P.A. notebooks

The P.A. notebooks are **course material** (instructor IP, marked "redistribution strictly prohibited"), and they are excluded from the published repo. They are still useful as a *format* reference, and as a catalogue of failure modes to avoid.

### 3.1 Patterns worth adopting

| Pattern                                         | Where it appears                                           | How we use it                                                                                           |
| ----------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Explicit reproducibility cell                   | `P_A_1_2` cells 10–11 (`enforce_reproducibility(seed=42)`) | Same idea, but actually wired into every notebook we ship (we currently have **zero** seeding anywhere) |
| `classification_report` rendered as a dataframe | `P_A_1_2` cell 34; `P_A_1_3` cells 47, 49                  | Report per-class / per-category breakdowns, not just a single aggregate number                          |
| Confusion-matrix heatmap with named ticks       | `P_A_1_3` cells 52–58                                      | We adopt the *shape* for a retrieval/generation stage matrix (§10.2)                                    |
| Errors bucketed by model confidence             | `P_A_1_3` cells 64–69                                      | Directly reusable idea: bucket our failures by rerank score and by judge score                          |
| Feature-weight inspection for interpretability  | `P_A_1_3` cell 62                                          | Analogous for us: show which chunks/rerank scores drove an abstention                                   |
| Question prompts that force reading the numbers | `P_A_1_1` cells 47–69                                      | Our spec requires "read the scorecard" prompts at the end of each notebook                              |

### 3.2 Defects we must not copy

| Defect                                                          | Location                                                     | Consequence                                       | Our rule                                                              |
| --------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------- | --------------------------------------------------------------------- |
| Test features re-fit on test data                               | `P_A_1_3` cell 37 (`vectorizer.fit_transform(test_data...)`) | Silent train/test leakage                         | Any transform is fit on train only; fixtures assert it                |
| Confusion-matrix ticks taken from `report.keys()[0:6]`          | `P_A_1_3` cell 56                                            | Label order silently wrong if class order changes | Labels come from `classifier.classes_`, never from a dict's key order |
| `train()` called but never defined in the notebook              | `P_A_1_3` cell 83                                            | Cell cannot run at all                            | Every notebook runs top-to-bottom on a clean kernel as a release gate |
| Empty / placeholder cells                                       | `P_A_1_3` cell 33; `P_A_1_2` cells 15, 33                    | Reader cannot tell intentional from broken        | No empty cells; dead cells deleted                                    |
| `wandb.login(key='')` with a secret placeholder                 | `P_A_1_3` cell 80                                            | Teaches insecure key handling                     | Secrets only via Colab `userdata`/env, never inline                   |
| Deprecated `multi_class` kwarg                                  | `P_A_1_2` cell 34; `P_A_1_3` cells 36, 44                    | Warning noise, future breakage                    | Pin versions and capture them (§9.3)                                  |
| **All code cells unexecuted** (0 outputs in all four notebooks) | `P_A_1_1`–`P_A_1_3`                                          | Metrics are described in prose, never shown       | §9.5 execution evidence policy                                        |
| `.DS_Store` + 3 MB of dataset TSVs inside the folder            | `Sample/P.A.1.3/`                                            | Junk and unredistributable data in the tree       | Already excluded via `.gitignore` (Appendix D)                        |

**Takeaway:** our evaluator is already far ahead of the lab notebooks on *computation*. Where it lags is exactly the two things those labs also get wrong: **shown evidence** and **honest denominators**.

---

## 4. Findings in the current AI3 artifacts

Severity: **BLOCKER** = the number as published is misleading or unreproducible; **HIGH** = a reader cannot interpret the number without external knowledge; **MEDIUM** = friction/noise.

| ID  | Sev     | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Evidence                                                                                            |
| --- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| F1  | BLOCKER | **P@5 has a hard ceiling that is nowhere stated in the scorecard (0.2100 on the 50-question set, 0.2050 on the 100-question set).** 38 of 40 answerable questions have exactly 1 gold chunk, 2 have 2 → max achievable P@5 = (38·0.2 + 2·0.4)/40 = **0.21**. A reader sees "P@5 = 0.175" and concludes retrieval is near-failure; it is actually **83% of the ceiling**. Only the CHANGELOG notes "100% of theoretical ceiling"; the evaluator does not.                                      | `data/eval/test_50_questions.jsonl`; `data/eval/retrieval_metrics_top5.json`; `notebooks/05` cell 3 |
| F2  | BLOCKER | **No notebook has ever been executed.** All 5 notebooks: `execution_count = null`, 0 outputs, 0 stored metrics. The "readability of the metrics" problem starts here — there is nothing on screen to read.                                                                                                                                                                                                                                                                                    | `notebooks/01`–`05`                                                                                 |
| F3  | HIGH    | **Three independent implementations of key-fact matching** (`_score_key_facts` in runner cell 9, `eval_key_facts` in evaluator cell 3, plus retrieval math in `scripts/09`). They can drift; the paper's numbers then disagree with the notebooks.                                                                                                                                                                                                                                            | `notebooks/03` cell 9, `notebooks/05` cell 3, `scripts/09`                                          |
| F4  | HIGH    | **Judge is non-deterministic and unvalidated.** Gemini path sets no temperature/config (server default), no retry, no schema validation, no 1–5 clamping; `parsed.get(...)` silently yields `None` → averages quietly become NaN.                                                                                                                                                                                                                                                             | `notebooks/05` cells 2, 5                                                                           |
| F5  | HIGH    | **RAGAS per-question join relies on row order**, not on a key: `rdf["id"] = grp["id"].values`. Any reordering/dropping inside RAGAS mislabels rows. `raise_exceptions` is not set; the version is unpinned.                                                                                                                                                                                                                                                                                   | `notebooks/05` cell 4                                                                               |
| F6  | MEDIUM  | **Invalid JSON artifacts:** `NaN` literals in `qwen35_8bit_v2_train_metrics.json` (5), `qwen35_8bit_test_train_metrics.json` (5), `gemma4_8bit_v2_train_metrics.json` (1). Strict parsers and `jq` reject them.                                                                                                                                                                                                                                                                               | `data/eval/*.json`                                                                                  |
| F7  | HIGH    | **Latency is a single end-to-end number** with no stage split (retrieval/rerank/prefill/decode), one sample per question, P95 over n=50, and runs on different GPUs (T4 vs L4) compared without normalization. Mean latency has swung 60.6 s → 37.4 s across runs whose only documented change was the prompt/gate.                                                                                                                                                                           | `notebooks/03` cell 6; `docs/EVALUATION_REPORT_WEB_OUTPUTS.md`                                      |
| F8  | HIGH    | **No seeds, no version capture.** No `torch.manual_seed`/`random.seed`/`np.random.seed` in any notebook; no `pip freeze`; installs are `!pip -q install -U "transformers>=5.5.0"`.                                                                                                                                                                                                                                                                                                            | all notebooks, cell 1                                                                               |
| F9  | MEDIUM  | **Inconsistent numeric presentation:** 4 dp for P@5/R@5, 3 dp for judge means, 2 dp for latency, 1 dp for VRAM; mixed `NaN`/`None`/`"-"` for "not applicable"; no `n`, no SD, no units in headers.                                                                                                                                                                                                                                                                                            | `notebooks/05` cells 3, 5, 8                                                                        |
| F10 | HIGH    | **The evaluation set is implicit, so two runs can silently use different question sets.** The evaluator quietly takes `test_100_questions.jsonl` when it exists and `test_50_questions.jsonl` otherwise. Since the course requires a *minimum* of 50 questions (40/10), both sets are legitimate — but `n`, the P@5 ceiling, and the human-validation sample all change with the set, so the choice must be declared and recorded, never inferred. Nothing asserts the floors or `top_k = 5`. | `notebooks/05` cell 3; `.agents/rules/ai3-rag-evaluation-requirements.md`                           |
| F11 | MEDIUM  | **Human validation is a hardcoded list of 20 IDs** (40% of S50 but exactly 20% of S100), not a sample sized to the run; the sheet holds 20 × runs rows; "≥ 20%" has no defined denominator; κ only runs if a file happens to exist.                                                                                                                                                                                                                                                           | `notebooks/05` cell 7                                                                               |
| F12 | MEDIUM  | **No machine-produced error analysis.** Failure attribution lives in prose in `docs/EVALUATION_REPORT_WEB_OUTPUTS.md`; the evaluator emits no per-question failure class, so the narrative must be re-derived by hand each run.                                                                                                                                                                                                                                                               | `docs/EVALUATION_REPORT_WEB_OUTPUTS.md` §3.3                                                        |
| F13 | HIGH    | **Deterministic scoring is entangled with paid API calls** in one notebook, and there is no `tests/` directory, so metric math cannot be regression-tested offline.                                                                                                                                                                                                                                                                                                                           | repo tree                                                                                           |
| F14 | HIGH    | **Notebooks are generated**; hand edits are lost. No notebook change is durable unless it lands in `scripts/07_generate_notebooks.py`.                                                                                                                                                                                                                                                                                                                                                        | `scripts/07`                                                                                        |
| F15 | MEDIUM  | **Abstention is reported as two scalars** (CAR Sys / CAR Model) with no confusion matrix, so over-abstention and under-abstention on *answerable* questions are only visible as `FAR`.                                                                                                                                                                                                                                                                                                        | `notebooks/05` cell 3                                                                               |
| F16 | MEDIUM  | **No run manifest.** Nothing records git SHA, model revision, index hash, prompt version, or judge model per run, so two `*_preds.jsonl` files cannot be proven comparable.                                                                                                                                                                                                                                                                                                                   | `data/eval/`, `eval_reports/`                                                                       |
| F17 | LOW     | Report file names are fixed (`per_question_full_eval.csv`), so successive runs overwrite each other.                                                                                                                                                                                                                                                                                                                                                                                          | `notebooks/05` cell 6                                                                               |

---

## 5. Metric contract (the single source of truth)

Every metric in every notebook, table, and paper must match this table. Units, denominators, and bounds are part of the definition, not presentation.

### 5.0 Evaluation sets — 50 is a floor, not a fixed size

The course requires a **minimum** of 50 unseen questions (40 answerable / 10 unanswerable). A larger set is allowed and is statistically preferable, so every metric below is defined against the run's *declared* set rather than a hardcoded 50.

| Set | Total | Answerable | Unanswerable | P@5 ceiling | Human sample (≥20%) | Role |
|---|---|---|---|---|---|---|
| **S50** | 50 | 40 | 10 | **0.2100** | 10 | Course floor; current default |
| **S100** | 100 | 80 | 20 | **0.2050** | 20 | Extended set; more power per run |

Contract rules:

1. **Floors, not equality.** Gates check `total ≥ 50`, `answerable ≥ 40`, `unanswerable ≥ 10`, `top_k = 5`. Any larger set passes.
2. **Always declared.** Every run names its set (`EVAL_SET`) and records the actual counts plus a set hash in the manifest. Implicit selection — "use the 100-file if it happens to exist" — is the defect (F10), not the set itself.
3. **Never mixed.** Two runs are comparable only on the same set. The scorecard header prints the set name and counts.
4. **The ceiling travels with the set.** `P@5` is normalized as `P@5 / ceiling`, because the gold-cardinality mix differs: S50 is 38×1 + 2×2, S100 is 78×1 + 2×2.
5. **Sample size scales.** The human-validation sample is `ceil(0.2 × total)`, floored at 10 questions: 10 on S50, 20 on S100.

### 5.1 Retrieval

| ID  | Metric                   | Formula                             | Denominator          | Range | Direction | Caveat to print                                                                           |
| --- | ------------------------ | ----------------------------------- | -------------------- | ----- | --------- | ----------------------------------------------------------------------------------------- |
| M1  | Precision@5              | `rel/5`                             | 5 retrieved slots    | 0–1   | higher    | **Ceiling is set-specific: 0.2100 on S50, 0.2050 on S100** (gold-set size ∈ {1,2}); print `P@5` and `P@5 / ceiling` |
| M1b | Precision@5 (normalized) | `P@5 / ceiling`                     | ceiling above        | 0–1   | higher    | The headline number for this dataset                                                      |
| M2  | Recall@5                 | `rel / len(gold)`                   | size of gold set     | 0–1   | higher    | For gold-set size > 5 the metric cannot reach 1 — flag any such question in the audit     |
| M3  | MRR@5                    | `1 / rank(first gold)`, 0 if absent | —                    | 0–1   | higher    | Only meaningful with the `gold_rank` distribution shown                                   |
| M4  | Hit@1 / Hit@5            | `1[rank ≤ 1]`, `1[rank ≤ 5]`        | answerable questions | 0–1   | higher    | Report alongside MRR@5, never in isolation                                                |

### 5.2 Answer quality

| ID  | Metric                               | Formula / source                                       | Denominator                      | Range      | Direction |
| --- | ------------------------------------ | ------------------------------------------------------ | -------------------------------- | ---------- | --------- |
| M5  | Key-fact exact match (`KF Exact`)    | `1[all key-fact groups matched]` via `kf_match` (§8.2) | answerable & `kf_total > 0`      | 0–1        | higher    |
| M6  | Key-fact micro-recall (`KF Micro`)   | `Σmatched / Σkf_total`                                 | all groups                       | 0–1        | higher    |
| M7  | RAGAS Context Precision / Recall     | RAGAS, judge LLM + embeddings                          | n_answerable (S50: 40, S100: 80) | 0–1        | higher    |
| M8  | RAGAS Faithfulness                   | RAGAS                                                  | n_answerable (S50: 40, S100: 80) | 0–1        | higher    |
| M9  | RAGAS Answer Relevancy / Correctness | RAGAS                                                  | n_answerable (S50: 40, S100: 80) | 0–1        | higher    |
| M10 | Judge Completeness / Clarity (1–5)   | rubric score, integer                                  | n_answerable (S50: 40, S100: 80) | 1–5        | higher    |
| M11 | Judge–human agreement                | quadratic Cohen's κ + within-±1 rate                   | scored human sample              | −1…1 / 0–1 | higher    |
|     |                                      |                                                        |                                  |            |           |

### 5.3 Hallucination, abstention, efficiency

| ID   | Metric                            | Formula                                                | Denominator                      | Range   | Direction | Caveat                                                         |
| ---- | --------------------------------- | ------------------------------------------------------ | -------------------------------- | ------- | --------- | -------------------------------------------------------------- |
| M12  | CAR (system)                      | `1[abstained]`                                         | 10 unanswerable                  | 0–1     | higher    | Includes retrieval-gate abstentions                            |
| M12b | CAR (model-only)                  | `1[abstention_source == "model"]`                      | 10 unanswerable                  | 0–1     | higher    | Never merged with M12                                          |
| M13  | FAR (over-abstention)             | `1[abstained]`                                         | n_answerable (S50: 40, S100: 80) | 0–1     | lower     | Must be shown next to M12 or CAR is meaningless                |
| M14  | Latency mean / median / P95 / max | `perf_counter`, warmup excluded                        | all questions                    | seconds | lower     | Stage breakdown required (§7.1)                                |
| M15  | Peak VRAM                         | `max_memory_allocated` after `reset_peak_memory_stats` | per run                          | MiB     | lower     | Per-query peak and run peak are different numbers; label which |
| M16  | Throughput / cost                 | `questions/min`, `GPU-minutes`, judge tokens + USD     | run                              | —       | lower     | Required for the paper's efficiency claim                      |

> **Rule M0:** a metric may not appear in any table unless its denominator, `n`, and ceiling caveat are displayed or footnoted in the same table.

---

## 6. S1 — Metric readability specification

### 6.1 One scorecard, four blocks

Replace the current 17-column single table (`notebooks/05` cell 3) with four clearly captioned blocks, each with its own header row, `n`, and unit. Appendix A shows the target layout.

| Block                                        | Contents                                                               | Notes                                                            |
| -------------------------------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------- |
| **A. Retrieval (`n = answerable`)**                    | P@5, P@5/ceiling, R@5, MRR@5, Hit@1, Hit@5                             | Ceiling line printed directly under the header                   |
| **B. Answer quality (`n = answerable`)**               | KF Exact, KF Micro, 5 RAGAS metrics, Judge Completeness, Judge Clarity | Judge metrics in a 1–5 column group, visually distinct           |
| **C. Safety & abstention (`n = answerable` / `n = unanswerable`)** | CAR (sys), CAR (model), FAR, abstention confusion counts               | Counts printed before rates: 8/10 abstained, 4/40 over-abstained |
| **D. Efficiency**                            | mean/median/P95 latency, peak VRAM (run), throughput, cost             | Units in the header: `Latency P95 (s)`                           |

### 6.2 Presentation rules

1. **Precision:** 3 decimals for all 0–1 rates, 1 decimal for 1–5 judge scores, 1 decimal for seconds, integer MiB for VRAM, integer tokens. No exceptions per cell.
2. **`n` everywhere:** every block states `n`; every per-run row shows the `n` actually contributing (after NaN drop).
3. **Dispersion:** mean ± SD, plus bootstrap 95% CI (1,000 resamples, seeded) for every 0–1 rate. `n = 40`–`80` is small; means alone over-claim.
4. **Best value in bold**, second-best with a marker; ties marked "=".
5. **Delta column** against a declared baseline run (e.g. `qwen35_8bit` SFT v1), not against an unnamed "previous".
6. **Comparability banner** above every multi-run table: GPU, precision, adapter version, retrieval cache hash. Runs on a T4 and an L4 must not be silently averaged together.
7. **"Not applicable" is explicit:** print `n/a` plus a one-line reason, never a bare `NaN`, never `0`.
8. **Ceiling-normalized retrieval:** M1b is mandatory whenever `|gold| > 0` varies across questions.
9. **Glossary at the bottom of every metric section** (Appendix C text), so the notebook is self-explanatory without opening the docs.
10. **One canonical CSV** per run with stable column names (§11.2), plus the human-readable display built *from* that CSV (not from a parallel computation).

### 6.3 Per-question table

The current 16-column dump (`notebooks/05` cell 3) is unreadable at 50–100 rows. Requirements:

- Column groups with multi-level headers: Identity (run, id, lang, category, answerable) | Question | Answer | Ground truth | Retrieval | Answer | Safety | Efficiency.
- Fixed row order: by `id` ascending, then `run`.
- A **`failure_stage`** column (§10.1) and a **`notes`** column for the one-line reason.
- Long text columns truncated to 240 characters on screen with a `full_text` pointer to the CSV; full text stays in the artifact.
- `max_colwidth` set explicitly; no `None` sentinel that silently means "any width".
- Rendering above ~50 rows must switch to "first 10 + failures + random 5" plus a CSV link.

---

## 7. S2 — Performance instrumentation specification

### 7.1 Stage-split latency (required)

Replace the single `latency_s` with a breakdown, recorded per question:

| Field | Definition | Includes |
|---|---|---|
| `gate_ms` | Gate decision | Dense/rerank threshold logic only |
| `retrieval_ms` | Hybrid retrieval | Dense search + BM25 + RRF (+ rerank if enabled) |
| `rerank_ms` | Cross-encoder pass | Reported separately even when nested in retrieval |
| `prefill_ms` | Prompt processing | Tokenisation + first forward pass to first token |
| `decode_ms` | Token generation | First token → EOS / max_new_tokens |
| `post_ms` | Post-processing | Abstention detection, citation scan, serialisation |
| `latency_s` | Wall clock | Sum + overhead; the headline number |

Rules: one CUDA warmup request excluded from all statistics (already present — keep it and *document it in the table footnote*); fixed `max_new_tokens` per run and recorded in the manifest; `torch.cuda.reset_peak_memory_stats()` per question (present) **and** a run-level peak from `max_memory_reserved()`; decode throughput reported as `gen_tokens / decode_s`.

### 7.2 Repeated measurement for the headline latency

n=1 per question cannot support a P95. Spec: a **latency sub-suite** of 10 fixed questions (`LATENCY_IDS`) × 3 repeats, warmup excluded, report median and IQR; the full pass (50 or 100 questions) stays at n=1 and is labelled "single-pass, end-to-end". Both numbers appear in Block D with their own `n`.

### 7.3 Hardware comparability

Every run table carries `GPU`, `precision`, `GPU-hours`, and a `comparable_with` field listing run IDs measured on the same hardware. Cross-hardware claims require the normalized metric (e.g. seconds per 1k generated tokens) and an explicit statement that raw latency is not comparable.

### 7.4 Cost accounting

For the efficiency claim, record: GPU-minutes of the run, judge API calls, judge tokens in/out, estimated USD, and RAGAS calls. This is currently invisible, yet judge/RAGAS dominates re-run cost and is the reason results are cached instead of recomputed.

### 7.5 Caching (performance of the evaluator itself)

| Cache                     | Key                                                                   | Effect                                         |
| ------------------------- | --------------------------------------------------------------------- | ---------------------------------------------- |
| Frozen retrieval (exists) | `(question_id, index_hash, retrieval_config)`                         | Already saves ~17 min of CPU retrieval         |
| RAGAS per question        | `sha256(question, answer, contexts, metrics_version, judge_model)`    | Avoids recomputing unchanged rows              |
| Judge per question        | `sha256(question, ground_truth, answer, prompt_version, judge_model)` | Makes re-scoring after a reporting change free |

Caches are content-addressed JSONL under `data/eval/cache/`, gitignored (regenerable), with a `--no-cache` switch for the final paper run.

---

## 8. S3 — Evaluator correctness specification

### 8.1 One scoring module

All metric math moves into a single importable module (e.g. `ai3eval/metrics.py`) with pure functions, consumed by `scripts/09`, the runners (`03`/`04`), and the evaluator (`05`). The notebooks render; they do not define metrics. Rationale: F3, F13.

### 8.2 Key-fact matching (replaces substring-in-lowercase)

Requirements: Unicode NFKC normalization; casefold; collapse whitespace; strip punctuation except decimal points and currency symbols; canonicalize numbers (`₱1,000`, `1,000`, `1000`, `1 000` → `1000`; `90 days`/`90-day` → `90 day`); canonicalize month names and ISO dates; match on word boundaries for single-token aliases; longest alias first; record `matched_aliases` for auditability. `kf_exact` requires all groups matched; `kf_micro` reported alongside.

### 8.3 Deterministic scoring rules

- `P@5` denominator is `min(5, len(retrieved))`, not a hardcoded 5, and retrieved IDs are de-duplicated before scoring.
- `R@5` uses `|gold|`, with a printed warning when `|gold| > 5`.
- Missing `is_answerable` is an **error**, not a silent `True` default (current fallback at `notebooks/05` cell 3 hides mislabelled data).
- `NaN` policy: metrics that do not apply are `null` in JSON (`F6`), `n/a` on screen, and excluded from means with the dropped count printed.

### 8.4 RAGAS hardening

Pin `ragas`, `datasets`, `langchain-*` versions in a lockfile; set `raise_exceptions=True` so a failed row is loud; carry `id` into the Dataset and join on `id` (never on row order — F5); assert every `id` joins back, and print any unmatched; freeze the judge model and embeddings model per paper run; store per-metric NaN counts and the RAGAS version in the manifest.

### 8.5 LLM-as-a-Judge hardening

| Requirement       | Detail                                                                                                                                                                         |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Determinism       | `temperature=0`, `top_p=1`, fixed `seed` where the API supports it; Gemini path must pass an explicit generation config (currently absent — F4)                                |
| Schema validation | Parse to a typed schema (`completeness`, `clarity_coherence` ints in 1–5, `rationale` str); reject and retry on violation; clamp out-of-range; never let `None` reach the mean |
| Rubric anchors    | Each 1/3/5 level described in the prompt; 2 and 4 defined as between; a worked example per level                                                                               |
| Bias controls     | Do not reveal which system produced the answer; randomise answer order when scoring two runs side by side; cap rationale length so verbosity does not dominate                 |
| Stability check   | Re-score 10% of items with a second seed/temperature and report agreement; flag any pair differing by ≥ 2 points                                                               |
| Robustness        | Timeout, 3 retries with backoff, per-call cache, token/USD accounting, and a hard `MAX_CALLS` guard                                                                            |
| Audit trail       | Store prompt template hash, judge model id, raw response, and parsed scores in the artifact                                                                                    |

### 8.6 Human validation

Programmatic stratified sample (by `category` and `is_answerable`), sized as `ceil(0.2 × N_total)` (10 on S50, 20 on S100, never below the course floor of 10), with the denominator stated in the sheet and the report; blind system labels (`System_A`/`System_B`, mapping file kept out of the published repo); κ, within-±1 agreement, and an adjudication rule for disagreements > 1 point; a `scored`/`pending` status column so "≥ 20%" is auditable rather than asserted.

### 8.7 Requirement gates (F10)

The evaluator must hard-fail, before computing anything, if: the declared evaluation set is missing, its counts fall below the course floors (`total ≥ 50`, `answerable ≥ 40`, `unanswerable ≥ 10`), `top_k ≠ 5`, gold IDs are not present in the index, any prediction ID is missing or duplicated across runs, or RAGAS/judge produced no scores while claiming to. **50 is a floor, not a fixed size:** `test_100_questions.jsonl` (`100/80/20`) is a legitimate and statistically stronger choice, so gates compare against the floors and the run's own declared counts, never against a hardcoded 50. The notebook must require an explicit choice (`EVAL_SET = "S50" | "S100"`, or any custom set carrying its own metadata) and record it with the run — a set may never be selected implicitly, because `n`, the P@5 ceiling, and the human sample size all move with it.

---

## 9. S4 — Reproducibility and notebook hygiene

### 9.1 Generator is the source of truth

Every notebook change lands in `scripts/07_generate_notebooks.py` and is regenerated; a CI check regenerates into a temp dir and diffs against `notebooks/` to prove they match (F14).

### 9.2 Parameter cell

Each notebook gets one tagged `parameters` cell (`papermill`/Jupyter tags) covering `MODEL_ID`, `PRECISION`, `USE_LORA`, `SPLIT`, `EVAL_SET`, `SEED`, `MAX_NEW_TOKENS`, `JUDGE_PROVIDER`, `USE_CACHE`. No hand-editing of literals deeper in the notebook.

### 9.3 Seeds and version capture

A single `set_seeds(SEED)` call covering `random`, `numpy`, `torch`, `torch.cuda`, with `cudnn.deterministic = True` and a printed notice that CUDA is only *partially* deterministic. Capture at start of run: Python, torch, CUDA, GPU name, transformer/peft/bitsandbytes/faiss/rank_bm25/ragas versions, git SHA, model revision, index `manifest` hash. This block's output is the first thing a reader sees (F8).

### 9.4 Structure and naming

Cell titles as `Cell N: <verb phrase>` (already the convention — keep it), one concern per cell, max ~120 lines per cell, imports inside the cell that uses them, and a closing `## Results` markdown section in every notebook that reads the numbers back to the reader in 3–5 sentences.

### 9.5 Execution evidence policy (F2)

Ship each notebook at least once **executed top-to-bottom**, with outputs kept unless > 5 MB; store a companion `docs/runs/<run_id>/` folder holding the rendered summary (scorecard CSV + failure list + charts). If a notebook cannot be executed (no GPU/API key), it must print an explicit `SKIPPED: <reason>` sentinel and the artifacts must record `"status": "skipped"` — never a silently empty notebook. Notebook outputs are limited to the summary cells; bulk tables live in artifacts.

### 9.6 Runtime and determinism budget

Target ceiling per notebook (warm Colab session): trainers ≤ 25 min, runners ≤ 45 min per 50 questions (scale for larger sets), evaluator ≤ 6 min excluding judge/RAGAS API latency. Any cell exceeding 60 s prints progress (already true for the runner — extend to the evaluator).

---

## 10. S5 — Error analysis and narrative

### 10.1 Failure taxonomy (machine-assigned, per question)

| Class | Assignment rule |
|---|---|
| `gold_not_in_index` | Gold chunk id absent from the index (data defect, not model defect) |
| `retrieval_miss` | Gold present in index but not in Top-5 |
| `rerank_demote` | Gold in Top-20 pre-rerank but pushed out of Top-5 by the reranker |
| `generation_omission` | Gold retrieved, but ≥ 1 key fact missing from the answer |
| `fact_error` | A number/date/amount contradicts the gold facts |
| `citation_miss` | No `[1]–[5]` marker or no document/section cited |
| `over_abstain` | Abstained on an answerable question |
| `under_abstain` | Answered an unanswerable question |
| `language_mismatch` | Answer language ≠ question language |

### 10.2 Stage matrix (the RAG analogue of a confusion matrix)

A 2×2-style table per run — gold in Top-5 × answer correct/incorrect — plus the abstention matrix (`answerable × abstained`) with raw counts. This is the P.A.1.3 confusion-matrix pattern (§3.1) applied where it actually explains our failures, and it makes F15 visible at a glance.

### 10.3 Required narrative per run

One screen, three parts: **What changed** (config diff vs baseline, one line per change), **What it produced** (Block A–D deltas with CI), **Why, with exemplars** (top-3 failures per class, quoted answer + gold + chunk ids), then **Next action**. No claim without a quoted example.

---

## 11. Artifact and schema contract

### 11.1 Run manifest (new) — `eval_reports/<run_id>/run_manifest.json`

`run_id` (`<model_slug>_<precision>_<adapter>_<evalset>_<utcstamp>`), git SHA, model id + revision, adapter path + hash, precision, quantization, `USE_LORA`, prompt version hash, retrieval config + index manifest hash, `EVAL_SET` plus its counts (`total`/`answerable`/`unanswerable`) and set hash, `top_k`, GPU, versions block, seeds, judge model + prompt hash, `--no-cache` flag, start/end timestamps, artifact paths. `"status": "ok" | "partial" | "skipped"` with a reason.

### 11.2 Stable artifact set per run

| File | Content |
|---|---|
| `per_question.csv` | One row per question; **stable column names**, `null` for not-applicable (schema in Appendix B) |
| `scorecard.csv` | Blocks A–D, one row per run, with `n` and SD columns |
| `ragas_per_question.csv` | One row per answerable question + metric NaNs made explicit |
| `judge_per_question.csv` | Scores, rationale, raw response hash, latency, tokens |
| `failures.md` | Taxonomy counts, stage matrix, top-3 exemplars per class |
| `human_validation_sheet.xlsx` / `human_validation_scored.xlsx` | Blank and scored sheets, status column |
| `manifest.json` | §11.1 |
| `charts/*.png` | Block-A bars with CI, latency distribution, abstention matrix, VRAM |

Naming is per-run (`F17`): no fixed filenames that overwrite.

### 11.3 JSON hygiene

No `NaN`/`Infinity` (`F6`): use `null` and a sibling `"n_a_reason"`. Every file carries `"schema_version"`. `data/eval/*.json` regenerated by the next run must satisfy `json.loads` strictly — add that as an assertion.

---

## 12. Acceptance criteria

A change is "done" only when all of the following hold:

1. `scorecard.csv` for a declared evaluation set shows Blocks A–D, each with `n`, SD, and that set's P@5 ceiling (0.2100 on S50, 0.2050 on S100); `P@5 / ceiling` is displayed.
2. No table anywhere prints a bare `NaN`; `n/a` always carries a reason.
3. Deterministic metrics are computed by the shared module and are **identical** whether produced by the runner or the evaluator (byte-level CSV equality on the same preds file).
4. `pytest tests/` covers: P@5 with < 5 retrieved, de-duplicated IDs, `R@5` with `|gold| > 5`, `kf_match` normalization cases (`₱1,000` vs `1000`, `90 days` vs `90-day`), NaN policy, and the `is_answerable`-missing error.
5. Judge path passes an explicit temperature-0 config, validates schema, clamps to 1–5, and records prompt hash + raw response.
6. RAGAS joins on `id`, asserts full coverage, and its version is recorded in the manifest.
7. Requirement gates fire on a deliberately corrupted fixture (49 questions, `top_k=3`, duplicate IDs).
8. Each of `notebooks/01`–`05` has been executed top-to-bottom with outputs kept (or an explicit `SKIPPED` sentinel).
9. `scripts/07` regeneration reproduces `notebooks/` byte-for-byte.
10. `data/eval/*.json` parse under strict JSON.
11. `failures.md` is generated, not written by hand.
12. `CHANGELOG.md` records the run id and the metric deltas it claims.

---

## 13. Phased plan (specification only — no code in this change)

| Phase | Content | Touches | Est. effort |
|---|---|---|---|
| **P0 — Honesty** (do first) | `ai3eval/metrics.py` + tests; P@5 ceiling/normalization; NaN → null; `is_answerable` gate; RAGAS `id` join + `raise_exceptions`; judge temperature/schema/clamp/retry; requirement gates; run manifest | `scripts/07`, `notebooks/03`–`05`, new `ai3eval/`, `tests/` | 2–3 days |
| **P1 — Readability** | Four-block scorecard, precision rules, `n`/SD/CI, comparability banner, per-question grouped table, glossary, IEEE table regeneration from `scorecard.csv` | `scripts/07`, `notebooks/05` | 1–2 days |
| **P2 — Performance** | Stage-split timers, latency sub-suite, VRAM run peak, throughput/cost, content-addressed caches | `notebooks/03`/`04`, `scripts/09`, new cache util | 2 days |
| **P3 — Evidence & analysis** | Executed-notebook policy, failure taxonomy + `failures.md`, stage/abstention matrices, human-validation sampling, CHANGELOG integration | `scripts/07`, `notebooks/05`, `docs/runs/` | 1–2 days |

Sequencing note: P0 must precede any new benchmark run, otherwise the paper will quote numbers whose denominators we already know are misleading (F1, F5, F10).

---

## 14. Risks and open questions

**Risks**

| Risk | Mitigation |
|---|---|
| RAGAS API churn across versions | Pin + record version in manifest; wrap the call adapter layer |
| Judge cost/time grows with cache misses | Cache by content hash; batch; `MAX_CALLS` guard |
| GPU variance (T4 vs L4) invalidates comparisons | `comparable_with` field; hardware-normalized metric; footnote in every table |
| Executed notebooks bloat the repo | Keep only summary outputs; strip bulk tables; artifacts carry the data |
| `scripts/07` becomes unmaintainable as the single source | Split generator into per-notebook modules before P1 grows it |

**Open questions for the group**

1. ~~**50 vs 100 questions**~~ — **Resolved (2026-12-01):** 50 is the *minimum*; larger sets are permitted and preferred for statistical power. Remaining choice: whether the paper's primary table reports S50 or S100. Whichever is used, every compared run must share that set, and the matching ceiling (0.2100 vs 0.2050) must be printed with it.
2. **Judge model** — Gemini 2.5 Flash vs OpenAI mini: one judge for all runs, and what is the budget for re-scoring?
3. **Latency sub-suite** — 10 questions × 3 repeats is ~30 extra generations; acceptable on L4?
4. **Human validation** — who scores, and is the `ceil(0.2 × total)` sample taken per run or shared across runs (10 on S50, 20 on S100)?
5. **Adapter weights** — keep out of git (current choice) and host on Hugging Face Hub / release asset? The `adapters/*/README` pointers would then be canonical.

---

## Appendix A — Target scorecard layout (mock)

```text
A. RETRIEVAL  (S50: n = 40 answerable; ceiling P@5 = 0.2100 because |gold| = 1 for 38 questions)
+---------+-------+----------------+-------+-------+--------+--------+--------+
| Run     | GPU   | P@5            | P@5/c | R@5   | MRR@5  | Hit@1  | Hit@5  |
+---------+-------+----------------+-------+-------+--------+--------+--------+
| SFT v2  | L4    | 0.175 ± 0.02   | 0.833 | 0.825 | 0.721  | 0.650  | 0.825  |
| base    | L4    | 0.168 ± 0.02   | 0.800 | 0.800 | 0.690  | 0.625  | 0.800  |
+---------+-------+----------------+-------+-------+--------+--------+--------+
  Footnote: P@5 = rel/5. Ceiling = (Σ min(|gold|,5)/5) / n_answerable: S50 = (38x0.2 + 2x0.4)/40 = 0.2100;
  S100 = (78x0.2 + 2x0.4)/80 = 0.2050. SD = population SD; CIs in scorecard.csv.
```

```text
C. SAFETY & ABSTENTION   (S50: unanswerable n = 10 | answerable n = 40)
  CAR (system)   8/10 = 0.800   [gate 5, model 3]
  CAR (model)    3/10 = 0.300
  FAR            4/40 = 0.100   <- over-abstention on answerable questions
```

## Appendix B — Per-question record schema (`per_question.csv`)

`id`, `run_id`, `lang`, `category`, `is_answerable`, `question`, `ground_truth`, `answer`, `gold_ids`, `retrieved_ids`, `gold_rank`, `p_at_5`, `p_at_5_norm`, `r_at_5`, `mrr_at_5`, `kf_matched`, `kf_total`, `kf_exact`, `kf_matched_aliases`, `citation_marker` (bool), `citation_doc_section` (bool), `abstained`, `abstention_source` (`none|gate|model`), `max_dense_score`, `max_rerank_score`, `ragas_context_precision`, `ragas_context_recall`, `ragas_faithfulness`, `ragas_answer_relevancy`, `ragas_answer_correctness`, `judge_completeness`, `judge_clarity`, `judge_rationale`, `failure_stage`, `failure_reason`, `gate_ms`, `retrieval_ms`, `rerank_ms`, `prefill_ms`, `decode_ms`, `post_ms`, `latency_s`, `prompt_tokens`, `gen_tokens`, `peak_vram_mib`, `schema_version`.

## Appendix C — Glossary (shipped inside each notebook)

`P@5` relevance of the five retrieved chunks; ceiling-limited on single-gold questions. `R@5` share of gold chunks found in Top-5. `MRR@5` reciprocal rank of the first gold hit. `KF Exact` all key facts present. `CAR` share of unanswerable questions correctly refused, split by who refused. `FAR` share of answerable questions wrongly refused. `RAGAS` reference-based LLM metrics. `Judge` independent 1–5 rubric scoring. `Latency` wall clock for one end-to-end question, warmup excluded, stage split recorded.

---

## Appendix D — Repository packaging delivered with this spec

Applied in this change (no project code touched):

| Action | Detail |
|---|---|
| `.gitignore` rewritten | Source-and-results only; weights, index binaries, generated splits, derived crops, Colab bundles, run dumps, and third-party course material excluded |
| History rebuilt | Fresh single-commit history (previous 25 commits, 442 MB, backed up at `C:/Users/null/Downloads/AI3-git-backup-20261201/.git`); remote `origin` reattached to `github.com/Caravanned/AI3` |
| Upload size | 64 files, 45.4 MB, largest 33.4 MB — under GitHub's 100 MB per-file limit, which the previous 133 MB weight blobs would have violated |
| Not pushed | Local commit only, per `.agents/rules/git-auto-commit.md` |

