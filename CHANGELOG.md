# Changelog — Philippine Voting Process Helper NLP (`Botobot / Group 6`)

All notable changes to the corpus pipeline, hybrid index, SFT datasets, Colab notebooks, evaluation suite, and documentation are tracked in this file.

---

## [Unreleased]

### Planned
- Run the paired 2×2 `16-bit` vs. `8-bit` evaluation on `test_100_questions.jsonl` using the new **SFT v2** adapters on `NVIDIA L4`.
- Execute [`notebooks/05_Evaluate_RAGAS_and_Judge.ipynb`](notebooks/05_Evaluate_RAGAS_and_Judge.ipynb) for RAGAS, independent LLM-as-a-Judge, blinded `>= 20%` human validation (Cohen's κ), and IEEE paper tables.

---

## [2026-12-01] — Source-Only Repository Packaging & Metrics/Quality Spec Sheet

### Added
- **Metrics, Performance & Quality Spec ([docs/METRICS_READABILITY_AND_QUALITY_SPEC.md](docs/METRICS_READABILITY_AND_QUALITY_SPEC.md)):** Specification only — **no implementation in this change**. Covers (1) a metric contract with denominators, bounds, and ceiling caveats (M0–M16); (2) a four-block scorecard replacing the current 17-column table; (3) stage-split latency/VRAM/throughput/cost instrumentation and content-addressed judge/RAGAS caches; (4) evaluator correctness hardening (shared scoring module, key-fact normalization, judge determinism/schema/retries, RAGAS `id`-join, requirement gates, human-validation sampling); (5) notebook reproducibility (generator-as-source-of-truth, parameter cells, seeds, version capture, execution evidence); (6) a machine-assigned failure taxonomy plus stage/abstention matrices; (7) run-manifest and artifact schemas, acceptance criteria, and a P0–P3 plan.
- **Finding catalogue (F1–F17):** Documents that `Precision@5` has a hard ceiling of `0.21` on the 50-question set (`38` of `40` answerable questions have a single gold chunk), so the reported `P@5 = 0.175` is `83%` of the ceiling; that all five notebooks ship unexecuted (`execution_count = null`, `0` outputs); that key-fact matching is implemented three times; that the Gemini judge runs without an explicit temperature, schema validation, or retries; that RAGAS results are joined by row order; that three metric JSONs contain invalid `NaN` literals; and that the evaluator prefers `test_100_questions.jsonl` over the required 50-question standard without a gate.
- **Sample P.A. notebook review:** Adopt/avoid tables for `Sample/P_A_1_1`–`P_A_1_3` (adopt `enforce_reproducibility()`, `classification_report` tables, confidence-bucketed error analysis; avoid test-set re-fitting, tick labels from `report.keys()`, undefined `train()`, empty cells, inline API keys, and unexecuted notebooks).

- **Notebook extractor ([scripts/nb_extract.py](scripts/nb_extract.py)):** nbformat-based CLI so reading any `.ipynb` is one command instead of ad-hoc JSON parsing. Modes: `--outline` (default, one line per cell), `--full`, `--stats`, `--check` (non-zero exit on hygiene problems), `--json`, plus `--cells 0,3,7-9`, `--kind`, `--outputs`/`--outputs-full`, `--images`, `--strip-to` (output-free copy, safe to commit) and `--validate`. Never prints base64; reports image outputs by size. Immediately surfaced spec finding F2: `notebooks/01`–`05` report `0/8`, `0/8`, `0/10`, `0/10`, `0/8` executed code cells, while `Web Outputs/03` is `10/10` executed at `490 KB` (`24 KB` of source).
- **Colab operator skill ([.agents/skills/colab-operator/](.agents/skills/colab-operator/)):** Registered Google's bundled `SKILL.md` (byte-identical) so sessions load the `colab-operator` skill automatically, plus `LOCAL-NOTES.md` recording this machine's install state, the lock-file blocker, and both the non-admin `HOME` workaround and the elevated `takeown`/`icacls` repair.

### Changed
- **Repository packaged as source-only (`0d87503`):** [.gitignore](.gitignore) rewritten so GitHub carries only what is needed to recreate the project — extraction/chunking/SFT/index/eval scripts, notebooks `01`–`05`, spec/report docs, corpus source PDFs, adapter configs + training curves, `master_sft.jsonl`, extracted text, and final eval results (**64 files, 45.4 MB**, largest file `33.4 MB`).
- **History rebuilt to satisfy GitHub limits:** The previous 25-commit history (442 MB, including four `adapter_model.safetensors` blobs of `81`–`133 MB` that would be rejected outright by GitHub's 100 MB per-file cap) was replaced with a single clean root commit; the old history is preserved locally at `C:/Users/null/Downloads/AI3-git-backup-20261201/.git`. Remote `origin` reattached to `github.com/Caravanned/AI3`. **Not pushed** — local commit only, per [.agents/rules/git-auto-commit.md](.agents/rules/git-auto-commit.md).
- **Excluded from publication (still on disk):** LoRA `.safetensors` weights, downloaded HF models (`models/`), hybrid-index binaries (`data/index/*.npy`, `bm25_tokens.json`, `chunks_index.jsonl`), per-model SFT splits, derived PDF crops, Colab bundles, run dumps (`Web Outputs/`), root-level notebook duplicates, and `Sample/` (instructor IP + LIAR dataset).

- **Evaluation-set contract clarified (50 is a minimum, not a fixed size):** Added `§5.0 Evaluation sets` to [docs/METRICS_READABILITY_AND_QUALITY_SPEC.md](docs/METRICS_READABILITY_AND_QUALITY_SPEC.md) defining **S50** (`50/40/10`, P@5 ceiling **`0.2100`**, human sample `10`) and **S100** (`100/80/20`, ceiling **`0.2050`**, sample `20`). Requirement gates (`§8.7`) now enforce *floors* (`total ≥ 50`, `answerable ≥ 40`, `unanswerable ≥ 10`, `top_k = 5`) instead of equality, so the 100-question suite is a legitimate, stronger choice. The defect recorded as **F10** is therefore the *implicit* set selection, not the larger set: every run must declare `EVAL_SET`, record its counts and set hash in the manifest, and be compared only against runs on the same set. Also corrected: per-set P@5 ceilings (`F1`), denominators that were pinned to `40` (`§5`, `§6.1`), the human-sample formula `ceil(0.2 × total)` (`§8.6`, `F11`), the `<standard>` -> `<evalset>` run-id field, and open question `§14.1` marked **resolved** (remaining choice: S50 or S100 as the paper's primary table).
### Fixed
- Removed the `.DS_Store`/archive/log/editor-junk classes of files from version control paths that previously allowed them.
- **Colab CLI repaired:** `google-colab-cli 0.8.0` now runs (`colab version` -> `0.8.0`, `colab --help` exit `0`) after installing its missing `click`, `packaging`, `prompt-toolkit`, and `pygments` dependencies into the user site-packages. Note: `colab --version` is not a valid flag — the subcommand is `colab version`. Two stale 0-byte lock files under `~/.config/colab-cli/` still deny access to the current user and must be reset from an elevated prompt (documented in the skill's `LOCAL-NOTES.md`).

---

## [2026-11-26] — SFT v2 Retraining, Base Ablation, 100-Question Benchmark & Evaluation Suite (`05`)

### Added
- **SFT v2 Dataset (`485a50b`):** Upgraded [`scripts/03_generate_sft.py`](scripts/03_generate_sft.py) & [`04_verify_and_export.py`](scripts/04_verify_and_export.py) to **75% RAG-context** (`[1]`–`[3]` with distractors, concise answers, inline citations) + **18% hard-negative abstention** + **7% closed-book** (`543` train / `82` val across `213`/`22` disjoint `section_key`s, `0` audit rejections, `0` leakage).
- **Base (`USE_LORA=False`) Ablation Study (`data/eval/qwen35_8bit_nolora_ablation_preds.jsonl`):** Ran `Qwen/Qwen3.5-4B` (`8-bit`, `USE_LORA=False`, new reranker gate + concise prompt) on the 50-Q `L4` cache: `87.5%` exact `key_facts`, **`90.0%` flagged / `100%` true semantic CAR**, `90.0%` inline `[1]`–`[5]` citations, `37.4s` avg latency (vs. SFT v1's `92.5%` `key_facts`, `100%` legal citations, `30%` CAR, `60.6s`).
- **SFT v2 3-Epoch 8-Bit LoRA Adapters (Colab `T4`):**
  - `Qwen/Qwen3.5-4B` v2 ([`adapters/qwen35_4b_lora_8bit_v2/`](adapters/qwen35_4b_lora_8bit_v2)): **`eval_loss=0.1853`** (down from `0.4987`), **`val_token_acc=95.89%`** (up from `88.84%`), `10,081 MiB` peak VRAM, `train_val_curves.png` + 3/3 Priority-0 RAG sanity checks passed.
  - `google/gemma-4-E4B-it` v2 ([`adapters/gemma4_e4b_lora_8bit_v2/`](adapters/gemma4_e4b_lora_8bit_v2)): **`eval_loss=0.1171`** (down from `0.5422`), **`val_token_acc=97.51%`** (up from `88.35%`), `13,903 MiB` peak VRAM, `train_val_curves.png` + 3/3 Priority-0 RAG sanity checks passed.
- **Trainer Improvements (`485a50b`):** Added `EarlyStoppingCallback(patience=1)`, `weight_decay=0.01`, `max_grad_norm=1.0`, `activation_checkpointing_enable`, and **Priority-0 RAG-grounded Cell 8 sanity checks** to Trainers `01` & `02`.
- **100-Question Evaluation Benchmark (`1953d55`):** Created [`data/eval/test_100_questions.jsonl`](data/eval/test_100_questions.jsonl) (`80` answerable `t01`–`t80` + `20` unanswerable `u01`–`u20`, `80` EN / `20` TL, `0` invalid `gold_chunk_ids`) via [`scripts/10_build_test_100_questions.py`](scripts/10_build_test_100_questions.py).
- **Evaluation Suite Notebook (`9bb4f34`):** Built [`notebooks/05_Evaluate_RAGAS_and_Judge.ipynb`](notebooks/05_Evaluate_RAGAS_and_Judge.ipynb) covering deterministic metrics, full per-question Q&A + metrics tables, RAGAS (5 metrics on answerable questions), independent LLM-as-a-Judge (`1–5`), blinded `>= 20%` human validation Excel export + weighted Cohen's κ, and IEEE Markdown/LaTeX table export.
- **Web Outputs Diagnostic Report (`6947067`, `2be3bbe`, `990311e`):** Audited `Web Outputs/` (`Qwen/Qwen3.5-4B` `8-bit` + LoRA on `NVIDIA L4`: `92.5%` exact `key_facts`, `100%` `Recall@5` on L4 cache, `30%` CAR due to retrieval-gate `AND` bug, `60.59s` mean latency) in [`docs/EVALUATION_REPORT_WEB_OUTPUTS.md`](docs/EVALUATION_REPORT_WEB_OUTPUTS.md) with exact clickable code line links.
- **Canonical Frozen Top-5 Retrieval Cache (`ab90c04`, `9bb4f34`):** Pre-generated [`data/eval/frozen_top5_cache.jsonl`](data/eval/frozen_top5_cache.jsonl) and promoted the `L4` (`cand=20, len=1024`) snapshot achieving **`100.0%` `Recall@5`** and **`0.2100` `Precision@5`** (100% of theoretical ceiling).
- **50-Question Verified Eval Set (`e77c95b`):** Audited and staged [`data/eval/test_50_questions.jsonl`](data/eval/test_50_questions.jsonl) (`40` answerable + `10` unanswerable, `0` invalid `gold_chunk_ids`).
- **Colab Web Upload-First Workflow (`7b1b5e3`):** Added [`scripts/08_prepare_colab_upload.py`](scripts/08_prepare_colab_upload.py) and `colab_upload/` (per-notebook folders + 1-click `.zip` bundles + auto-download of outputs, with Google Drive as automatic fallback).
- **Full 3-Epoch 8-Bit LoRA Adapters (`af83ad5`):** Completed full 3-epoch 8-bit LoRA training on Colab `Tesla T4`:
  - `Qwen/Qwen3.5-4B`: `eval_loss=0.4987`, `88.84%` val token acc, `9,023.5 MiB` peak VRAM, `81.04 MB` adapter ([`adapters/qwen35_4b_lora_8bit/`](adapters/qwen35_4b_lora_8bit)).
  - `google/gemma-4-E4B-it`: `eval_loss=0.5422`, `88.35%` val token acc, `13,898.6 MiB` peak VRAM, `133.14 MB` adapter ([`adapters/gemma4_e4b_lora_8bit/`](adapters/gemma4_e4b_lora_8bit)).

### Changed
- **Transparent Notebook Outputs (`9bb4f34`, `1953d55`):** Added `LiveProgressCallback` (per-step loss/LR/VRAM/ETA) + `train_val_curves.png` to Trainers `01`–`02`; added live per-question `Q:`/`A:` + metrics printouts and full 100-row DataFrame display (`max_colwidth=None`) to Runners `03`–`04` and Evaluator `05`.
- **Runner Methodology Fixes (`9bb4f34`):** Fixed Cell 6 abstention gate to be reranker-primary (`max_rerank < -2.0`), expanded `is_abstention()`, added `repetition_penalty=1.08`, `max_new_tokens=320`, 1-query CUDA warmup, empty Markdown table row stripping, and concise + inline `[1]`–`[5]` citation prompt.
- **Documentation & Monitoring (`8282cb8`, `9bb4f34`):** Synced [`docs/NOTEBOOKS_TRAINER_RUNNER_SPEC.md`](docs/NOTEBOOKS_TRAINER_RUNNER_SPEC.md), [`docs/RAG_INDEXING_EMBEDDING_SPEC.md`](docs/RAG_INDEXING_EMBEDDING_SPEC.md), and [`AI3_Progress_Monitoring - GROUP 6.xlsx`](AI3_Progress_Monitoring%20-%20GROUP%206.xlsx).

---

## [2026-11-25] — Corpus Remediation, 551-Chunk Hybrid Index, Local Models & Initial Colab Notebooks

### Added
- **Initial Baseline Pipeline (`f0f48a0`):** Phase 1–2 extraction, cleaning, chunking, SFT generation/export scripts (`01`–`05`), workspace rules (`.agents/rules/`), and initial monitoring workbook.
- **GPU OCR Remediation (`f54f02b`, `a162d53`):** Remediated 58 scan-damaged pages across `comres_11076` (46 pp.) and `comres_11086` (12 pp.) on local RTX 5070 via `onnxruntime-gpu==1.32.0` + CUDA 13 + Docling RapidOCR, achieving `42/42` and `103/103` section continuity (`SEC. 15` Watchers, `SECTION 7`, `SECTION 40` recovered) with `0` stripped lines and `0` typos/non-ASCII.
- **Refined Hierarchical Chunking (`dd05434`):** Sub-split oversized legal tables by category banner with repeated headers + `Table Summary:` and merged 13 orphan intros → **551 verified chunks** (`max=3,015`, `p95=2,195` chars) and **480 SFT v1 examples** (`431` train / `49` val, `0` section leakage).
- **Portable Hybrid Index & Model Downloads (`ff7aef3`, `45570e9`):** Built [`data/index/`](data/index) (`BAAI/bge-m3` `[551, 1024]` CLS L2-norm + `BM25Okapi` RRF `k=60`; 5/5 smoke tests passing) and downloaded all 4 HF models locally (`27.90 GB`, gitignored).
- **Colab Notebooks & T4 8-Bit Smoke Tests (`d22ff90`, `d7cb198`, `f753f5c`, `37a7dfa`, `303428a`, `defad00`):** Authored [`scripts/07_generate_notebooks.py`](scripts/07_generate_notebooks.py), generated Notebooks `01`–`04`, verified 5-step 8-bit LoRA runs on Colab `T4` (`transformers 5.24.1`), and baked in 5 runtime guardrails (`warmup_steps`, post-`SFTTrainer` FP32 LoRA cast, `attn_implementation=None` for `Gemma4AudioModel`, bypassing Gemma 4 Per-Layer Embedding FP32 upcast + `language_model` regex, and silencing `MatMul8bitLt` log spam).
