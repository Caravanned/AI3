# Session Handoff — State After Session 0

**Written:** 2026-12-01 · **Commit:** `ce34d81` (pushed to `github.com/Caravanned/AI3`, branch `main`)
**Purpose:** everything needed to resume after a context compaction, in one page.

---

## Where the project stands

| Area | State |
|---|---|
| Repository | 73 files, 45.6 MB, clean tree, `origin/main` in sync — pushable and already pushed |
| Experiment tracking | **implemented and locally verified** (Session 0 complete) |
| Notebook execution | none — all five notebooks still ship unexecuted (spec finding F2) |
| Evaluations | not run; correctness gates from spec §8 not yet applied |
| Specs | metrics spec + readability review + implementation plan all written |
| Colab verification | **not started** — see [sessions/S1_VERIFY_TRACKING.md](sessions/S1_VERIFY_TRACKING.md) |

## What exists now (the tracking stack)

| File | Role |
|---|---|
| `ai3_tracking.py` | MLflow logging, HF adapter publishing, strict-JSON run manifest, provenance |
| `scripts/tracking_cells.py` | notebook glue cells (trainer / runner / evaluator), plain strings |
| `scripts/07_generate_notebooks.py` | appends those cells to notebooks 01–05 (notebooks stay generated) |
| `scripts/08_prepare_colab_upload.py` | ships `ai3_tracking.py` in all four upload folders |
| `scripts/11_sync_tracking_to_drive.py` | SQLite-backup-API copy of `mlflow.db` + `mlartifacts/` + `manifests/` to Drive |
| `scripts/nb_extract.py` | read/summarise any `.ipynb` (outline, stats, check, json, strip) |

Manifest schema `ai3.run_manifest/1` is the join key:
`mlflow_run_id -> hf revision -> git SHA -> index hash -> prompt hash`.

## Hard-won constraints (do not rediscover)

1. **MLflow 3.x refuses the file store** unless `MLFLOW_ALLOW_FILE_STORE=true`. Default here is `sqlite:///<base_dir>/mlflow.db` with `mlartifacts/` beside it.
2. **SQLite needs `alembic`.** Full `mlflow` has it; `mlflow-skinny` does not.
3. **`BASE_DIR` wins the module import.** The tracking cells do `sys.path.insert(0, str(BASE_DIR))`, so the `ai3_tracking.py` sitting next to the notebook is the one that runs — refresh it via `scripts/08` after editing the module.
4. **Never point SQLite at the Drive mount while training.** Log locally, sync at the end.
5. **No local GPU path.** `nvidia-smi` returns `NVML: Unknown Error` and no interpreter has `peft`/`trl`/`bitsandbytes`/`datasets`, so training, runs, and evaluations happen in Colab.
6. **Evaluation set is a floor.** 50 questions minimum (40/10); 100 (80/20) is allowed. P@5 ceilings: **0.2100 (S50)**, **0.2050 (S100)**. A set must be declared, never inferred.

## Decisions still open (blocking later sessions, not S1)

| # | Decision | Blocks |
|---|---|---|
| 1 | Primary table: **S50** or **S100** | Session 3 (runs must share one set) |
| 2 | Publish adapters to **HF Hub** (private) or keep local | Session 2 (lineage) |
| 3 | Judge model: **Gemini 2.5 Flash** or **OpenAI mini** | Session 4 (RAGAS + judge) |

## Next action

`docs/sessions/S1_VERIFY_TRACKING.md` — a ~10 minute Colab smoke run (2 optimizer steps) with a four-item acceptance checklist. Nothing else should start until it passes.

## Session map

```text
S0 tracking foundation   DONE              S4 evaluations        blocked on: S3 + decision 3
S1 verify on Colab       NEXT              S5 metric readability blocked on: S4
S2 training + lineage    blocked on: S1    S6 spec restructuring  independent
S3 runner runs           blocked on: S1+2
```

## Reading order for a fresh start

1. This file.
2. `docs/sessions/S1_VERIFY_TRACKING.md` — the immediate task.
3. `docs/IMPLEMENTATION_PLAN.md` — sessions, acceptance criteria, risks.
4. `docs/METRICS_READABILITY_AND_QUALITY_SPEC.md` §5 (metric contract) and §8 (evaluator quality) — only when Session 4 approaches.
