# Implementation Plan — Tracking First, Then Training, Runs, Evaluations

**Project:** Philippine Voting Process Helper NLP (`Botobot / Group 6`)
**Date:** 2026-12-01
**Handing off?** [handoff/README.md](handoff/README.md) is the self-contained package for a new owner.
**Current state:** [SESSION_HANDOFF.md](SESSION_HANDOFF.md) · **Immediate task:** [sessions/S1_VERIFY_TRACKING.md](sessions/S1_VERIFY_TRACKING.md)
**Companions:** [METRICS_READABILITY_AND_QUALITY_SPEC.md](METRICS_READABILITY_AND_QUALITY_SPEC.md), [SPEC_READABILITY_REVIEW.md](SPEC_READABILITY_REVIEW.md)

---

## 0. Why this order

The group asked for **comparisons and artifact lineage first**. That is also the correct dependency order: every later session produces numbers, and numbers are worthless if you cannot later answer *which run, which weights, which data, which prompt* produced them. Track first, then generate what gets tracked.

```text
Session 0  tracking foundation        (no GPU)   <- done in this change
Session 1  verify tracking on Colab   (GPU)      gate: one run visible in the UI
Session 2  training + adapter lineage (GPU)      produces adapters + MLflow runs
Session 3  runner runs                (GPU)      produces predictions + run metrics
Session 4  evaluations                (API+GPU)  produces the paper's numbers
Session 5  metric readability         (no GPU)   produces the report tables
Session 6  spec restructuring         (no GPU)   produces the reading experience
```

**Hard rule:** no final paper number is produced before Session 4's correctness gates pass. Otherwise the group re-runs everything when a metric definition changes.

Each session below is self-contained: it states what to read on entry, what to produce, and how to prove it is finished. Any session can be started cold, by a human or an agent.

---

## Session 0 — Tracking foundation (done)

**Status:** complete in this change.

| Delivered | Path |
|---|---|
| Tracking library: MLflow runs, HF adapter lineage, strict-JSON manifests, provenance | `ai3_tracking.py` |
| Notebook glue cells (trainer / runner / evaluator) | `scripts/tracking_cells.py` |
| Cells wired into every generated notebook | `scripts/07_generate_notebooks.py` |
| Module shipped with every Colab upload folder + docs | `scripts/08_prepare_colab_upload.py` |
| Consistent store copy to Drive (SQLite backup API) | `scripts/11_sync_tracking_to_drive.py` |

**Verified locally:** two runs logged to SQLite, comparison query ordered by metric, artifacts stored per run, git SHA captured in provenance, `NaN@@/`Infinity` sanitised to `null`, hub upload degrades safely without a token.

**Known constraints discovered while building this (do not relearn them):**

1. MLflow 3.x **refuses the legacy file store** ("maintenance mode") unless `MLFLOW_ALLOW_FILE_STORE=true`. The default here is `sqlite:///<base>/mlflow.db`.
2. A SQLite store needs `alembic`. `pip install mlflow` (full) brings it; `mlflow-skinny` alone does not.
3. Never point SQLite at the Drive mount while training. Log to `/content`, then run the sync script once at the end.

---

## Session 1 — Verify tracking end to end on Colab

**Goal:** prove the plumbing works where it will actually run, before relying on it.
**Needs:** GPU runtime, ~10 min, no API keys.

Steps:

1. Upload `notebooks/01_Train_Qwen35_4B_LoRA.ipynb` + `colab_upload/01_Train_Qwen35_4B/` (which now contains `ai3_tracking.py`).
2. Cell 1 must install `mlflow`; if it does not yet, add `mlflow` to the install line.
3. Set `AI3_MAX_STEPS=2` (smoke run), run the notebook to the end.
4. Run the new Cell 9.

**Acceptance (all four):**

- Console shows `[tracking] logged run ... -> <run_id>`;
- `/content/AI_3_BotoGuard/manifests/<run>.json` exists and parses with `json.loads` (no `NaN`);
- `mlflow.db` exists and is non-trivial in size;
- `mlflow ui --backend-store-uri "sqlite:////content/AI_3_BotoGuard/mlflow.db"` lists the run with its metrics **and** attached artifacts.

**Exit:** download `mlflow.db` + `mlartifacts/` + `manifests/`, run `scripts/11_sync_tracking_to_drive.py --source <download> --dest "G:/My Drive/AI_3_BotoGuard/tracking"`, then browse the UI from the Drive copy. **This closes the comparison requirement.**

---

## Session 2 — Training with adapter lineage

**Goal:** every trained adapter is addressable forever as *metrics → run → revision*.
**Needs:** GPU runtime, HF account + token (optional), ~40 min per model.

Steps:

1. Create a private HF repo namespace decision: `AI3_HF_PREFIX=<user-or-org>/ai3-adapters`.
2. Export `HF_TOKEN` in Colab **secrets** (never inline — the sample notebook's `wandb.login(key='')` is the anti-pattern).
3. Run `01` (Qwen) and `02` (Gemma) with `AI3_HF_PUSH=1`, full epochs.
4. After each: confirm the manifest contains `adapter.revision` and `adapter.url`.

**Acceptance:**

- Two MLflow runs in `ai3-sft`, each with `train_metrics.json`, curves, adapter config;
- Two HF repos with a revision hash recorded in the manifest;
- `git sha` + `dirty` recorded in provenance (Colab has no repo — expect `null`, and record the adapter revision instead);
- `adapters/*/README.md` updated with the HF URL + revision.

**Exit state:** adapters are reproducible-by-reference: given the manifest, anyone can pull the exact weights.

---

## Session 3 — Runner runs

**Goal:** comparable RAG runs, each declaring its evaluation set, with stage-level performance.
**Needs:** GPU runtime + index files + eval set.

Steps:

1. **Declare the set** (open decision): `EVAL_SET = "S50"` or `"S100"`. Do not let the notebook infer it — that is finding F10. All runs in one table must share it.
2. Run `03` (Qwen) and `04` (Gemma), LoRA on, reranker on, on the same set.
3. Add the stage timings from spec §7.1 (`retrieval_ms`, `rerank_ms`, `prefill_ms`, `decode_ms`) — the runner currently records one end-to-end number.
4. Let the new Cell 11 log to `ai3-rag`.

**Acceptance:**

- One MLflow run per configuration, with `P@5`, `R@5`, `KF-exact`, `CAR`/`FAR`, latency mean + P95;
- `*_preds.jsonl` attached;
- manifest carries `system_prompt_sha256` and `index_manifest` (so prompt and index changes are traceable);
- two runs on the same `EVAL_SET` are directly comparable in the UI.

---

## Session 4 — Evaluations

**Goal:** the numbers that go in the paper, produced once, defensibly.
**Needs:** judge API key, ~20–40 min for RAGAS + judge.

Order inside the session matters:

1. **Correctness gates first** (spec §8): single scoring module, key-fact normalisation, RAGAS `id`-join, judge temperature/schema/retry, eval-set floors, `ceil(0.2 × n)` human sample.
2. Then run `05` over the Session 3 predictions.
3. Let the new Cell 9 log one MLflow run **per configuration** to `ai3-eval`.

**Acceptance:**

- `scorecard.csv` shows the four blocks with `n`, SD, and `P@5 / ceiling` (0.2100 for S50, 0.2050 for S100);
- no bare `NaN` anywhere in the exported tables;
- RAGAS + judge rows join back to every prediction id (no silent gaps);
- human sheet sized to the set, `scored`/`pending` status visible;
- every configuration visible as its own MLflow run, so the comparison table is a query, not a manual transcription.

---

## Session 5 — Metric readability in the notebooks

**Goal:** a reader opening the notebook sees the numbers correctly, without a doc.

Work items map 1:1 to spec §6: four-block scorecard, 3-decimal rule, `n` + SD + CI columns, best-in-bold, comparability banner (GPU, precision, adapter revision, set), per-question table with `failure_stage`, glossary block, and `failures.md` generated rather than hand-written.

**Acceptance:** the acceptance checklist in spec §12, items 1, 2, 11.

---

## Session 6 — Spec restructuring

**Goal:** make the specs readable, per [SPEC_READABILITY_REVIEW.md](SPEC_READABILITY_REVIEW.md).
Apply, in order: `docs/README.md` index + status dashboard → findings status register → split the metrics spec → writing rules (≤25 words/sentence, ≤120-char cells) → rename areas to A1–A7 and sessions to Session 0–6.

**Acceptance:** no document exceeds a 10-minute read; every finding has a status; the index routes three audiences (new member, evaluator, paper author).

---

## Dependency and risk register

| Risk | Impact | Mitigation |
|---|---|---|
| MLflow file store chosen by habit | Sessions 1–4 fail at first log | Default is SQLite; error text names the fix |
| `mlflow-skinny` without `alembic` | SQLite backend import error | Session 1 installs full `mlflow` |
| Runs compared across different `EVAL_SET` | Invalid paper claim | Set declared in Session 3 and stamped into every run/manifest |
| Adapter pushed twice with same repo | Ambiguous lineage | Manifest stores the revision hash, not just the repo id |
| SQLite written directly on Drive | Corrupt store | Log locally, sync with Session 1 script |
| Judge re-scored after a reporting change | Numbers move | Judge cache keyed by content hash (spec §7.5) |

## Definition of done for the whole plan

A fresh clone, plus the Drive `tracking/` folder, must let someone answer all five without asking a human:

1. Which configuration scored best on `R@5`? (MLflow comparison)
2. Which exact adapter produced it? (manifest → HF revision)
3. Which data and prompt? (manifest → index hash, prompt hash, git SHA)
4. Is `P@5 = 0.175` good? (ceiling-normalised column says 83%)
5. Which failures explain the rest? (`failures.md` taxonomy)
