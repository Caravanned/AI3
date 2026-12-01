# Task Queue — start at Task 1

Order is deliberate. Tasks 2–4 produce numbers; running them out of order means re-running everything when a definition changes.

```text
Task 1  tracking verification        (GPU, ~15 min)   no dependencies
Task 2  evaluator correctness        (no GPU)         unblocks trustworthy numbers
Task 3  run the RAG configurations   (GPU)            needs 1 + 2
Task 4  evaluations + human checks   (API)            needs 3
Task 5  notebook readability         (no GPU)         needs 4
Task 6  spec restructuring           (no GPU)         optional, independent
```

---

## Task 1 — Verify experiment tracking on a GPU box

**Why:** tracking was implemented and verified locally against real MLflow, but never exercised where it will actually run. Until this passes, every run's metadata is lost when the machine dies.

**Steps**

1. Put the repo somewhere with a GPU, or upload notebook 01 plus the matching folder from `../../colab_upload/`.
2. In the config cell set `MAX_STEPS = 2` and `ADAPTER_TAG = "_smoke"` — the tag stops a junk adapter overwriting a real one.
3. Run the notebook end to end. It needs the full `mlflow` package (not skinny).
4. Check the tracking cell output and the store.

**Acceptance — all four**

- [ ] console shows `[tracking] logged run ... -> <run_id>`
- [ ] `<BASE_DIR>/manifests/<run>.json` exists and parses with plain `json.loads` (no `NaN`)
- [ ] `mlflow.db` exists and `MlflowClient` lists the run **with** its artifacts
- [ ] `mlflow ui` opens the store and shows the run

**Then:** revert to -1 and _8bit.
**Runtime:** ~15 min, almost all of it loading a 4B model in 8-bit. The two training steps take seconds.

---

## Task 2 — Make the evaluator trustworthy (no GPU needed)

**Why:** the current evaluator can produce wrong numbers without anyone noticing. Highest value per hour in this list.

Work through `../METRICS_READABILITY_AND_QUALITY_SPEC.md` sections 5 and 8:

1. **One scoring module.** Key-fact matching exists three times (runner, evaluator, retrieval script). Extract it; notebooks call it.
2. **Fix key-fact matching.** It is a lowercase substring test today, so a peso amount and a date can fail to match their own ground truth. Normalise numbers, dates, case, punctuation.
3. **Judge determinism.** Pass an explicit temperature-0 config (the Gemini path passes none today), validate JSON against a schema, clamp to 1-5, retry with backoff, cache by content hash.
4. **RAGAS joins on id, not row order.** Add raise_exceptions so failures are loud.
5. **Requirement gates.** Hard-fail when total < 50, answerable < 40, unanswerable < 10, top_k != 5, or the declared set is missing.
6. **No NaN anywhere.** Not-applicable metrics are null with a reason.

**Acceptance:** tests cover P@5 with fewer than 5 retrieved, duplicate ids, R@5 when |gold| > 5, the key-fact normalisation cases, and the NaN policy; a corrupted fixture trips every gate.

---

## Task 3 — Run the RAG configurations (GPU)

1. Decide the set: **S50** (course minimum) or **S100** (more power). Declare it; never let the notebook infer it.
2. Run 03 (Qwen 3.5 4B) and 04 (Gemma 4 E4B) on the same set, LoRA on, reranker on.
3. Add stage timings — retrieval, rerank, prefill, decode. Only end-to-end latency is recorded today.

**Acceptance:** one tracking run per configuration with P@5, R@5, key-fact exact, CAR, FAR, mean and P95 latency; predictions attached; manifest carries prompt and index hashes.

---

## Task 4 — Evaluations and human validation

Run the evaluator over Task 3 predictions. RAGAS and the judge need a key from the environment or notebook secrets — never inline.

**Acceptance**

- [ ] scorecard shows four blocks with n, SD, and P@5 divided by ceiling (0.2100 for S50, 0.2050 for S100)
- [ ] no bare NaN in exported tables
- [ ] RAGAS and judge rows join back to every prediction id
- [ ] human sheet sized to the set — 20% of questions, minimum 10 — with scored/pending status
- [ ] every configuration appears as its own tracking run

---

## Task 5 — Metric readability in the notebooks

Follow spec section 6: four-block scorecard, 3-decimal rule, n plus SD and CI, best-in-bold, comparability banner (GPU, precision, adapter revision, set), per-question table with a failure_stage column, glossary, generated failures.md.

**Acceptance:** spec section 12 checklist items 1, 2 and 11.

---

## Task 6 — Spec restructuring (optional)

See the readability review: create a docs index with a status dashboard, split findings into a status register, split the metrics spec into focused documents, apply the writing rules (25 words per sentence, 120-character table cells).

---

## House rules

1. **Change the generator, not the notebook.** The generator rewrites all five and is idempotent.
2. **Commit small and locally**, then push. See ../../.agents/rules/git-auto-commit.md.
3. **Never quote a number without its denominator** and, for P@5, its ceiling.
4. **Do not run the final paper numbers until Task 2 lands.**
