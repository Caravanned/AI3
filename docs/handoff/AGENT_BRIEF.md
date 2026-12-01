# Agent Brief — paste this into an AI agent to continue the work

```text
You are continuing a university NLP project: a RAG chatbot answering questions
about Philippine election law (1987 Constitution plus COMELEC Resolutions 11076
and 11086) for the 12 May 2025 elections. Stack: Python, Hugging Face, FAISS,
BM25, RAGAS, MLflow. Repo: github.com/Caravanned/AI3

Read, in this order:
  1. README.md
  2. BRIEF.md            state, evidence, traps - read before changing anything
  3. TASKS.md            your queue; start at Task 1
  4. ENVIRONMENTS.md     no Colab: Kaggle / rented GPU / local
  5. ../METRICS_READABILITY_AND_QUALITY_SPEC.md sections 4, 5 and 8

Hard constraints - violating these has already cost this team time:

- Notebooks are GENERATED. Edit ../../scripts/07_generate_notebooks.py and
  ../../scripts/tracking_cells.py, then run python ../../scripts/07_generate_notebooks.py.
  Never hand-edit an .ipynb; it will be overwritten. Regeneration is idempotent.
- MLflow 3.x rejects the legacy file store. Keep the SQLite default
  (sqlite:///<BASE_DIR>/mlflow.db) and install the FULL mlflow package, not
  mlflow-skinny, because the SQLite backend needs alembic.
- Never point SQLite at a Cloud or Drive mount while training. Log locally, then
  run ../../scripts/11_sync_tracking_to_drive.py once at the end.
- The course minimum is 50 test questions (40 answerable, 10 unanswerable); more
  is allowed. Every run must DECLARE its set (S50 or S100). Never let the
  notebook pick implicitly.
- Precision@5 has a hard ceiling on this data: 0.2100 on S50 and 0.2050 on S100,
  because most questions have exactly one gold chunk. Always report P@5 divided
  by ceiling next to the raw value. Raw P@5 alone is misleading.
- Adapter weights (.safetensors, 81 to 133 MB each) are deliberately NOT in git
  because of GitHub's 100 MB per-file cap. Keep it that way; publish to the Hub
  if lineage matters.
- Do not run final paper numbers until Task 2 (evaluator correctness) is done.

Start with Task 1: a 2-step smoke training run that proves experiment tracking
works on the GPU box (MAX_STEPS=2, ADAPTER_TAG="_smoke"), then revert both. Its
acceptance criteria are the four checkboxes in TASKS.md.

Before you finish, report: which tasks you completed, what you verified, what you
could not verify and why, and any decision that needs a human.
```
