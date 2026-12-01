# Running Without Colab

Colab was unavailable at handoff time. These notebooks are upload-first and take their root from an environment variable, so they are not Colab-specific.

## The knob that makes relocation easy

Cell 2 of every notebook resolves its root in this order:

```text
1. AI3_BASE_DIR environment variable        <- use this on any other platform
2. /content/drive/MyDrive/AI_3_BotoGuard    <- Drive mode
3. /content/AI_3_BotoGuard                  <- local upload mode (default)
```

So on any machine, set it once:

```text
Linux / cloud :  export AI3_BASE_DIR=/workspace/ai3
Windows       :  set AI3_BASE_DIR=D:\ai3
```

and the notebook reads and writes everything under that folder.

## Expected layout under AI3_BASE_DIR

```text
AI3_BASE_DIR/
  ../../data/index/     bge_m3_embeddings.npy, bm25_tokens.json, chunks_index.jsonl, index_manifest.json
  ../../data/eval/      test_50_questions.jsonl, test_100_questions.jsonl, frozen_top5_cache*.jsonl
  ../../data/sft/qwen35/  train.jsonl, val.jsonl        (and .../gemma4/)
  ../../adapters/       trained LoRA adapters
  ai3_tracking.py the tracking module
  mlflow.db, mlartifacts/, manifests/             <- created by the notebooks
```

## Option A — Kaggle Notebooks (closest free replacement)

Free GPU (T4 x2 or P100), about 30 hours per week, Jupyter so the files run with little change.

1. Create a Kaggle Notebook and attach the upload folders as a Kaggle Dataset, or upload the files.
2. Install the full mlflow package plus whatever Cell 1 of the notebook installs.
3. Set AI3_BASE_DIR to a writable path such as /kaggle/working/ai3 and copy the data there.
4. Any google.colab import is already guarded by try/except, and the upload dialog is skipped when files are present.

The Kaggle GPU is a T4, so keep QUANT_MODE at 8bit.

## Option B — a rented GPU (RunPod, Vast, Lambda, Lightning)

Fastest route if you need an L4 or A100 for the 16-bit vs 8-bit comparison. Upload the repo, install the Cell 1 packages, set AI3_BASE_DIR, run. Billing is hourly, so do Task 1 first to prove the box works.

## Option C — local GPU

Needs roughly 12 GB VRAM for 8-bit 4B inference. Install torch, transformers, peft, trl, bitsandbytes, datasets, accelerate, faiss-cpu, rank-bm25, mlflow. bitsandbytes on Windows works but takes longer to set up than Linux.

## Option D — wait for Colab

Nothing here is time-critical; the pipeline is stable. Re-run Task 1 as soon as Colab returns.

## What is NOT in this Drive folder

| Missing | Size | How to regenerate |
|---|---|---|
| Base model weights | ~21 GB | python ../../scripts/download_models.py (Qwen3.5-4B, gemma-4-E4B-it, bge-m3, bge-reranker-v2-m3) |
| Hybrid index binaries | ~4 MB | **Already shipped**: they are inside ../../colab_upload/bundles/03_qwen35_rag_upload.zip and 04_gemma4_rag_upload.zip (bge_m3_embeddings.npy, bm25_tokens.json, chunks_index.jsonl). Those two zips are the only copy of the index outside Group 6's machines — do not delete them. To rebuild instead: python ../../scripts/06_build_hybrid_index.py |
| v2 adapter weights | ~215 MB | re-train with notebooks 01 and 02, or ask Group 6. The **v1** weights are in this Drive folder (../../adapters/ and inside the runner bundles) |

Everything else on the corpus side — extracted Markdown and JSON, the SFT master set, all metric records, the source PDFs — is tracked in git, so a clone reproduces it with no downloads.

## Third-party keys

| Key | Needed for | Where |
|---|---|---|
| GEMINI_API_KEY or OPENAI_API_KEY | RAGAS and LLM-as-judge (Task 4) | environment variable or notebook secret, never inline |
| HF_TOKEN | publishing adapters to the Hub (optional) | same |

Neither is needed for Tasks 1 to 3.
