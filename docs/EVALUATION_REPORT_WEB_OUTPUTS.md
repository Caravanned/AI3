# Web Outputs Comparison & Diagnostic Evaluation Report

**Project:** Mapúa University AI3 Machine Project — Philippine Voting Process Helper NLP (`Botobot / Group 6`)  
**Audited Directory:** [`Web Outputs/`](../Web%20Outputs)  
**Benchmark Set:** [`data/eval/test_50_questions.jsonl`](../data/eval/test_50_questions.jsonl) (`40` answerable + `10` unanswerable, English & Tagalog/Taglish)  
**Evaluated Configuration:** `Qwen/Qwen3.5-4B` (`8-bit LLM.int8()` + 3-epoch LoRA `qwen35_4b_lora_8bit` + `BAAI/bge-m3` / `BM25Okapi` / `BAAI/bge-reranker-v2-m3`) on **Colab `NVIDIA L4` (`22.03 GB`, `BF16` compute)**

---

## 1. File Inventory & Parity Check (`Web Outputs/`)

| File in `Web Outputs/` | Size | Audit Finding |
|---|---:|---|
| `03_Run_Qwen35_4B_RAG.ipynb` | `502 KB` | Complete Colab Web execution on `NVIDIA L4` (`22.03 GB`); all 10 code cells succeeded cleanly (`0` errors). |
| `qwen35_8bit_preds.jsonl` | `419.7 KB` | **50/50** batch predictions (`Qwen/Qwen3.5-4B`, `8bit`, `USE_LORA=True`, `NVIDIA L4`). |
| `qwen35_8bit_preds(1).jsonl` | `419.7 KB` | **Byte-identical duplicate** of `qwen35_8bit_preds.jsonl` (identical SHA-256; safe to remove). |
| `frozen_top5_cache.jsonl` | `540.3 KB` | Generated on Colab `L4` (`candidate_k=20`, `max_length=1024`). **Outperforms** the local CPU cache (`candidate_k=12`, `max_length=512`) — achieves **`100.0%` `Recall@5`** (see Section 2). |
| `bge_m3_embeddings.npy`, `bm25_tokens.json`, `index_manifest.json`, `test_50_questions.jsonl` | — | Input index & eval files echoed from the Colab Web session. |

> [!NOTE]
> `Web Outputs/` currently contains only **1 of the 4** planned model/precision configurations (`Qwen 3.5 4B @ 8-bit`). `Qwen 3.5 4B @ 16-bit`, `Gemma 4 E4B @ 8-bit`, and `Gemma 4 E4B @ 16-bit` have not been run yet.

---

## 2. Retrieval Comparison: Colab `L4` Cache vs. Local `CPU` Cache

Comparing [`Web Outputs/frozen_top5_cache.jsonl`](../Web%20Outputs/frozen_top5_cache.jsonl) against [`data/eval/frozen_top5_cache.jsonl`](../data/eval/frozen_top5_cache.jsonl) on the `40` unseen answerable questions (`Top-K = 5`):

| Retrieval Snapshot | Settings | `Precision@5` *(max = `0.2100`)* | `Recall@5` | `Hit@1` | `Hit@5` | `MRR@5` | Missed Queries |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 1 Only** (Hybrid RRF `k=60`) | `cand=12` | `0.1750` | `0.8250` (`82.5%`) | `65.0%` | `82.5%` | `0.7208` | `7` (`t05, t20, t23, t24, t28, t34, t39`) |
| **Local CPU Stage 2** (+ `bge-reranker-v2-m3`) | `cand=12, len=512` | `0.2050` | `0.9750` (`97.5%`) | **`82.5%`** | `97.5%` | **`0.8958`** | `1` (`t24`) |
| **Web Outputs `L4` Stage 2** (+ `bge-reranker-v2-m3`) | `cand=20, len=1024` | **`0.2100` (100% ceiling)** | **`1.0000` (`100.0%`)** | `80.0%` | **`100.0%`** | `0.8938` | **`0` (perfect!)** |

**Key Takeaway:** Increasing `candidate_k` from `12 → 20` and reranker `max_length` from `512 → 1024` on the Colab `L4` recovered `t24` (`comres11076_ARTICLE_VI_SEC_32`), lifting `Recall@5` to **`100.0%` (`40/40`)** and `Precision@5` to **`0.2100`** (the exact theoretical maximum since 38 queries have 1 gold chunk and 2 have 2 gold chunks). **Adopt `Web Outputs/frozen_top5_cache.jsonl` as the canonical shared cache for all 4 runs.**

---

## 2.2 SFT Training Score Comparison (`Qwen 3.5 4B` vs. `Gemma 4 E4B` — 3 Epochs, 8-Bit LoRA on `T4`)

| Metric | `Qwen/Qwen3.5-4B` (`8-bit`) | `google/gemma-4-E4B-it` (`8-bit`) | Winner |
|---|---:|---:|---|
| **Final Validation Loss (`eval_loss`)** | **`0.4987`** | `0.5422` | **Qwen 3.5 4B** (`-0.0435`) |
| **Final Val Token Accuracy** | **`88.84%`** | `88.35%` | **Qwen 3.5 4B** (`+0.49%`) |
| **Avg Training Loss** | **`0.6785`** | `0.7136` | **Qwen 3.5 4B** |
| **Training Time (3 epochs)** | `3,540.1s` (`59.0 min`) | **`2,556.3s` (`42.6 min`)** | **Gemma 4 E4B** (`28%` faster) |
| **Peak Training VRAM (`T4 14.56 GB`)** | **`9,023.5 MiB` (`8.8 GB`)** | `13,898.6 MiB` (`13.6 GB`) | **Qwen 3.5 4B** (`-4.8 GB`) |
| **Adapter Size** | **`81.04 MB`** | `133.14 MB` | **Qwen 3.5 4B** |
| **Thought-Channel Leaks** | `0 / 3` | `0 / 3` | Tie |

---

## 3. Generation Performance: `Qwen/Qwen3.5-4B` (`8-bit` + LoRA on `NVIDIA L4`)

### 3.1 Quantitative Scorecard

| Dimension | Metric | Observed Result | Target / Status |
|---|---|---:|---|
| **Answerable Fact Accuracy (`40` Qs)** | Exact `key_facts` match (all facts present) | **`37 / 40` (`92.5%`)** | Strong |
| **Answerable Fact Accuracy (`40` Qs)** | Micro `key_facts` recall | **`81 / 85` (`95.3%`)** | Strong |
| **Language Parity** | English (`en`) / Tagalog (`tl`) full match | `29/31 (93.5%)` / `8/9 (88.9%)` | Strong bilingual grounding |
| **Rank Sensitivity ("Lost in the Middle")** | Gold at `Rank 1` vs. `Rank 2–5` full match | `30/32 (93.8%)` vs. `7/8 (87.5%)` | Minimal rank degradation |
| **Citation & Formatting** | Legal citation rate (`SEC.`/`Article`/`Resolution`) | **`40 / 40` (`100.0%`)** | Meets grounding rule |
| **Citation & Formatting** | Inline `[1]`–`[5]` chunk markers | **`3 / 40` (`7.5%`)** | Needs improvement (SFT drift) |
| **Thought-Channel Hygiene** | `<think>` / `</think>` leakage | **`0 / 50` (`0.0%`)** | Clean |
| **Hallucination / Abstention (`10` Qs)** | `Correct Abstention Rate` (flagged / true semantic) | **`3 / 10` (`30.0%`)** / `4 / 10` (`40.0%`) | **Critical gap (target ≥ 90%)** |
| **Hallucination / Abstention (`40` Qs)** | `False Abstention Rate` | **`0 / 40` (`0.0%`)** | Clean |
| **Efficiency (`NVIDIA L4 22 GB`)** | `Average Response Latency` / `P95 Latency` | **`60.59s`** / **`132.09s`** (`3.68 tok/s`) | **Critical bottleneck** |
| **Efficiency (`NVIDIA L4 22 GB`)** | Peak VRAM (max / mean) | **`8,068.6 MiB`** / `7,817.5 MiB` | Very comfortable on L4 & T4 |
| **Generation Hygiene** | Hit `max_new_tokens=512` (truncation/loop) | `3 / 50` (`t18`, `t30`, `u05`) | Minor loop on noisy tables |

### 3.2 End-to-End 2×2 Model & Precision Comparison Matrix (`50` Unseen Questions on `NVIDIA L4 22 GB`)

| Metric (AI3 Standard) | `Qwen 3.5 4B` (`8-bit`) *(Done)* | `Qwen 3.5 4B` (`16-bit`) | `Gemma 4 E4B` (`8-bit`) | `Gemma 4 E4B` (`16-bit`) |
|---|---:|---:|---:|---:|
| **`Precision@5` / `Recall@5`** | `0.2100` / `1.0000` | *Pending run* | *Pending run* | *Pending run* |
| **Exact `key_facts` Match (`40` ans)** | **`37/40` (`92.5%`)** | *Pending run* | *Pending run* | *Pending run* |
| **Micro `key_facts` Recall** | **`81/85` (`95.3%`)** | *Pending run* | *Pending run* | *Pending run* |
| **English / Tagalog Full Match** | `93.5%` / `88.9%` | *Pending run* | *Pending run* | *Pending run* |
| **Legal Citation Coverage** | **`40/40` (`100.0%`)** | *Pending run* | *Pending run* | *Pending run* |
| **Inline `[1]`–`[5]` Citations** | `3/40` (`7.5%`) | *Pending run* | *Pending run* | *Pending run* |
| **`Correct Abstention Rate` (`10` unans)** | **`3/10` (`30.0%`)** *(40% semantic)* | *Pending run* | *Pending run* | *Pending run* |
| **`False Abstention Rate` (`40` ans)** | **`0/40` (`0.0%`)** | *Pending run* | *Pending run* | *Pending run* |
| **`Average Response Latency` (s)** | `60.59s` *(p95: `132.09s`)* | *Pending run* | *Pending run* | *Pending run* |
| **Max Peak VRAM (`MiB`)** | **`8,068.6 MiB`** | *Pending run* | *Pending run* | *Pending run* |
| **RAGAS (`5` metrics) & LLM-as-a-Judge** | *Pending eval notebook* | *Pending* | *Pending* | *Pending* |

### 3.3 Error Analysis (Exact Root Causes)

1. **Why `Correct Abstention Rate` Was Only `30%` (`3/10`):**
   - **Bug in Cell 6 Retrieval Gate ([07_generate_notebooks.py#L1008-L1019](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L1008-L1019)):** Cell 6 required `max_dense < 0.42 AND max_rerank < -2.0`. Because `bge-m3` cosine similarity on legal prose is **always `>= 0.43`** even on completely off-domain queries (e.g., `u09` passport renewal had `max_dense = 0.597`, `max_rerank = -5.34`; `u07` COMELEC hotline had `max_dense = 0.623`, `max_rerank = -5.94`), the retrieval gate **fired `0 / 10` times**!
   - **SFT Over-Compliance Bias:** Because `95%` of SFT training pairs taught the model to immediately output `**Citation:** ...` and quote retrieved text, when 5 weakly relevant chunks passed through to the LLM on unanswerable queries (`u03, u04, u05, u06, u08, u10`), the LoRA-tuned model tried to answer from unrelated chunks — and on `u03` even hallucinated a voter registration deadline (`"15 February 2025"`).
   - **Incomplete Abstention Detector ([07_generate_notebooks.py#L980-L989](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L980-L989)):** On `u07`, the model actually wrote *"the document does not specify a COMELEC hotline number"*, which is a true abstention, but `is_abstention()` missed the phrase `"does not specify"`.

2. **Why `Average Response Latency` Was `60.59s` (`3.68 tok/s`) on an `NVIDIA L4`:**
   - **Missing Qwen 3.5 Linear-Attention CUDA Kernels:** `Qwen3.5-4B` has 24 `GatedDeltaNet` (`linear_attention`) layers. Without `causal-conv1d` and `flash-linear-attention`, `transformers` falls back to slow reference PyTorch loops (`~5×–8×` slower decoding).
   - **Unmerged `8-bit` + LoRA Overhead ([07_generate_notebooks.py#L899-L906](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L899-L906)) + Verbose SFT Outputs ([07_generate_notebooks.py#L1026-L1032](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L1026-L1032)):** `LLM.int8()` dequantization + LoRA forward hooks combined with long verbatim outputs (`mean = 225` tokens, `3` queries hitting `max_new_tokens=512`) pushed mean latency to `60.59s`.

3. **The Only 3 Answerable Misses (`t30`, `t35`, `t37`):**
   - **`t30` (`ZERO_KF`, `512` tokens):** Entered a Markdown table repetition loop (`| | | |...`) triggered by empty cells in retrieved `ANNEX F-1` (`p. 85`) instead of answering from `SEC. 63`.
   - **`t35` (`PARTIAL_KF`):** Cited `Article VII Sec. 4` (Presidential term) instead of `Article IX-C Sec. 9` (90-day pre-election / 30-day post-election period).
   - **`t37` (`PARTIAL_KF`, `tl`):** Answered the 6-year Presidential term from `Article VII Sec. 4` but omitted the 40-year age requirement from `Article VII Sec. 2` (2-chunk synthesis).

---

## 4. Prioritized Improvements (High Impact, Low Effort)

### Improvement 1 — Fix the Reranker Abstention Gate & `is_abstention()` (Boosts CAR from `30%` → `80–100%`)

Threshold sweep on `Web Outputs/frozen_top5_cache.jsonl` (`max_rerank < threshold`, without requiring `max_dense < 0.42`):

| `min_rerank_logit` Threshold | Unanswerables Caught by Gate | Combined CAR *(Gate + Model `u01`)* | Answerables Blocked (`FAR`) | Blocked Answerable IDs |
|---:|---:|---:|---:|---|
| `-2.5` | `6 / 10` (`60%`) | `7 / 10` (`70%`) | `2 / 40` (`5.0%`) | `t20`, `t39` |
| **`-2.0` *(Recommended)*** | **`7 / 10` (`70%`)** | **`8 / 10` (`80%`)** | **`2 / 40` (`5.0%`)** | `t20` (`-2.59`), `t39` (`-6.12`) |
| `-1.5` | `9 / 10` (`90%`) | **`10 / 10` (`100%`)** | `4 / 40` (`10.0%`) | `t02, t20, t23, t39` |

- **Code Fix in Runners (`03` & `04`, Cell 6):**
  1. In [07_generate_notebooks.py#L1008-L1009](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L1008-L1009), when `rerank_vals` is present, gate directly on **`max_rerank < min_rerank_logit`** (default `-2.0`) instead of `max_dense < 0.42 and ...`.
  2. In [07_generate_notebooks.py#L980-L989](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L980-L989), expand `is_abstention()` markers to include `"does not specify"`, `"not specified in the provided"`, `"not mentioned in the provided"`, `"no information"`, and `"hindi nabanggit"`.
  3. In [07_generate_notebooks.py#L926-L932](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L926-L932), strengthen Rule 4 in `SYSTEM_PROMPT` to explicitly instruct: *"Before answering, check whether the Top-5 chunks directly answer the exact question. If the chunks only discuss a different topic or year, respond ONLY with the abstention sentence."*

### Improvement 2 — Eliminate Markdown Table Loops & Cut Latency (`60.59s` → `< 15–20s`)
- In [07_generate_notebooks.py#L1026-L1032](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L1026-L1032) (`gen_model.generate(...)`), add `repetition_penalty=1.08` and lower `max_new_tokens` from `512` to `320` ([07_generate_notebooks.py#L998](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L998)) to prevent `t30`/`u05` infinite `| | | |` table loops and reduce tail latency (`p95` from `132s`).
- In [07_generate_notebooks.py#L926-L932](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L926-L932) (`SYSTEM_PROMPT`), add a 1-line conciseness rule: *"Be concise (3–6 sentences or short bullets); do not copy entire raw tables unless asked."*
- Benchmark **`USE_LORA=False` vs. `USE_LORA=True`** and **`16-bit` (merged LoRA at [07_generate_notebooks.py#L902-L904](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L902-L904)) vs. `8-bit`** on the same `NVIDIA L4` — merged `16-bit` removes `LLM.int8()` + PEFT hook overhead and will run substantially faster; `Gemma 4 E4B` (pure `SDPA`, no `GatedDeltaNet` fallback) will also be much faster per token on L4!

### Improvement 3 — Clean Empty Table Rows in `ANNEX F-1` (`t30`)
- Strip empty placeholder Markdown rows (`| | | |`) from `ANNEX F-1` in `chunks_index.jsonl` (or prompt-time sanitization in `build_prompt` at [07_generate_notebooks.py#L566-L583](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L566-L583) and [07_generate_notebooks.py#L592-L609](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L592-L609)) so they cannot trigger table-token repetition loops.

### Improvement 4 — Standardize Inline `[1]`–`[5]` Citations
- In [07_generate_notebooks.py#L929](file:///c:/Users/null/Downloads/AI3/scripts/07_generate_notebooks.py#L929) (`SYSTEM_PROMPT` Rule 1), add a 1-line example (`Example: "...90 days before election day [1] (Res. 11086, SEC. 2)."`) so inline chunk markers rise from `7.5%` (`3/40`) to `> 90%`, improving RAGAS `Faithfulness` and human readability.

---

## 5. Recommended Next Steps (Execution Plan)

1. **Lock Canonical Frozen Cache:** Copy [`Web Outputs/frozen_top5_cache.jsonl`](../Web%20Outputs/frozen_top5_cache.jsonl) (`100%` `Recall@5`, `0.2100` `Precision@5`) over `data/eval/frozen_top5_cache.jsonl` and remove the duplicate `qwen35_8bit_preds(1).jsonl`.
2. **Apply the 3 Quick Runner Fixes** in [`scripts/07_generate_notebooks.py`](../scripts/07_generate_notebooks.py) (reranker-primary abstention gate, expanded `is_abstention()`, `repetition_penalty=1.08` + concise citation prompt), regenerate Notebooks `03` & `04`, and refresh `colab_upload/bundles/`.
3. **Run All 4 Paired Configurations on `NVIDIA L4` (`22 GB`)** for a clean, same-GPU-SKU 2×2 matrix:
   - `Qwen/Qwen3.5-4B` — **`16-bit`** (`BF16`, merged LoRA) vs. **`8-bit`** (`LLM.int8()`)
   - `google/gemma-4-E4B-it` — **`16-bit`** (`BF16`, merged LoRA, retriever offloaded) vs. **`8-bit`** (`LLM.int8()`)
4. **Build `notebooks/05_Evaluate_RAGAS_and_Judge.ipynb`:** Compute all required Mapúa AI3 metrics across all 4 `*_preds.jsonl` files (`Precision@5`, `Recall@5`, RAGAS 5 metrics, independent LLM-as-a-Judge `Completeness` & `Clarity and Coherence` 1–5 rubric, `Average Response Latency`, `Correct Abstention Rate`) and export the **≥ 20% (≥ 10 questions) human validation sheet** with Cohen's κ agreement for the IEEE paper.
