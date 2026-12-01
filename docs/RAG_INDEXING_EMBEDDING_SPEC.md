# RAG Indexing, Chunking, Embedding & Quantization Specification

**Project:** Philippine Voting Process Helper NLP (`Botobot / Group 6`)  
**Scope:** 1987 Philippine Constitution + COMELEC Resolutions No. 11076 & No. 11086 (12 May 2025 NLBPE)  
**Target Models & Runtime:** Qwen 3.5 4B & Gemma 4 4B on **Google Colab** (`NVIDIA L4 24 GB` primary / `T4 16 GB` smaller fallback; training GPUs may vary)  
**Evaluation Standard:** Mapúa University AI3 Machine Project (`Top-K = 5`, 50 unseen queries: 40 answerable / 10 unanswerable, RAGAS, LLM-as-a-Judge 1–5 rubric, ≥20% human validation)

---

## 0. Priority 0 (Pre-Indexing Blocker): Missing Section Headers & Source-Scan Remediation — **RESOLVED (Headers 100% Recovered)**

> [!NOTE]
> **Status Update (GPU-Remediated on RTX 5070):** Full GPU-accelerated `lang=["en"], model_size="medium"` re-OCR (`onnxruntime-gpu==1.32.0` + CUDA 13) via `scripts/01b_remediate_ocr_pages.py` recovered **100% of missing section headers** (`comres_11086`: **42/42** sections including `SECTION 7` & `SECTION 40`; `comres_11076`: **103/103** sections including `SEC. 15` *Qualifications of Watchers*), reduced `garbled_lines_stripped` to **0 across all 3 files** (recovering previously lost clauses like `SECTION 36` and `SEC. 34` tape-wrapping), and achieved **0 mixed-case typos, 0 glued words, 0 punctuation spacing errors, and 0 stray non-ASCII symbols**.

### 0.1 Verified Post-Remediation Status (`data/processed/cleaned/verification_report.md`)

| Source Document | Section Continuity | Residual Scan Artifacts | Root Cause / Status |
|---|---|---|---|
| `comres_11086_2024_cleaned.md` | **42/42 sections** (`missing_section_headers = []`; `SECTION 7` & `SECTION 40` recovered) | **0** stripped lines, **0** typos/non-ASCII, **2** minor scan flags | GPU-remediated 12 pages in 59.6s via `01b_remediate_ocr_pages.py` |
| `comres_11076_2024_cleaned.md` | **103/103 sections** (`missing_section_headers = []`; `SEC. 15` *Watchers* recovered) | **0** stripped lines, **0** typos/non-ASCII, **21** minor flags | GPU-remediated 46 pages in 51.6s via `01b_remediate_ocr_pages.py` |
| `Philippines_1987-en_cleaned.md` | **18 Articles, 305 Sections, Preamble** (`0` missing) | **0** errors | Native Chromium/Skia vector PDF (`PyMuPDF` cropped) |

### 0.2 Automated Remediation Protocol (No Manual Typing)

1. **Targeted GPU Re-OCR on Damaged Pages Only:**
   - Run `Docling` (`RapidOcrOptions(force_full_page_ocr=True, lang=["en"], model_size="medium")`) with CUDA-enabled PyTorch / `onnxruntime-gpu` (on either Colab L4/T4 or local GPU) **strictly on the flagged pages** (`12` unique pages in `comres_11086_2024.pdf`, `41` unique pages in `comres_11076_2024.pdf`), or apply a Vision-Language Model (VLM) OCR pass on cropped line regions for `comres_11086` p. 7 (`SECTION 7`) and `comres_11076` p. 11 (`SEC. 15`).
2. **Continuity Gate Before Indexing:**
   - Re-run `scripts/02_clean_and_chunk.py` and `scripts/05_verify_cleaned.py`.
   - **Hard Pass Criteria:** `missing_section_headers = []` for both `comres_11086` (`1..42`) and `comres_11076` (`1..103`), and `garbled_lines_stripped` / `Remaining Garbled Segments` reduced to near zero on substantive legal clauses.

---

## 1. Next Step Architecture: Chunking Refinements, Embedding & Hybrid Indexing

### 1.1 Observed Corpus Chunk Statistics (`data/processed/rag_chunks.jsonl` — Refined)

- **Total chunks:** `551` (`Philippines_1987-en.pdf`: `308`, `comres_11076_2024.pdf`: `183`, `comres_11086_2024.pdf`: `60`; `40` table chunks, `9` footnote chunks).
- **Character length distribution (after Section 1.2 refinements):** `min = 42`, `p50 = 477`, `p90 = 2,094`, `p95 = 2,195`, `max = 3,015` chars (down from `max = 10,871` chars!).
- **Oversized chunks reduced:** Chunks `> 2,800` chars dropped from `27` → **`4`** (`comres11076_ANNEX_I_part4`: `3,015`, `ANNEX_F_1_part2`: `3,007`, `ANNEX_H_part4`: `2,931`, `ANNEX_H_part5`: `2,842`).
- **Orphan chunks merged:** All `13` standalone `Article Intro` headers (`20–95` chars) were merged into their first child section; only `1` trailing 42-char annex line remains `< 80` chars.

### 1.2 Pre-Indexing Chunking Refinements — **COMPLETED**

1. **Sub-Split Oversized Table Chunks (> 2,200 chars) — Done:**
   - Implemented `split_oversized_table_block()` in `scripts/02_clean_and_chunk.py` to split large Annex supply tables (`ANNEX C`, `E`, `G`, `H`, `I`) and `SECTION 11` tables along merged category banners (`ELECTION FORMS`, `ENVELOPES`, `OTHER FORMS`, `SUPPLIES`) or row groups while repeating the exact Markdown header + separator row and regenerating per-chunk `Table Summary:` blocks.
2. **Merge Ultra-Short Orphan Chunks — Done:**
   - Prepended all `13` standalone `ARTICLE I–XIII` headers directly to their first child section (`SEC. 1`, `SEC. 2`, `SEC. 14`, etc.).
3. **Preserve Dual Table Representation — Done:**
   - Every table chunk retains both the intact Markdown table (with repeated headers) and its row-serialized `Table Summary:` (`Header: Value; ...`).

### 1.3 Embedding Model Selection

Standard 512-token embedding models (e.g., `all-MiniLM-L6-v2`, `bge-base-en-v1.5`) will **silently truncate** chunks larger than ~2,000 chars (affecting 55 chunks in the current corpus) and underperform on Filipino/Taglish (`en-tl`) queries.

| Candidate Embedding Model | Context Window | Multilingual / Taglish | Hybrid (Dense + Sparse) | Recommendation |
|---|---:|---|---|---|
| **`BAAI/bge-m3`** | **8,192 tokens** | Strong (100+ langs) | **Native Dense + Sparse + Multi-vector** | **Primary Choice** — handles Annex tables without truncation and supports Taglish + exact codes |
| `Qwen/Qwen3-Embedding-0.6B` | 32,768 tokens | Strong | Dense only (pair with BM25) | **Strong Alternative** — lightweight, aligns with Qwen 3.5 ecosystem |
| `intfloat/multilingual-e5-large` | 512 tokens | Good | Dense only | **Fallback Only** — requires strict sub-chunking (`≤ 1,500` chars) to avoid truncation |

### 1.4 Hybrid Vector Index & Retrieval Pipeline (`Top-K = 5`) — **BUILT & VERIFIED (`data/index/`)**

> [!NOTE]
> **Status Update:** Built portable Hybrid Dense (`BAAI/bge-m3`, `1024`-d CLS-pooled L2-normalized `bge_m3_embeddings.npy`, `max_length=1024`) + Lexical (`BM25Okapi` via `bm25_tokens.json`, preserving hyphenated legal/form codes like `pdl-spp` and `a18-b`) index over all **551/551** chunks via `scripts/06_build_hybrid_index.py`. All 5 smoke-test queries passed **5/5** at Top-5 (`SEC. 15` Watchers #1, `CEF No. A35` #1/#2, `SECTION 11` airtime #1, Taglish `Gawad ng Kapahintulutan` #1/#2, `Article V Sec. 1` Suffrage #1). All 4 project models (`bge-m3`, `bge-reranker-v2-m3`, `Qwen3.5-4B`, `gemma-4-E4B-it`; `27.90 GB`) are downloaded in `models/`. See [`docs/NOTEBOOKS_TRAINER_RUNNER_SPEC.md`](NOTEBOOKS_TRAINER_RUNNER_SPEC.md) for the Colab Trainer & Runner notebook blueprint.

1. **Vector Store:** Portable `bge_m3_embeddings.npy` (`[551, 1024]`, float32 L2-normalized) loaded directly into `faiss.IndexFlatIP(1024)` (cosine similarity) in Colab, paired with `rank_bm25.BM25Okapi` from `bm25_tokens.json` and aligned metadata in `chunks_index.jsonl`.
2. **Hybrid Fusion:** Combine Dense Cosine Similarity + Lexical **BM25** using **Reciprocal Rank Fusion (RRF, `k=60`)**. BM25 is essential for exact legal identifiers (`SEC. 13`, `RA 9006`, `CEF No. A35`, `PDL-SPP`, `C-SPP`, `₱3.00`).
3. **Two-Stage Reranking (Optional Ablation):** Retrieve `Top-20` via Hybrid RRF → rerank with `BAAI/bge-reranker-v2-m3` → pass **`Top-5`** chunks to the generator (satisfying the required `Retrieval Top-K = 5`).
4. **Metadata Filtering:** Support optional pre-filtering on `effective_scope`, `source_file`, `language` (`en` / `en-tl`), and `relevance_tier`.

---

## 2. Areas Requiring References & Further Research (IEEE Paper Alignment)

To support the IEEE paper's **Related Works**, **Methodology**, and **Discussion** sections, gather peer-reviewed references and empirical benchmarks in these six areas:

1. **Hierarchical Legal & Structure-Aware Chunking vs. Fixed-Window Chunking:**
   - References showing that splitting statutes/regulations by `Article → Section → Clause` preserves legal preconditions and outperforms fixed 512-token sliding windows on `Context Recall` and `Faithfulness`.
2. **Hybrid Dense + Sparse Retrieval (BM25 + RRF) for Regulatory/Code-Switched Text:**
   - Literature on RRF and learned sparse retrieval (`BGE-M3` / `SPLADE`) for exact alphanumeric codes (`CEF No. A14`, `RA 9006`) where pure dense embeddings suffer from vocabulary dilution.
3. **Cross-Lingual & Code-Switched (Tagalog / Taglish) Retrieval Degradation:**
   - Studies on multilingual embedding asymmetry for Philippine languages (Tagalog/Filipino + English legal code-switching) and query-translation vs. native multilingual embeddings.
4. **Post-Training Quantization & Long-Context / KV-Cache Degradation:**
   - Research on 16-bit (`FP16`/`BF16`) vs. 8-bit (`W8A16`/`FP8`/`Q8_0`) vs. 4-bit (`AWQ`/`GPTQ`/`NF4`) effects on *"lost-in-the-middle"* retrieval sensitivity, numerical/citation hallucination, and KV-cache precision in 4B-parameter SLMs.
5. **RAGAS & LLM-as-a-Judge Evaluation Methodology:**
   - Original `RAGAS` framework paper (reference-free/reference-based `Faithfulness`, `Context Precision`, `Context Recall`, `Answer Relevancy`, `Answer Correctness`), LLM-as-a-Judge position/verbosity bias mitigation, and inter-annotator agreement metrics (Cohen's κ / weighted κ) for the mandatory **≥ 20% human validation** subset.
6. **Primary Legal & Regulatory Citations:**
   - The 1987 Constitution of the Republic of the Philippines; Republic Act No. 8436 as amended by RA 9369 (Automated Election System); Republic Act No. 9006 (Fair Election Act); COMELEC Resolution No. 11076 (promulgated Oct 30, 2024); COMELEC Resolution No. 11086 (promulgated Dec 9, 2024).

---

## 3. Model Feature Pruning Recommendations (Qwen 3.5 4B & Gemma 4 4B)

Both models are 4B-parameter instruction-tuned models deployed on **Google Colab (`T4 16 GB` / `L4 24 GB`, with variable training GPUs)** for **grounded legal RAG** (where `Average Response Latency`, `Faithfulness`, and `Correct Abstention Rate` are graded). Turning off unnecessary modalities and reasoning overhead recovers VRAM for co-hosted embeddings/reranker + Top-5 context (critical on 16 GB T4) and cuts latency significantly.

> [!NOTE]
> **Colab GPU Compatibility Auto-Guard (`T4 sm_75` vs. `L4 sm_89`):** Detect `torch.cuda.get_device_capability(0)` at startup. On **T4 (`sm_75`)**, disable `BF16`, `FP8`, and `FlashAttention-2` (use `FP16` + PyTorch `SDPA`). On **L4 (`sm_89`)** or newer, enable `BF16` and `FlashAttention-2` / `SDPA`.

### 3.1 Qwen 3.5 4B — Features to Turn OFF

| Feature | Recommended Setting | Why Turn It Off for Legal RAG |
|---|---|---|
| **Thinking / Chain-of-Thought Mode** | **`enable_thinking=False`** (emit empty `<think>\n\n</think>`) | Internal `<think>` tokens inflate `Average Response Latency` (2×–5×) and consume output token budget without improving grounded extraction from Top-5 chunks; our SFT export (`data/sft/qwen35/`) is already aligned to `enable_thinking=False`. |
| **Tool / Function-Calling Schemas** | **Disabled** (omit `tools` in chat template) | Saves 300–600 prompt tokens per call and eliminates spurious tool-call JSON emissions during abstention/citation tasks. |
| **Stochastic Sampling** | **`temperature=0.0`, `do_sample=False`, `top_p=1.0`** | Prevents creative paraphrasing of legal deadlines, peso amounts (`₱3.00`, `₱5.00`), and section numbers (`SEC. 13`). |
| **Sub-8-bit KV Cache Quantization** | **Keep KV cache at `FP16` (or `Q8_0` max)** | Aggressive 4-bit KV cache degrades attention over multi-chunk Top-5 prompts and Annex tables. |

### 3.2 Gemma 4 4B — Features to Turn OFF

| Feature | Recommended Setting | Why Turn It Off for Legal RAG |
|---|---|---|
| **Vision / Multimodal Encoder & Projector** | **Disabled / Unloaded (text-only inference)** | Gemma 4 includes multimodal components; unloading or skipping the vision tower frees ~0.8–1.2 GB VRAM for longer Top-5 context and prevents image-token overhead. |
| **Thought-Channel Generation** | **Disabled / Stripped (`<\|thought>` omitted)** | Same latency and token-budget benefit as Qwen 3.5; our SFT export (`data/sft/gemma4/`) already uses clean `<\|turn>model` without thought channels. |
| **Audio / Tool-Use Special Tokens** | **Disabled** | Unused in text RAG; avoids prompt bloat and formatting drift. |
| **Stochastic Sampling** | **`temperature=0.0`, `do_sample=False`** | Enforces deterministic citation grounding and consistent `Correct Abstention Rate`. |

---

## 4. Controlled Quantization Experimental Setup (16-bit vs. 8-bit Context Degradation Study)

### 4.1 Hardware Memory Budget (`Google Colab L4 24 GB / T4 16 GB; Variable Training GPUs`)

At `Top-K = 5`, five retrieved legal/table chunks (~3,500–5,500 tokens total) share GPU memory with the embedding model (`bge-m3` ~2.14 GB), optional reranker (`bge-reranker-v2-m3` ~2.14 GB), KV cache, and activations. Verified from local safetensors weights (`models/Qwen3.5-4B` = **8.70 GB** `BF16`; `models/gemma-4-E4B-it` = **14.92 GB** `BF16` due to Per-Layer Embeddings + vision/audio towers):

| Precision Tier | Verified Weight VRAM (`Qwen3.5-4B` / `Gemma4-E4B`) | Headroom on **Colab T4 (16 GB)** | Headroom on **Colab L4 (24 GB)** | Expected Colab Behavior |
|---|---:|---:|---:|---|
| **16-bit (`BF16` on L4 / `FP16` on T4)** — *Reference Baseline* | **~8.7 GB** / **~14.9 GB** | **~7.3 GB** (Qwen) / **OOM** (Gemma 4) | **~15.3 GB** (Qwen) / **~9.1 GB** (Gemma 4) | **L4 24 GB required** for clean 16-bit pairing of both models (unload retriever before generation for Gemma 4 16-bit). On T4 16 GB, only Qwen 3.5 fits in 16-bit. |
| **8-bit (`W8A16` / `LLM.int8()` / `Q8_0`; `FP8` on L4 only)** — *Primary Target* | **~6.0 GB** / **~10.7 GB** *(measured T4 load)* | **~8.5 GB** / **~3.9 GB** *(3-epoch LoRA peak: `8.8 GB` / `13.6 GB`)* | **~18.0 GB** / **~13.3 GB** | **TRAINED & VERIFIED on Colab T4 (`14.56 GB`):** Both 3-epoch 8-bit LoRA adapters saved (`Qwen3.5-4B` `val_loss=0.4987`, `88.84%` acc; `Gemma4-E4B` `val_loss=0.5422`, `88.35%` acc); see [`NOTEBOOKS_TRAINER_RUNNER_SPEC.md`](NOTEBOOKS_TRAINER_RUNNER_SPEC.md). |
| **4-bit (`NF4` QLoRA / `AWQ` / `Q4_K_M`)** — *Training & Negative Control* | **~2.8 GB** / **~4.8 GB** | ~13.2 GB / ~11.2 GB | ~21.2 GB / ~19.2 GB | Standard for Colab LoRA fine-tuning (`NF4` QLoRA) and optional ablation to test numerical/citation drift on dense Annex tables. |

### 4.2 Fixed Experimental Controls (Isolating Quantization Effects & Variable GPUs)

To ensure any difference between **16-bit** and **8-bit** is caused strictly by quantization (not retrieval variance or Colab GPU SKU drift):
1. **Frozen Retrieval Snapshot (Canonical `L4` Cache):** Hybrid Retrieval (`Top-K = 5`, `candidate_k=20`, `bge-reranker-v2-m3` `max_length=1024`) is cached once in `data/eval/frozen_top5_cache.jsonl` (**verified `Recall@5 = 1.0000`, `Precision@5 = 0.2100`** — 100% of the theoretical ceiling across the 40 answerable queries) so 16-bit and 8-bit receive **byte-identical prompts**.
2. **Same-GPU-SKU Pairing & Warmup Rule:** Log `torch.cuda.get_device_name(0)`, compute capability, dtype, and attention backend on every run; execute 1 dummy CUDA warmup call before timing; report both **all-50** and **40-answerable-only** latency (`retrieval_latency_s + generation_latency_s`). **Never compare `Average Response Latency` across different GPU SKUs.**
3. **Identical Prompt, Anti-Loop Decoding & Transparent Evaluation:** Use the standardized concise citation-enforced system prompt, `enable_thinking=False` / no thought channel, `do_sample=False`, `repetition_penalty=1.08`, `max_new_tokens=320`, `seed=42`. Evaluate RAGAS (5 metrics) and LLM-as-a-Judge strictly on the **40 answerable** questions (preventing `ABSTAIN:` contamination), report both **System CAR** (reranker gate `max_rerank < -2.0` + model) and **Model-Only CAR** on the **10 unanswerable** questions, and expose **full per-question metrics alongside every test question** in both the Runners and `05_Evaluate_RAGAS_and_Judge.ipynb`.
4. **50 Unseen Test Questions (Course Standard):**
   - **40 Answerable Questions** stratified across:
     - COMELEC Res. 11076 Main Body (10 questions: EB duties, FTS, honoraria, watchers, PPP/PDL/IP rules)
     - COMELEC Res. 11076 Annex B Procedures & Annex C–I Tables/Forms (10 questions: multi-row lookup, quantities, form codes)
     - COMELEC Res. 11086 Fair Election Act IRR (8 questions: campaign period, spending limits, airtime/print caps, Right to Reply, footnotes)
     - 1987 Philippine Constitution (6 questions: suffrage, COMELEC powers, bill of rights)
     - Filipino / Taglish queries (6 questions: mixed code-switched & Annex D queries)
   - **10 Unanswerable Questions** (temporal traps like 2028 Presidential / 2026 Barangay-SK dates, foreign election rules, and unstated barangay-level specifics) to measure `Correct Abstention Rate`.

### 4.3 Context-Degradation Stress Tests (16-bit vs. 8-bit)

1. **Long-Context Rank-Position Ablation ("Lost in the Middle"):**
   - Evaluate `Answer Correctness` and `Faithfulness` grouped by whether the gold chunk sits at **Rank 1**, **Rank 3**, or **Rank 5** inside a ~4,000-token Top-5 prompt.
2. **Numerical & Citation Fidelity Audit:**
   - Programmatically verify exact preservation of numbers, peso amounts (`₱3.00`, `₱5.00`), percentages (`50%`, `40%`, `10%`), deadlines (`36 hours`, `24 hours`, `5 days`), and form codes (`CEF No. A14`, `A16`, `A35`) in 8-bit vs. 16-bit outputs.
3. **KV-Cache Precision Check:**
   - Compare **8-bit weights + `FP16` KV cache** vs. **8-bit weights + `Q8_0` KV cache** to confirm KV-cache quantization does not degrade attention over long Annex tables.

### 4.4 Evaluation Scorecard & Acceptance Criteria

Every configuration (`Qwen 3.5 4B @ 16-bit`, `Qwen 3.5 4B @ 8-bit`, `Gemma 4 4B @ 16-bit`, `Gemma 4 4B @ 8-bit`) will be reported against the full **AI3 Required Metrics**:

| Metric Category | Metric | Target / Acceptance Criterion for 8-bit vs. 16-bit |
|---|---|---|
| **Retrieval Performance** | `Precision@5`, `Recall@5` | Shared frozen Top-5 baseline (target `Recall@5 ≥ 0.85`) |
| **RAGAS Evaluation** | `Context Precision`, `Context Recall` | Shared retrieval baseline |
| **RAGAS Evaluation** | `Faithfulness`, `Answer Relevancy`, `Answer Correctness` | **8-bit delta ≤ 0.02 (2%)** vs. 16-bit baseline |
| **LLM-as-a-Judge** | `Completeness`, `Clarity and Coherence` (1–5 rubric) | **8-bit mean delta ≤ 0.15 pts** vs. 16-bit; **≥ 20% (≥ 10 questions)** human-validated |
| **Hallucination Handling** | `Correct Abstention Rate` (10 unanswerable) | **≥ 90% (≥ 9/10)** and no regression vs. 16-bit |
| **Computational Efficiency** | `Average Response Latency` (s/query), Peak VRAM (MiB) | **8-bit fits co-hosted RAG in ≤ 11 GB VRAM (safe on T4 16 GB & L4 24 GB)** with lower/equal latency vs. 16-bit on the **same GPU SKU** |

---

## 5. Edge Cases & Possible Issues

| Area | Edge Case / Possible Issue | Impact | Mitigation |
|---|---|---|---|
| **OCR & Source Scan** | Missing `SEC. 15` (11076 p. 11) and `SECTION 7` (11086 p. 7) + 33 scan-damaged lines | Queries on watcher qualifications or `SECTION 7` fail `Recall@5` | **RESOLVED:** GPU re-OCR (`01b_remediate_ocr_pages.py`) recovered `42/42` & `103/103` headers with `0` stripped lines |
| **Landscape Tables** | `Annex F-1` (p. 85) & `Annex F-2` (p. 86) have rotated multi-level merged headers (`M/F`, `PDL-SPP`) | Table cell order can confuse naive row queries | Verify/clean Annex F-1/F-2 Markdown headers or preserve HTML `colspan`/`rowspan` summary |
| **Oversized Table Chunks** | `Annex H` (`10,871` chars) & `Sec. 11` (`8,581` chars) exceed 512-token embedders & inflate KV cache | Embedding truncation; Top-5 prompt overflow | **RESOLVED:** Sub-split tables by `[Category: ...]` banner (`max=3,015`, `p95=2,195` chars) + `bge-m3` (`8,192` ctx) |
| **Cross-Section References** | `SEC. 51` & `SEC. 68` state *"same honoraria as Section 13(a)"* without repeating peso amounts | Top-5 retrieval may miss `SEC. 13(a)` if query asks about SEB-PDL honoraria | Add cross-reference metadata links or query expansion (`honoraria -> Section 13`) |
| **Bilingual & Acronyms** | Taglish queries (*"Gawad ng Kapahintulutan"*) and dense acronyms (`EB`, `DESO`, `PDL-SPP`, `C-SPP`, `E-SPP`, `AVC`) | Dense embedders miss exact acronyms; English-only embedders miss Tagalog | Hybrid **Dense + BM25 (RRF)** + `bge-m3` multilingual embeddings |
| **Temporal & Scope Traps** | Queries about **2026 Barangay/SK** or **2028 Presidential** elections using 2025 keywords | Model answers with 2025 dates instead of abstaining | Include `effective_scope` in prompt + evaluate 10 unanswerable traps (`Correct Abstention Rate`) |
| **T4 (`sm_75`) vs. L4 (`sm_89`) Kernels** | `BF16`, `FP8`, `FlashAttention-2`, `FP16` `GradScaler` on `bf16` LoRA, and `Gemma4AudioModel` SDPA fail on T4 | Runtime crashes or OOM on Colab T4 | **RESOLVED & VERIFIED (`transformers 5.24.1`):** Auto-detect `sm_75` vs `sm_89`; cast trainable LoRA to `fp32`; pass `attn_implementation=None` for Gemma 4; bypass Per-Layer Embedding `fp32` upcast and target `language_model` regex |
| **Variable Colab GPUs & Disconnects** | Training/eval sessions land on different GPU SKUs or hit ephemeral disk reset | Invalid cross-GPU latency comparisons; lost vector index/checkpoints | Enforce same-GPU-SKU pairing for latency tables; persist vector DB, frozen Top-5 cache, and LoRA/eval artifacts to Google Drive |
| **Judge Self-Preference Bias** | Using Qwen or Gemma to judge its own outputs | Inflated `Completeness` / `Clarity` scores | Use an independent judge model/API + mandatory **≥ 20% human validation** |
