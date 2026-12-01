# Colab Notebook Specification: Qwen 3.5 4B & Gemma 4 E4B Trainers and RAG Runners

**Project:** Philippine Voting Process Helper NLP (`Botobot / Group 6`)  
**Reference Sample:** [`Sample/CustomChatbot_RAG_Mystral.ipynb`](../Sample/CustomChatbot_RAG_Mystral.ipynb)  
**Upstream Spec:** [`docs/RAG_INDEXING_EMBEDDING_SPEC.md`](RAG_INDEXING_EMBEDDING_SPEC.md)  
**Target Runtime:** Google Colab (`NVIDIA L4 24 GB` primary / `T4 16 GB` fallback; variable training GPUs)  
**Evaluation Standard:** Mapúa University AI3 Machine Project (`Top-K = 5`, 50 unseen queries: 40 answerable / 10 unanswerable, RAGAS, LLM-as-a-Judge 1–5 rubric, ≥ 20% human validation, `Average Response Latency`, `Correct Abstention Rate`)

---

## 1. Suite Architecture & Evolution from the Sample Notebook

The course sample notebook ([`CustomChatbot_RAG_Mystral.ipynb`](../Sample/CustomChatbot_RAG_Mystral.ipynb)) demonstrates an 8-cell single-file RAG prototype (`pypdf` → 900-char fixed chunks → `all-MiniLM-L6-v2` + `faiss.IndexFlatIP` → `Mistral-7B-Instruct-v0.2` → `ipywidgets` chat UI).

For Group 6's Philippine Voting Process Helper, we split the workflow into **five dedicated Google Colab notebooks** (two LoRA/QLoRA SFT **Trainers**, two Hybrid RAG **Runners**, and one **RAGAS + LLM-as-a-Judge Evaluator**) backed by our pre-verified corpus (`551` hierarchical chunks), pre-built Hybrid Index (`data/index/`), and pre-formatted SFT splits (`data/sft/`):

| Notebook File (Target) | Role | Base Model (`Hugging Face`) | Precision Modes | Primary Outputs |
|---|---|---|---|---|
| `notebooks/01_Train_Qwen35_4B_LoRA.ipynb` | **Trainer** | `Qwen/Qwen3.5-4B` (`8.70 GB`) | `8-bit` / `4-bit` / `16-bit` | LoRA adapter zip + live step progress + `train_val_curves.png` + `train_metrics.json` |
| `notebooks/02_Train_Gemma4_E4B_LoRA.ipynb` | **Trainer** | `google/gemma-4-E4B-it` (`14.92 GB`) | `8-bit` / `4-bit` / `16-bit` | LoRA adapter zip + live step progress + `train_val_curves.png` + `train_metrics.json` |
| `notebooks/03_Run_Qwen35_4B_RAG.ipynb` | **Runner** | `Qwen/Qwen3.5-4B` (+ optional LoRA) | `16-bit` (`BF16`/`FP16`) vs. `8-bit` (`LLM.int8()`) | Interactive `ipywidgets` UI + 50-Q live log + per-question metrics table + `*_preds.jsonl` |
| `notebooks/04_Run_Gemma4_E4B_RAG.ipynb` | **Runner** | `google/gemma-4-E4B-it` (+ optional LoRA) | `16-bit` (`BF16` on L4) vs. `8-bit` (`LLM.int8()`) | Interactive `ipywidgets` UI + 50-Q live log + per-question metrics table + `*_preds.jsonl` |
| `notebooks/05_Evaluate_RAGAS_and_Judge.ipynb` | **Evaluator** | Independent Judge (Gemini / OpenAI) | Compares all `*_preds.jsonl` runs | Per-question 50-Q scorecard table, RAGAS (5), Judge (1–5), blinded ≥20% human sheet + Cohen's κ, IEEE tables |

### How Our Runners Upgrade [`CustomChatbot_RAG_Mystral.ipynb`](../Sample/CustomChatbot_RAG_Mystral.ipynb)

| Sample Notebook Cell | Sample Implementation | Group 6 Runner Upgrade |
|---|---|---|
| Cell 1 (`pip install`) | `pypdf`, `sentence-transformers`, `faiss-cpu`, `transformers`, `accelerate` | Pin `transformers>=5.5`, `peft`, `bitsandbytes`, `faiss-cpu`, `rank-bm25`, `accelerate`, `ipywidgets` (required for `Qwen3_5ForConditionalGeneration` & `Gemma4ForConditionalGeneration`) |
| Cell 2 (`files.upload`) | Ephemeral manual PDF upload | **Colab Web Upload First (`INPUT_MODE="upload"`):** Accepts a 1-click `.zip` bundle or individual files from [`colab_upload/`](../colab_upload/README.md) and auto-routes them into `/content/AI_3_BotoGuard/`; **Google Drive (`/content/drive/MyDrive/AI_3_BotoGuard/`)** is mounted automatically as a fallback if upload is cancelled or `INPUT_MODE="drive"` |
| Cell 3 (`PdfReader` + `chunk_text`) | Naive `pypdf` 900-char sliding window | **Replaced** by pre-verified **551 hierarchical chunks** (`data/index/chunks_index.jsonl`: GPU-remediated OCR, 100% section continuity, dual Markdown + `Table Summary:` tables, preserved footnotes) |
| Cell 4 (`MiniLM` + `IndexFlatIP`) | 384-d English-only dense FAISS | **Hybrid Retrieval:** Pre-computed `BAAI/bge-m3` (`1024`-d CLS L2-norm `bge_m3_embeddings.npy` → `faiss.IndexFlatIP(1024)`) + `BM25Okapi` (`bm25_tokens.json`) fused via **RRF (`k=60`)** + optional Stage-2 `BAAI/bge-reranker-v2-m3` (`Top-20 → Top-5`) |
| Cell 5 (Load LLM) | `Mistral-7B-Instruct-v0.2` (`FP16`) | `Qwen/Qwen3.5-4B` or `google/gemma-4-E4B-it` with **GPU Auto-Guard** (`sm_75` T4 vs `sm_89` L4), **16-bit vs 8-bit toggle**, vision/audio pruning, and optional LoRA adapter merge |
| Cell 6 (`retrieve`, `build_prompt`, `answer`) | `[INST]` prompt + `min_score=0.35` hard stop | Model-native chat templates (`enable_thinking=False` for Qwen 3.5; no `<\|thought>` for Gemma 4), deterministic decoding (`do_sample=False`, `temperature=0.0`), abstention guard, citation enforcement, plus **latency & peak VRAM logging** |
| Cell 7–8 (`ipywidgets` UI) | Text box + Send + `min_score` slider | Same interactive chat UI **plus** `use_reranker` toggle, Top-5 `chunk_id` + section/page display, and latency readout — followed by **Cells 8–10** for **50-question frozen-retrieval batch evaluation** |

---

## 2. Shared Google Drive Layout & Hardware Constraints

### 2.1 Google Drive Directory Contract (`/content/drive/MyDrive/AI_3_BotoGuard/`)

Upload the lightweight, git-tracked project data folders once to Drive (total `< 20 MB`, no need to upload the 28 GB local `models/` folder — Colab downloads weights faster from Hugging Face Hub or caches them in Drive):

```text
/content/drive/MyDrive/AI_3_BotoGuard/
├── data/
│   ├── index/
│   │   ├── bge_m3_embeddings.npy          # float32 [551, 1024], CLS-pooled, L2-normalized
│   │   ├── bm25_tokens.json               # legal-tokenized corpus (preserves pdl-spp, a18-b)
│   │   ├── chunks_index.jsonl             # 551 aligned chunk metadata + text records
│   │   └── index_manifest.json
│   ├── sft/
│   │   ├── qwen35/{train.jsonl, val.jsonl}  # 431 train / 49 val (disjoint section_keys)
│   │   └── gemma4/{train.jsonl, val.jsonl}  # 431 train / 49 val (disjoint section_keys)
│   └── eval/
│       ├── test_50_questions.jsonl        # 40 answerable + 10 unanswerable unseen queries
│       └── frozen_top5_cache.jsonl        # Generated once by Runner Cell 8 (shared across all 4 configs)
├── adapters/
│   ├── qwen35_4b_lora/                    # Saved by 01_Train_Qwen35_4B_LoRA.ipynb
│   └── gemma4_e4b_lora/                   # Saved by 02_Train_Gemma4_E4B_LoRA.ipynb
└── eval_outputs/
    ├── qwen35_16bit_preds.jsonl
    ├── qwen35_8bit_preds.jsonl
    ├── gemma4_16bit_preds.jsonl
    └── gemma4_8bit_preds.jsonl
```

### 2.2 Verified Model Architecture & Colab VRAM Reality

Inspected directly from local [`models/Qwen3.5-4B/config.json`](../models/Qwen3.5-4B/config.json) and [`models/gemma-4-E4B-it/config.json`](../models/gemma-4-E4B-it/config.json):

| Property | `Qwen/Qwen3.5-4B` | `google/gemma-4-E4B-it` |
|---|---|---|
| **HF Architecture Class** | `Qwen3_5ForConditionalGeneration` | `Gemma4ForConditionalGeneration` |
| **Disk Weight Footprint (`BF16`)** | **8.70 GB** (2 safetensors shards) | **14.92 GB** (1 safetensors file; includes Per-Layer Embeddings + vision + audio towers) |
| **Min `transformers` Version** | `>= 4.57` (use `>= 5.5` for both) | `>= 5.5` (`config.json`: `5.5.0.dev0`) |
| **Text Attention Layers** | 32 layers (`linear_attention` + `full_attention` every 4th layer; `mamba_ssm_dtype="float32"`) | 42 layers (`sliding_attention` w=512 + `full_attention` every 6th layer; `num_kv_shared_layers=18`) |
| **Unused Modalities to Prune/Freeze** | `vision_config` (24-layer ViT) | `vision_config` (16-layer ViT) + `audio_config` (12-layer audio encoder) |
| **Chat Template / EOS** | `<\|im_start\|>system/user/assistant\n<think>\n\n</think>\n\n`, EOS `[248044, 248046]` (`<\|endoftext\|>`, `<\|im_end\|>`) | `<\|turn>system/user/model\n...<turn\|>`, EOS `[1, 106]` |
| **Colab L4 (24 GB) Support** | 16-bit & 8-bit inference + `BF16` LoRA / `8-bit` LoRA / `NF4` QLoRA | 16-bit (`BF16`, unload embedder first) & 8-bit inference + `8-bit` LoRA / `NF4` QLoRA |
| **Colab T4 (16 GB) Support** | 16-bit (`FP16`, unload embedder) & 8-bit inference + **`8-bit` LoRA (verified `8.2 GB` peak)** / `NF4` QLoRA | **8-bit (`LLM.int8()`) inference + `8-bit` LoRA (verified `13.0 GB` peak) / `NF4` QLoRA** (16-bit weights alone are ~15 GB and will OOM on T4) |

> [!IMPORTANT]
> **GPU Auto-Guard (Include in Every Notebook Cell 2):**
> Check `major, minor = torch.cuda.get_device_capability(0)`.
> - If `major >= 8` (**L4 `sm_89` / A100 `sm_80`**): `COMPUTE_DTYPE = torch.bfloat16`, `ATTN_IMPL = "sdpa"` (or `"flash_attention_2"` if installed).
> - If `major < 8` (**T4 `sm_75`**): `COMPUTE_DTYPE = torch.float16`, `ATTN_IMPL = "sdpa"`, disable `BF16`/`FP8`.

---

## 3. Trainer Notebooks Specification

Both trainers fine-tune **text-only LoRA/QLoRA adapters** on the exact 431-train / 49-val disjoint-section SFT splits (`data/sft/`) so the models strictly enforce Philippine election-law citation formatting (`**Citation:**`, `**Scope:**`), Taglish comprehension, and out-of-scope abstention — **without** touching vision/audio weights.

### 3.1 Notebook 1: `notebooks/01_Train_Qwen35_4B_LoRA.ipynb`

| Cell | Purpose | Key Implementation Details |
|---|---|---|
| **Cell 1** | **Install Dependencies** | `!pip -q install -U "transformers>=5.5.0" accelerate peft trl bitsandbytes datasets` |
| **Cell 2** | **Mount Drive & GPU Auto-Guard** | Mount `/content/drive`; detect GPU name, VRAM, compute capability; set `COMPUTE_DTYPE`, `USE_4BIT = (vram_gb < 20)`, `SEED = 42`; log hardware metadata JSON. |
| **Cell 3** | **Load SFT Dataset (`data/sft/qwen35/`)** | Load `train.jsonl` (`431` rows) and `val.jsonl` (`49` rows). Use the pre-rendered **`prompt` + `completion`** columns (already formatted with `<\|im_start\|>` and empty `<think>\n\n</think>\n\n` so `enable_thinking=False` is baked in) for TRL's native **completion-only loss** (`SFTConfig(completion_only_loss=True)`). |
| **Cell 4** | **Load `Qwen/Qwen3.5-4B` & Freeze Vision** | Load tokenizer (`AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")`, `pad_token = eos_token`, `padding_side = "right"`). Load model via `AutoModelForImageTextToText` (or `AutoModelForCausalLM` per `transformers>=5.5` registry) with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=COMPUTE_DTYPE)` if `USE_4BIT` else `dtype=COMPUTE_DTYPE`. Explicitly freeze `model.visual` / `vision_tower` parameters (`requires_grad=False`) and disable `use_cache=False` during training. |
| **Cell 5** | **Configure LoRA (Text-Only)** | `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=["visual", "vision_tower", "merger"])`. Print trainable parameter count & % (~0.5–1.0%). |
| **Cell 6** | **Train with `trl.SFTTrainer` & Live Progress** | `epochs=3`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16` (effective batch = `16`), `learning_rate=2e-4`, `cosine`, `warmup_steps=5`, `logging_steps=1`, `eval_strategy="epoch"`, `load_best_model_at_end=True`, `optim="paged_adamw_8bit"`. **Transparency:** Attach custom `LiveProgressCallback` printing every step (`Step X/N | Epoch | Loss | LR | VRAM MiB | Elapsed / ETA`) + per-epoch val summary (`eval_loss`, `eval_mean_token_accuracy`) with immediate stdout flush. |
| **Cell 7** | **Save Adapter, Curves & Metrics (+ Auto-Download)** | Save best LoRA adapter + tokenizer + `train_metrics.json` + inline Matplotlib **`train_val_curves.png`** (train loss, val loss, val token accuracy across steps/epochs). In Colab Web upload mode, zip and auto-download `{adapter_name}.zip`. |
| **Cell 8** | **Post-Training Sanity Check** | Re-enable `use_cache=True`, run 3 quick validation prompts (1 English rule citation, 1 Taglish query, 1 out-of-scope 2028 abstention trap) with `enable_thinking=False`, `do_sample=False`, `temperature=0.0`, verifying no `<think>` leakage and exact citation headers. |

---

### 3.2 Notebook 2: `notebooks/02_Train_Gemma4_E4B_LoRA.ipynb`

| Cell | Purpose | Key Implementation Details |
|---|---|---|
| **Cell 1** | **Install Dependencies** | `!pip -q install -U "transformers>=5.5.0" accelerate peft trl bitsandbytes datasets` |
| **Cell 2** | **Mount Drive & GPU Auto-Guard** | Mount `/content/drive`; detect GPU SKU & VRAM. Because `Gemma4ForConditionalGeneration` is **14.92 GB** in `BF16`, default `USE_4BIT = (vram_gb < 32)` (uses `NF4` QLoRA on both T4 16 GB and L4 24 GB; `BF16` LoRA only on A100 40/80 GB). |
| **Cell 3** | **Load SFT Dataset (`data/sft/gemma4/`)** | Load `train.jsonl` (`431` rows) and `val.jsonl` (`49` rows). Use the pre-rendered **`prompt` + `completion`** columns (`<\|turn>system ... <turn\|>\n<\|turn>user ... <turn\|>\n<\|turn>model\n` without `<\|thought>` channel) with `SFTConfig(completion_only_loss=True)`. |
| **Cell 4** | **Load `google/gemma-4-E4B-it` & Prune/Freeze Multimodal Towers** | Load `AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")` (`padding_side="right"`). Load `AutoModelForImageTextToText` (resolves to `Gemma4ForConditionalGeneration`) with `BitsAndBytesConfig` (`nf4`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=COMPUTE_DTYPE`). Explicitly freeze `vision_tower`, `audio_tower`, `embed_vision`, and `embed_audio` (`requires_grad=False`), keeping `use_cache=False` for gradient checkpointing. |
| **Cell 5** | **Configure LoRA (Text-Only)** | `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"])`. |
| **Cell 6** | **Train with `trl.SFTTrainer` & Live Progress** | Identical schedule & `LiveProgressCallback` as Qwen 3.5: `epochs=3`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16` (effective batch = `16`), `learning_rate=2e-4`, `cosine`, `warmup_steps=5`, `max_length=1024`, `logging_steps=1`, `eval_strategy="epoch"`, `load_best_model_at_end=True`, `optim="paged_adamw_8bit"`, printing live per-step loss, LR, VRAM, and ETA. |
| **Cell 7** | **Save Adapter, Curves & Metrics (+ Auto-Download)** | Save best LoRA adapter + tokenizer + `train_metrics.json` + inline Matplotlib **`train_val_curves.png`**. In Colab Web upload mode, zip and auto-download `{adapter_name}.zip`. |
| **Cell 8** | **Post-Training Sanity Check** | Re-enable `use_cache=True`, run the same 3 validation prompts (English citation, Taglish, 2028 abstention trap) with `eos_token_id=[1, 106]`, `do_sample=False`, `temperature=0.0`, verifying clean `<turn\|>` termination and zero `<\|thought>` output. |

### 3.3 Verified Colab `T4` 8-Bit LoRA Runs (Smoke Test & Full 3-Epoch Training)

Both trainer notebooks (`01` and `02`) were verified end-to-end on a live Google Colab **Tesla T4 (`14.56 GB`, `sm_75`, `transformers 5.24.1`)** in **8-bit LoRA** mode (`431` train / `49` val, `effective_batch_size=16` for full 3-epoch runs):

**Full 3-Epoch 8-Bit LoRA Training Results:**

| Model (`QUANT_MODE="8bit"`) | `max_length` | Elapsed | Avg Train Loss | Final Val Loss | Final Val Acc | Peak VRAM | Adapter Size | Saved Artifacts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3.5-4B` | `1536` | `3,540.1s` | `0.6785` | **`0.4987`** | **`88.84%`** | `9,023.5 MiB` (`8.8 GB`) | `81.04 MB` | [`adapter_model.safetensors`](../adapters/qwen35_4b_lora_8bit/adapter_model.safetensors), [`qwen35_8bit_train_metrics.json`](../data/eval/qwen35_8bit_train_metrics.json) |
| `google/gemma-4-E4B-it` | `1024` | `2,556.3s` | `0.7136` | **`0.5422`** | **`88.35%`** | `13,898.6 MiB` (`13.6 GB`) | `133.14 MB` | [`adapter_model.safetensors`](../adapters/gemma4_e4b_lora_8bit/adapter_model.safetensors), [`gemma4_8bit_train_metrics.json`](../data/eval/gemma4_8bit_train_metrics.json) |

**5-Step Smoke Test Baseline (`max_length=1024`, `effective_batch_size=8`):**

| Model (`QUANT_MODE="8bit"`) | Trainable LoRA Params | Frozen Multimodal Tensors | Load VRAM | Peak Train VRAM | Elapsed | Step-5 Train Loss | Val Loss | Val Token Acc | Saved Metrics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3.5-4B` | `21.23M` (`0.47%`) | `297` | `6,178 MiB` | `8,354 MiB` (`8.2 GB`) | `124.4s` | `1.3302` | `1.3835` | `72.94%` | [`qwen35_8bit_test_train_metrics.json`](../data/eval/qwen35_8bit_test_train_metrics.json) |
| `google/gemma-4-E4B-it` | `34.88M` (`0.44%`) | `483` | `10,926 MiB` | `13,271 MiB` (`13.0 GB`) | `102.6s` | `1.2034` | `1.2235` | `77.50%` | [`gemma4_8bit_test_train_metrics.json`](../data/eval/gemma4_8bit_test_train_metrics.json) |

**Five runtime guardrails discovered during live testing and permanently baked into [`scripts/07_generate_notebooks.py`](../scripts/07_generate_notebooks.py):**
1. **`warmup_steps` instead of `warmup_ratio`:** `transformers >= 5.20` removed `warmup_ratio` from `TrainingArguments`/`SFTConfig`; notebooks now use integer `warmup_steps` (`1` for test runs, `5` for full epochs).
2. **Post-`SFTTrainer` FP32 LoRA Cast (T4 `FP16` `GradScaler`):** `SFTTrainer.__init__` can leave LoRA weights in `bfloat16`, causing PyTorch's `FP16` `GradScaler` to raise `NotImplementedError` on `sm_75`. Cell 6 casts all trainable LoRA tensors to `torch.float32` immediately before `trainer.train()`.
3. **`Gemma4AudioModel` SDPA Compatibility:** Passing `attn_implementation="sdpa"` explicitly fails on `Gemma4AudioModel`. Both Gemma 4 notebooks (`02` & `04`) pass `attn_implementation=None` so `transformers` auto-dispatches `sdpa` for the 42-layer text backbone and `eager` for the unused audio tower.
4. **Gemma 4 Per-Layer Embedding VRAM Guard & `Gemma4ClippableLinear` Regex:** Calling `peft.prepare_model_for_kbit_training` upcasts Gemma 4's `5.25 GB` Per-Layer Embeddings to `fp32` (`+10.5 GiB` OOM on T4), and plain module-name targeting collides with `Gemma4ClippableLinear` in vision/audio towers. Notebook `02` uses `enable_input_require_grads()` + `gradient_checkpointing_enable()` directly and targets `r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"`.
5. **Clean Logging:** Silences `bitsandbytes.autograd._functions` (`setLevel(logging.ERROR)`) to prevent `50k+` benign `MatMul8bitLt` `fp32→fp16` cast warnings.

---

## 4. RAG Runner Notebooks Specification (`03_Run_Qwen35_4B_RAG.ipynb` & `04_Run_Gemma4_E4B_RAG.ipynb`)

Both runners share an **identical 10-cell structure** (directly extending [`Sample/CustomChatbot_RAG_Mystral.ipynb`](../Sample/CustomChatbot_RAG_Mystral.ipynb)) and differ **only** in Cell 5 (model loader / multimodal pruning) and Cell 6 (chat template + EOS handling).

### 4.1 Cell-by-Cell Blueprint (10 Cells)

| Cell | Title | Description & Key Controls |
|---|---|---|
| **Cell 1** | **Install Dependencies** | `!pip -q install -U "transformers>=5.5.0" accelerate peft bitsandbytes faiss-cpu rank-bm25 ipywidgets` |
| **Cell 2** | **Drive Mount, Config Switch & GPU Guard** | Mount Google Drive. Expose top-level experiment switches:<br>• `PRECISION = "8bit"` (or `"16bit"`)<br>• `USE_LORA = True` (or `False` for base zero-shot baseline)<br>• `USE_RERANKER = True` (Stage-2 `bge-reranker-v2-m3` `Top-20 → Top-5`)<br>• `UNLOAD_RETRIEVER_BEFORE_GEN = True` (auto-enabled on T4 16 GB or Gemma 4 16-bit on L4)<br>• Auto-detect `gpu_sku`, `vram_gb`, `COMPUTE_DTYPE`, `ATTN_IMPL`. |
| **Cell 3** | **Load Pre-Built Hybrid Index (`data/index/`)** | Load `bge_m3_embeddings.npy` (`[551, 1024]`, float32 L2-normalized) into `faiss.IndexFlatIP(1024)`. Load `bm25_tokens.json` into `BM25Okapi` (using the exact `tokenize_legal()` regex `[a-z0-9]+(?:-[a-z0-9]+)*`). Load `chunks_index.jsonl` (`551` records). Assert `index.ntotal == len(chunks) == 551`. |
| **Cell 4** | **Load Query Embedder & Optional Reranker** | Load `BAAI/bge-m3` (`AutoTokenizer` + `AutoModel`, CLS pooling `last_hidden_state[:, 0]` + L2 norm, `max_length=512` for queries). If `USE_RERANKER`: load `BAAI/bge-reranker-v2-m3` (`AutoModelForSequenceClassification`) to rerank Hybrid RRF Top-20 → **Top-5**. Provide helper `unload_retriever()` (`del` + `gc.collect()` + `torch.cuda.empty_cache()`) for tight VRAM budgets. |
| **Cell 5** | **Load Generator Model (16-bit vs. 8-bit + Optional LoRA)** | • **16-bit mode:** `dtype=COMPUTE_DTYPE` (`BF16` on L4, `FP16` on T4; block Gemma 4 16-bit on T4 with a clear assertion message).<br>• **8-bit mode:** `BitsAndBytesConfig(load_in_8bit=True)` (`LLM.int8()`).<br>• **Feature Pruning:** Free/skip vision encoder (Qwen 3.5 & Gemma 4) and audio encoder (Gemma 4); keep KV cache at `FP16` (`use_cache=True`).<br>• **LoRA:** If `USE_LORA`, attach `PeftModel.from_pretrained(model, ADAPTER_DIR)` (and `merge_and_unload()` in 16-bit mode for zero-overhead latency). |
| **Cell 6** | **Hybrid `retrieve()`, `build_prompt()` & `answer()`** | • `retrieve(query, k=5, candidate_k=20)`: Dense FAISS Top-20 + BM25 Top-20 → RRF (`k=60`) → optional `bge-reranker-v2-m3` (`max_length=1024`) → **Top-5** chunks.<br>• **Reranker-Primary Hard Abstention Gate:** When reranker scores exist, abstain cleanly if `max_rerank_logit < min_rerank_logit` (default `-2.0`); only fall back to `max_dense_score < 0.42` when reranker is disabled. Expanded `is_abstention()` includes `"does not specify"`, `"not specified"`, `"not mentioned"`, `"no information"`, `"hindi nabanggit"`.<br>• `build_prompt(hits, query)`: Strips empty Markdown table rows (`\| \| \| \|`), formats `[1]..[5]` with `source_file`, `article`, `section`, `page_range`, `effective_scope`, and `text`; wraps in exact **Qwen 3.5** or **Gemma 4** template.<br>• `answer(query, k=5, frozen_hits=None)`: Deterministic decoding (`do_sample=False`, `repetition_penalty=1.08`, `max_new_tokens=320`), returns `(reply, hits, telemetry)`. |
| **Cell 7** | **Interactive `ipywidgets` Chat UI** | Mirrors `Sample/CustomChatbot_RAG_Mystral.ipynb` Cell 8: `widgets.Text` input, `Send` button, `min_rerank_logit` slider (`-4.0` to `0.0`), `use_reranker` checkbox, and `widgets.Output` displaying Question, Assistant Answer, **Latency (s) & Peak VRAM (MiB)**, and Top-5 Sources. |
| **Cell 8** | **Generate / Load Canonical Frozen Top-5 Cache** | Loads `data/eval/test_50_questions.jsonl` and `data/eval/frozen_top5_cache.jsonl` (canonical L4 snapshot achieves **`100.0%` `Recall@5`**, **`0.2100` `Precision@5`**). Ensures **byte-identical Top-5 context** across all 4 model/precision runs. |
| **Cell 9** | **50-Question Batch Evaluation Runner (Live Per-Question Log)** | Runs 1 dummy CUDA warmup call, then iterates over `frozen_top5_cache.jsonl` with live per-question printout (`[i/50] id \| lang \| cat \| gold_rank \| kf=m/n \| abstained \| latency_s \| tok`). Writes self-contained JSONL to `eval_outputs/{model}_{precision}_preds.jsonl` (carrying `language`, `key_facts`, `max_rerank_score`, `gold_rank`, `kf_matched`, `kf_total`). |
| **Cell 10** | **Summary + Full 50-Question Metrics Table & Export** | Prints aggregate scorecard (`Precision@5`, `Recall@5`, `key_facts` exact/micro recall, System vs. Model-Only `CAR`, `FAR`, `Average/P95 Latency` all-50 & answerable-only, `Max Peak VRAM`, Legal & Inline `[1]`–`[5]` Citation Rates), renders an interactive **50-row Pandas DataFrame showing every test question alongside its per-question metrics and answer preview**, and exports/auto-downloads both `*_preds.jsonl` and `*_per_question_metrics.csv`. |

### 4.2 Evaluation Suite Notebook Specification (`notebooks/05_Evaluate_RAGAS_and_Judge.ipynb`)

Dedicated 8-cell Colab Web notebook (upload-first `*_preds.jsonl` files + `test_50_questions.jsonl`, Drive fallback) implementing **100% of the Mapúa AI3 Course Rubric**:

| Cell | Title | Key Functionality |
|---|---|---|
| **Cell 1** | **Install Dependencies** | `!pip -q install -U ragas datasets pandas openpyxl scikit-learn google-genai openai matplotlib` |
| **Cell 2** | **Upload Prediction Files (`*_preds.jsonl`) & Config** | Upload 1–4 `*_preds.jsonl` files (or `.zip` bundle; Drive fallback). Set independent judge provider (`GEMINI_API_KEY` → `gemini-2.5-flash` or `OPENAI_API_KEY` → `gpt-4o-mini`; never Qwen/Gemma). |
| **Cell 3** | **Deterministic Metrics & Per-Question Inspection Table** | Computes `Precision@5`, `Recall@5`, `MRR@5`, `key_facts` exact/micro recall (overall, by language `en`/`tl`, by category, and by gold rank `Rank 1` vs. `Rank 2–5`), System vs. Model-Only `CAR`, `FAR`, `Avg/P95 Latency`, `Peak VRAM`, and citation rates. **Displays a full 50-question side-by-side DataFrame** (`id`, `question`, `is_answerable`, `ground_truth`, `answer`, `gold_rank`, `p@5`, `r@5`, `kf_score`, `abstained`, `latency_s`) so every test question is inspectable with its metrics. |
| **Cell 4** | **RAGAS Evaluation (`40` Answerable Questions Only)** | Runs RAGAS (`Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`, `Answer Correctness`) strictly on the 40 answerable queries (preventing `ABSTAIN:` ground-truth contamination) and merges per-question RAGAS scores into the 50-question table. |
| **Cell 5** | **LLM-as-a-Judge (`1–5` Rubric, Bilingual)** | Scores all 40 answerable responses on `Completeness` (1–5) and `Clarity and Coherence` (1–5) with structured JSON rationales using the independent judge LLM; merges scores + rationales into the per-question table. |
| **Cell 6** | **Full Per-Question Master Scorecard Display & Export** | Displays the unified **per-question master table** (every test question + all retrieval, `key_facts`, RAGAS, Judge, abstention, and latency columns) and saves `per_question_full_eval.csv` + `.xlsx`. |
| **Cell 7** | **Blinded Human Validation Export (≥ 20% = 16 Questions) & Cohen's κ** | Exports a stratified, model-blinded `human_validation_sheet.xlsx` (`12` answerable across en/tl/categories + `4` unanswerable, models masked as `System A–D`). Includes a re-import block that computes **weighted Cohen's κ**, exact/±1 agreement, and mean human-vs-judge delta once scored. |
| **Cell 8** | **16-Bit vs. 8-Bit Quantization Delta & IEEE Paper Export** | Generates the 2×2 comparison table, verifies acceptance criteria (`RAGAS Δ ≤ 0.02`, `Judge Δ ≤ 0.15`, `CAR ≥ 90%`), plots grouped bar charts, and prints ready-to-paste **IEEE LaTeX & Markdown** tables. |

---

## 5. Model-Specific Implementation Delta (Qwen 3.5 4B vs. Gemma 4 E4B)

| Dimension | `03_Run_Qwen35_4B_RAG.ipynb` | `04_Run_Gemma4_E4B_RAG.ipynb` |
|---|---|---|
| **Model ID** | `"Qwen/Qwen3.5-4B"` | `"google/gemma-4-E4B-it"` |
| **Adapter Path** | `adapters/qwen35_4b_lora` | `adapters/gemma4_e4b_lora` |
| **Prompt Suffix (Thinking OFF)** | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` | `<\|turn>model\n` |
| **Stop / EOS Tokens** | `eos_token_id=[248044, 248046]` (`<\|endoftext\|>`, `<\|im_end\|>`) | `eos_token_id=[1, 106]` (`<eos>`, `<turn\|>`) |
| **Multimodal Prune** | Freeze/skip `vision_tower` / `visual` | Freeze/skip `vision_tower` + `audio_tower` (`attn_implementation=None`) |
| **16-bit VRAM (Weights)** | ~8.7 GB (fits L4 24 GB & T4 16 GB w/ retriever offloaded) | ~14.9 GB (**fits L4 24 GB w/ retriever offloaded; skip on T4 16 GB**) |
| **8-bit VRAM (Measured T4)** | `6.0 GB` load / `8.2 GB` LoRA train peak (fits T4 & L4 co-hosted) | `10.7 GB` load / `13.0 GB` LoRA train peak (fits T4 & L4) |

---

## 6. Standardized Grounded RAG System Prompt (Shared Across Both Runners)

To guarantee fair 16-bit vs. 8-bit and Qwen vs. Gemma comparison (and align with `data/sft/`), both runners use the exact same system prompt:

```text
You are a precise Philippine election law and COMELEC operations assistant.
Answer strictly from the provided Top-5 context excerpts (from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086 governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections).
Rules:
1. Always cite the exact source document, Article/Section/Annex/Form number, and inline chunk marker [1]–[5] (e.g., "...90 days before election day [1] (COMELEC Res. No. 11086, SEC. 2).").
2. Preserve all exact numbers, peso amounts, percentages, deadlines, and form codes verbatim.
3. Match the user's language (English or Filipino/Taglish) and keep answers concise (3–6 sentences or short bullets; do not copy entire raw tables unless asked).
4. Before answering, verify that the Top-5 context directly answers the exact question and scope. If the context does not contain the answer or only discusses a different topic or year, respond ONLY with: "I cannot answer this based on the provided 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086." Do not fabricate rules, dates, or citations.
```

---

## 7. Pre-Flight Checklist

- [x] **Corpus & Hybrid Index Ready:** `data/index/` verified (`551/551` chunks, 5/5 smoke tests passing).
- [x] **SFT Datasets Ready:** `data/sft/qwen35/` and `data/sft/gemma4/` verified (`431` train / `49` val, `0` section leakage).
- [x] **Model Configs Audited:** `Qwen3_5ForConditionalGeneration` & `Gemma4ForConditionalGeneration` configs inspected locally.
- [x] **100 Unseen Test Questions & Canonical Frozen Cache Ready:** [`data/eval/test_100_questions.jsonl`](../data/eval/test_100_questions.jsonl) (`80` answerable / `20` unanswerable, `80` EN / `20` TL, `0` invalid `gold_chunk_ids`) + original 50-Q subset [`test_50_questions.jsonl`](../data/eval/test_50_questions.jsonl) and `L4` [`frozen_top5_cache.jsonl`](../data/eval/frozen_top5_cache.jsonl) (`Recall@5 = 1.0000`, `Precision@5 = 0.2100`).
- [x] **Live 8-Bit LoRA Smoke Test & Full 3-Epoch Training Complete (Colab T4):** Trained and saved [`adapters/qwen35_4b_lora_8bit/`](../adapters/qwen35_4b_lora_8bit) (`val_loss=0.4987`, `88.84%` acc, `8.8 GB` peak) and [`adapters/gemma4_e4b_lora_8bit/`](../adapters/gemma4_e4b_lora_8bit) (`val_loss=0.5422`, `88.35%` acc, `13.6 GB` peak) with `Thought-channel leak: False`.
- [x] **Upgrade Notebooks `01`–`04` & Build `05_Evaluate_RAGAS_and_Judge.ipynb`:** Added `LiveProgressCallback` + `train_val_curves.png` to Trainers `01`–`02`, Runner methodology fixes + 50-question per-question table to `03`–`04`, and created [`05_Evaluate_RAGAS_and_Judge.ipynb`](../notebooks/05_Evaluate_RAGAS_and_Judge.ipynb).
- [ ] **16-Bit vs. 8-Bit Same-GPU-SKU RAG Evaluation:** Record `16-bit` vs. `8-bit` latency and RAGAS/Judge benchmarks across all 4 configurations on `NVIDIA L4 22 GB`.
