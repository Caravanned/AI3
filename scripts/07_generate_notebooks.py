"""
Generate the 4 Group 6 (Botobot) Google Colab notebooks per docs/NOTEBOOKS_TRAINER_RUNNER_SPEC.md:
  1. notebooks/01_Train_Qwen35_4B_LoRA.ipynb
  2. notebooks/02_Train_Gemma4_E4B_LoRA.ipynb
  3. notebooks/03_Run_Qwen35_4B_RAG.ipynb
  4. notebooks/04_Run_Gemma4_E4B_RAG.ipynb
"""

import ast
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracking_cells import (  # noqa: E402  (path set above for direct execution)
    TRACKING_CELL_EVAL,
    TRACKING_CELL_RUNNER,
    TRACKING_CELL_TRAINER,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "notebooks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str, cell_id: str) -> Dict[str, Any]:
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {"id": cell_id},
        "source": lines,
    }


def code_cell(code: str, cell_id: str) -> Dict[str, Any]:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": cell_id},
        "outputs": [],
        "source": lines,
    }


def make_notebook(cells: List[Dict[str, Any]], gpu_type: str = "L4") -> Dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "machine_shape": "hm",
                "gpuType": gpu_type,
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_trainer_notebook(model_key: str) -> Dict[str, Any]:
    if model_key == "qwen35":
        title = "01 — Train Qwen 3.5 4B Text-Only LoRA / QLoRA (Botobot / Group 6)"
        model_id = "Qwen/Qwen3.5-4B"
        sft_subdir = "qwen35"
        adapter_name = "qwen35_4b_lora"
        min_16bit_vram = 20
        default_bs = 2
        default_grad_accum = 8
        freeze_prefixes = '["visual", "vision_tower", "merger"]'
        target_modules_expr = '["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]'
        exclude_modules = '["visual", "vision_tower", "merger"]'
        eos_expr = "[248044, 248046]"
        leak_tokens = '["<think>", "</think>"]'
        sanity_prompt_fn = '''def format_sanity_prompt(user_query: str) -> str:
    sys_msg = (
        "You are a precise Philippine election law and COMELEC operations assistant. "
        "Answer strictly from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 "
        "and No. 11086 (governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections). "
        "Always cite exact Articles, Sections, Annexes, or Form numbers, and refuse to fabricate rules outside the documented scope."
    )
    return (
        f"<|im_start|>system\\n{sys_msg}<|im_end|>\\n"
        f"<|im_start|>user\\n{user_query}<|im_end|>\\n"
        f"<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
    )'''
    elif model_key == "gemma4":
        title = "02 — Train Gemma 4 E4B-IT Text-Only LoRA / QLoRA (Botobot / Group 6)"
        model_id = "google/gemma-4-E4B-it"
        sft_subdir = "gemma4"
        adapter_name = "gemma4_e4b_lora"
        min_16bit_vram = 32
        default_bs = 1
        default_grad_accum = 16
        freeze_prefixes = '["vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"]'
        target_modules_expr = 'r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"'
        exclude_modules = '["vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"]'
        eos_expr = "[1, 106]"
        leak_tokens = '["<|thought>", "<thought>"]'
        sanity_prompt_fn = '''def format_sanity_prompt(user_query: str) -> str:
    sys_msg = (
        "You are a precise Philippine election law and COMELEC operations assistant. "
        "Answer strictly from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 "
        "and No. 11086 (governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections). "
        "Always cite exact Articles, Sections, Annexes, or Form numbers, and refuse to fabricate rules outside the documented scope."
    )
    return (
        f"<|turn>system\\n{sys_msg}<turn|>\\n"
        f"<|turn>user\\n{user_query}<turn|>\\n"
        f"<|turn>model\\n"
    )'''
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    cells = [
        md_cell(
            f"# {title}\n\n"
            "**Project:** Mapúa University AI3 Machine Project — Philippine Voting Process Helper NLP (`Botobot / Group 6`)  \n"
            f"**Base Model:** `{model_id}`  \n"
            f"**SFT Dataset:** `data/sft/{sft_subdir}/{{train,val}}.jsonl` (`431` train / `49` val, disjoint `section_key`s, completion-only loss)  \n"
            "**Precision Modes:** `QUANT_MODE = \"8bit\"` (LLM.int8 LoRA), `\"4bit\"` (NF4 QLoRA), or `\"16bit\"` (BF16 LoRA on ≥ 20/32 GB VRAM)  \n"
            "**Target Runtime:** Google Colab (`L4 24 GB` primary / `T4 16 GB` fallback)",
            f"{model_key}_tr_hdr",
        ),
        code_cell(
            """# @title Cell 1: Install Dependencies
!pip -q install -U "transformers>=5.5.0" accelerate peft trl bitsandbytes datasets mlflow huggingface_hub
""",
            f"{model_key}_tr_c1",
        ),
        code_cell(
            f"""# @title Cell 2: Upload Files (Colab Web Primary / Drive Fallback), Config & GPU Guard
import json
import os
import shutil
import zipfile
from pathlib import Path
import torch

# --- Experiment Switches (override via env vars for headless colab exec) ---
MODEL_ID = "{model_id}"
SFT_SUBDIR = "{sft_subdir}"
INPUT_MODE = os.environ.get("AI3_INPUT_MODE", "upload").lower()  # "upload" (Colab Web primary), "drive" (fallback), or "local"
QUANT_MODE = os.environ.get("AI3_QUANT_MODE", "8bit").lower()    # "8bit", "4bit", or "16bit"
NUM_EPOCHS = int(os.environ.get("AI3_EPOCHS", "3"))
MAX_STEPS = int(os.environ.get("AI3_MAX_STEPS", "-1"))           # -1 = full epochs; >0 = smoke/test run
MAX_LENGTH = int(os.environ.get("AI3_MAX_LENGTH", "1536"))
LEARNING_RATE = float(os.environ.get("AI3_LR", "2e-4"))
SEED = int(os.environ.get("AI3_SEED", "42"))
ADAPTER_TAG = os.environ.get("AI3_ADAPTER_TAG", "_8bit")         # suffix e.g. "_8bit"
AUTO_DOWNLOAD = os.environ.get("AI3_AUTO_DOWNLOAD", "1") == "1"  # auto-download adapter zip in upload mode

def _route_trainer_file(fname: str, raw_bytes: bytes, base_dir: Path, sft_subdir: str):
    name = Path(fname).name
    if name.lower().endswith(".zip"):
        tmp_zip = Path("/tmp") / name
        tmp_zip.write_bytes(raw_bytes)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = Path(member.filename)
                leaf = rel.name
                if leaf in ("train.jsonl", "val.jsonl"):
                    dest = base_dir / "data" / "sft" / sft_subdir / leaf
                else:
                    dest = base_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member.filename))
        tmp_zip.unlink(missing_ok=True)
    elif name in ("train.jsonl", "val.jsonl"):
        dest = base_dir / "data" / "sft" / sft_subdir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
    else:
        dest = base_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)

# --- Storage Root: Upload-First (Colab Web), Google Drive as Fallback ---
USING_DRIVE = False
if os.environ.get("AI3_BASE_DIR"):
    BASE_DIR = Path(os.environ["AI3_BASE_DIR"])
elif INPUT_MODE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
    USING_DRIVE = True
else:
    BASE_DIR = Path("/content/AI_3_BotoGuard")
    sft_ready = (BASE_DIR / "data" / "sft" / SFT_SUBDIR / "train.jsonl").exists() and (
        BASE_DIR / "data" / "sft" / SFT_SUBDIR / "val.jsonl"
    ).exists()
    if INPUT_MODE == "upload" and not sft_ready:
        try:
            from google.colab import files
            print(
                f"Upload `colab_upload/bundles/0{{1 if SFT_SUBDIR == 'qwen35' else 2}}_{{SFT_SUBDIR}}_train_upload.zip` "
                f"OR select `train.jsonl` + `val.jsonl` from `colab_upload/0{{1 if SFT_SUBDIR == 'qwen35' else 2}}_.../` "
                "(cancel upload to fall back to Google Drive):"
            )
            uploaded = files.upload()
            if uploaded:
                for fname, raw_bytes in uploaded.items():
                    _route_trainer_file(fname, raw_bytes, BASE_DIR, SFT_SUBDIR)
                print(f"[OK] Staged {{len(uploaded)}} uploaded item(s) into {{BASE_DIR}}")
            else:
                raise RuntimeError("No files uploaded")
        except Exception as exc:
            print(f"[INFO] Upload skipped/unavailable ({{exc}}); falling back to Google Drive...")
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
                USING_DRIVE = True
            except Exception as d_exc:
                print(f"[WARN] Drive fallback unavailable ({{d_exc}}); using local {{BASE_DIR}}")

SFT_DIR = BASE_DIR / "data" / "sft" / SFT_SUBDIR
ADAPTER_DIR = BASE_DIR / "adapters" / f"{adapter_name}{{ADAPTER_TAG}}"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

# --- GPU Auto-Guard ---
assert torch.cuda.is_available(), "CUDA GPU is required for training. Select a T4/L4/A100 runtime."
GPU_NAME = torch.cuda.get_device_name(0)
MAJOR, MINOR = torch.cuda.get_device_capability(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

if MAJOR >= 8:
    COMPUTE_DTYPE = torch.bfloat16
else:
    COMPUTE_DTYPE = torch.float16
ATTN_IMPL = None if "gemma-4" in MODEL_ID.lower() else "sdpa"

if QUANT_MODE == "16bit" and VRAM_GB < {min_16bit_vram}:
    print(f"[GUARD] 16-bit LoRA needs >= {min_16bit_vram} GB VRAM (detected {{VRAM_GB:.1f}} GB on {{GPU_NAME}}). Switching to 8bit.")
    QUANT_MODE = "8bit"

PER_DEVICE_BS = int(os.environ.get("AI3_BATCH_SIZE", "{default_bs}"))
GRAD_ACCUM = int(os.environ.get("AI3_GRAD_ACCUM", "{default_grad_accum}"))

HW_META = {{
    "model_id": MODEL_ID,
    "gpu_name": GPU_NAME,
    "compute_capability": f"{{MAJOR}}.{{MINOR}}",
    "vram_gb": round(VRAM_GB, 2),
    "compute_dtype": str(COMPUTE_DTYPE),
    "attn_implementation": ATTN_IMPL,
    "quant_mode": QUANT_MODE,
    "num_epochs": NUM_EPOCHS,
    "max_steps": MAX_STEPS,
    "max_length": MAX_LENGTH,
    "per_device_batch_size": PER_DEVICE_BS,
    "grad_accum": GRAD_ACCUM,
    "effective_batch_size": PER_DEVICE_BS * GRAD_ACCUM,
    "base_dir": str(BASE_DIR),
    "adapter_dir": str(ADAPTER_DIR),
}}
print(json.dumps(HW_META, indent=2))
""",
            f"{model_key}_tr_c2",
        ),
        code_cell(
            """# @title Cell 3: Load Pre-Formatted SFT Dataset (Completion-Only Prompt + Completion)
from datasets import load_dataset

train_path = SFT_DIR / "train.jsonl"
val_path = SFT_DIR / "val.jsonl"
assert train_path.exists(), f"Missing {train_path}. Upload data/sft/{SFT_SUBDIR}/train.jsonl first."
assert val_path.exists(), f"Missing {val_path}. Upload data/sft/{SFT_SUBDIR}/val.jsonl first."

raw_ds = load_dataset("json", data_files={"train": str(train_path), "validation": str(val_path)})
keep_cols = ["prompt", "completion"]
train_ds = raw_ds["train"].remove_columns([c for c in raw_ds["train"].column_names if c not in keep_cols])
val_ds = raw_ds["validation"].remove_columns([c for c in raw_ds["validation"].column_names if c not in keep_cols])

assert all(r["prompt"].strip() and r["completion"].strip() for r in train_ds), "Empty prompt/completion in train!"
assert all(r["prompt"].strip() and r["completion"].strip() for r in val_ds), "Empty prompt/completion in val!"

print(f"Loaded train={len(train_ds)} rows, val={len(val_ds)} rows")
print("Sample prompt tail:", repr(train_ds[0]["prompt"][-120:]))
print("Sample completion head:", repr(train_ds[0]["completion"][:160]))
""",
            f"{model_key}_tr_c3",
        ),
        code_cell(
            f"""# @title Cell 4: Load Base Model ({model_id}) & Freeze Multimodal Towers
import inspect
import logging
import transformers
from transformers import AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

# Silence repetitive benign fp32->fp16 cast warnings during 8-bit training/inference
logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

print("transformers version:", transformers.__version__)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

if QUANT_MODE == "8bit":
    quant_config = BitsAndBytesConfig(load_in_8bit=True)
elif QUANT_MODE == "4bit":
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    )
else:
    quant_config = None

load_kwargs = dict(
    quantization_config=quant_config,
    dtype=COMPUTE_DTYPE,
    device_map="auto",
)
if ATTN_IMPL is not None:
    load_kwargs["attn_implementation"] = ATTN_IMPL

try:
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **load_kwargs)
except Exception as exc:
    print(f"[INFO] AutoModelForImageTextToText fallback ({{exc}}); using AutoModelForCausalLM")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

if QUANT_MODE in ("8bit", "4bit"):
    if "gemma-4" in MODEL_ID.lower():
        # Avoid peft's bulk fp16->fp32 upcast on Gemma 4's 5.25 GB Per-Layer Embeddings (+10.5 GB VRAM spike)
        for p in model.parameters():
            p.requires_grad = False
        model.enable_input_require_grads()
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={{"use_reentrant": False}})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
    else:
        prep_sig = inspect.signature(prepare_model_for_kbit_training).parameters
        prep_kwargs = dict(use_gradient_checkpointing=True)
        if "activation_checkpointing_kwargs" in prep_sig:
            prep_kwargs["activation_checkpointing_kwargs"] = {{"use_reentrant": False}}
        else:
            prep_kwargs["gradient_checkpointing_kwargs"] = {{"use_reentrant": False}}
        model = prepare_model_for_kbit_training(model, **prep_kwargs)
else:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})

FREEZE_PREFIXES = {freeze_prefixes}
frozen_count = 0
for name, param in model.named_parameters():
    if any(tok in name for tok in FREEZE_PREFIXES):
        param.requires_grad = False
        frozen_count += 1

model.config.use_cache = False
if hasattr(model.config, "text_config") and model.config.text_config is not None:
    model.config.text_config.use_cache = False

print(f"Loaded {{type(model).__name__}} in {{QUANT_MODE}} mode. Explicitly frozen multimodal tensors: {{frozen_count}}")
print(f"Allocated VRAM after load: {{torch.cuda.memory_allocated() / (1024**2):.1f}} MiB")
""",
            f"{model_key}_tr_c4",
        ),
        code_cell(
            f"""# @title Cell 5: Configure Text-Only LoRA Adapter
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules={target_modules_expr},
    exclude_modules={exclude_modules},
)

model = get_peft_model(model, lora_config)

# Ensure all trainable LoRA weights are FP32 (required by FP16 GradScaler on T4 sm_75)
cast_count = 0
for p in model.parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.to(torch.float32)
        cast_count += 1
if cast_count:
    print(f"Cast {{cast_count}} trainable LoRA tensors to torch.float32 for GradScaler compatibility.")

model.print_trainable_parameters()
""",
            f"{model_key}_tr_c5",
        ),
        code_cell(
            """# @title Cell 6: Train with trl.SFTTrainer (Live Step Progress + Completion-Only Loss)
import inspect
import time
from transformers import EarlyStoppingCallback, TrainerCallback
from trl import SFTConfig, SFTTrainer

class LiveProgressCallback(TrainerCallback):
    \"\"\"Prints transparent, flushed per-step and per-epoch training updates in Colab Web.\"\"\"
    def __init__(self):
        self.t_start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t_start = time.perf_counter()
        print(
            f"\\n[TRAIN START] total_steps={state.max_steps} | epochs={args.num_train_epochs} | "
            f"eff_batch={args.per_device_train_batch_size * args.gradient_accumulation_steps} | lr={args.learning_rate}",
            flush=True,
        )
        print("-" * 92, flush=True)
        print(f"{'Step':>9} | {'Epoch':>6} | {'Loss':>8} | {'LR':>10} | {'VRAM (MiB)':>11} | {'Elapsed / ETA':>20}", flush=True)
        print("-" * 92, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        elapsed = time.perf_counter() - (self.t_start or time.perf_counter())
        vram_mib = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        if "eval_loss" in logs:
            ep = logs.get("epoch", state.epoch or 0.0)
            acc = logs.get("eval_mean_token_accuracy")
            acc_str = f" | val_token_acc={acc*100:.2f}%" if isinstance(acc, (int, float)) else ""
            print("=" * 92, flush=True)
            print(
                f"[EVAL @ Epoch {ep:.2f} | Step {state.global_step}/{state.max_steps}] "
                f"eval_loss={logs['eval_loss']:.4f}{acc_str} | vram={vram_mib:.0f} MiB",
                flush=True,
            )
            print("=" * 92, flush=True)
        elif "loss" in logs:
            step = state.global_step
            max_s = max(state.max_steps, 1)
            eta = (elapsed / max(step, 1)) * max(max_s - step, 0)
            ep = logs.get("epoch", state.epoch or 0.0)
            lr = logs.get("learning_rate", 0.0)
            print(
                f"{step:4d}/{max_s:<4d} | {ep:6.2f} | {logs['loss']:8.4f} | {lr:10.2e} | "
                f"{vram_mib:11.1f} | {elapsed/60:5.1f}m / ETA {eta/60:5.1f}m",
                flush=True,
            )

is_test_run = MAX_STEPS > 0
sft_sig = inspect.signature(SFTConfig.__init__).parameters

cfg_kwargs = dict(
    output_dir=str(ADAPTER_DIR / "checkpoints"),
    num_train_epochs=NUM_EPOCHS,
    max_steps=MAX_STEPS,
    per_device_train_batch_size=PER_DEVICE_BS,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=1 if is_test_run else 5,
    weight_decay=0.01,
    max_grad_norm=1.0,
    logging_steps=1,
    eval_strategy="steps" if is_test_run else "epoch",
    eval_steps=MAX_STEPS if is_test_run else None,
    save_strategy="no" if is_test_run else "epoch",
    save_total_limit=2,
    load_best_model_at_end=not is_test_run,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    bf16=(COMPUTE_DTYPE == torch.bfloat16),
    fp16=(COMPUTE_DTYPE == torch.float16),
    optim="paged_adamw_8bit",
    seed=SEED,
    report_to="none",
)

if "activation_checkpointing" in sft_sig:
    cfg_kwargs["activation_checkpointing"] = True
    cfg_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
else:
    cfg_kwargs["gradient_checkpointing"] = True
    cfg_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

if "max_length" in sft_sig:
    cfg_kwargs["max_length"] = MAX_LENGTH
elif "max_seq_length" in sft_sig:
    cfg_kwargs["max_seq_length"] = MAX_LENGTH

if "completion_only_loss" in sft_sig:
    cfg_kwargs["completion_only_loss"] = True

# Remove None entries that some transformers versions reject
cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if v is not None}
sft_config = SFTConfig(**cfg_kwargs)

trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
trainer_kwargs = dict(
    model=model,
    args=sft_config,
    train_dataset=train_ds,
    eval_dataset=val_ds,
)
if "processing_class" in trainer_sig:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

cb_list = [LiveProgressCallback()]
if not is_test_run:
    cb_list.append(EarlyStoppingCallback(early_stopping_patience=1))
trainer = SFTTrainer(**trainer_kwargs, callbacks=cb_list)

# Ensure all trainable LoRA weights are FP32 after SFTTrainer init (required by FP16 GradScaler on T4 sm_75)
cast_n = 0
for p in trainer.model.parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.to(torch.float32)
        p.grad = None
        cast_n += 1
if cast_n:
    print(f"Cast {cast_n} trainable LoRA tensors to torch.float32 for GradScaler compatibility.")

torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
train_result = trainer.train()
elapsed_s = time.perf_counter() - t0
peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

eval_metrics = trainer.evaluate()
print(f"Training finished in {elapsed_s:.1f}s | train_loss={train_result.training_loss:.4f} | eval_loss={eval_metrics.get('eval_loss', float('nan')):.4f} | peak_vram={peak_vram_mib:.1f} MiB")
""",
            f"{model_key}_tr_c6",
        ),
        code_cell(
            """# @title Cell 7: Save Best LoRA Adapter & Training Metrics
trainer.model.save_pretrained(str(ADAPTER_DIR))
tokenizer.save_pretrained(str(ADAPTER_DIR))

metrics_payload = {
    **HW_META,
    "train_loss": float(train_result.training_loss),
    "eval_metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in eval_metrics.items()},
    "elapsed_seconds": round(elapsed_s, 2),
    "peak_vram_mib": round(peak_vram_mib, 2),
    "log_history": trainer.state.log_history,
}
metrics_path = ADAPTER_DIR / "train_metrics.json"
metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

# Plot & save live training/validation loss & token accuracy curves
try:
    import matplotlib.pyplot as plt

    tr_steps = [e["step"] for e in trainer.state.log_history if "loss" in e]
    tr_loss = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    ev_steps = [e["step"] for e in trainer.state.log_history if "eval_loss" in e]
    ev_loss = [e["eval_loss"] for e in trainer.state.log_history if "eval_loss" in e]
    ev_acc = [e.get("eval_mean_token_accuracy") for e in trainer.state.log_history if "eval_loss" in e]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(tr_steps, tr_loss, label="Train Loss", marker="o", markersize=3)
    if ev_steps:
        axes[0].plot(ev_steps, ev_loss, label="Val Loss", marker="s", linewidth=2)
    axes[0].set_title(f"{MODEL_ID} ({QUANT_MODE}) — Loss")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    valid_acc = [(s, a * 100.0) for s, a in zip(ev_steps, ev_acc) if isinstance(a, (int, float))]
    if valid_acc:
        axes[1].plot([x[0] for x in valid_acc], [x[1] for x in valid_acc], marker="s", color="tab:green", linewidth=2)
        axes[1].set_ylabel("Val Mean Token Accuracy (%)")
    else:
        axes[1].text(0.5, 0.5, "No val token accuracy logged", ha="center", va="center")
    axes[1].set_title("Validation Token Accuracy")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    curves_path = ADAPTER_DIR / "train_val_curves.png"
    plt.savefig(curves_path, dpi=140)
    plt.show()
    print("Saved training curves to:", curves_path)
except Exception as plot_exc:
    print(f"[INFO] Could not plot training curves ({plot_exc})")

saved_files = sorted(p.name for p in ADAPTER_DIR.iterdir() if p.is_file())
print("Saved adapter files:", saved_files)
print("Metrics written to:", metrics_path)

if not USING_DRIVE:
    zip_base = Path("/content") / ADAPTER_DIR.name
    zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=str(ADAPTER_DIR)))
    print("Packaged adapter archive:", zip_path)
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(zip_path))
        except Exception as exc:
            print(f"[INFO] Browser auto-download skipped ({exc}); download manually from {zip_path}")
""",
            f"{model_key}_tr_c7",
        ),
        code_cell(
            f"""# @title Cell 8: Priority-0 RAG-Grounded Post-Training Sanity Check (English, Taglish, Hard-Negative Trap)
model.eval()
model.config.use_cache = True
if hasattr(model.config, "text_config") and model.config.text_config is not None:
    model.config.text_config.use_cache = True

{sanity_prompt_fn}

SANITY_QUERIES = [
    (
        "RAG English Rule Citation",
        "Context:\\n"
        "[1] (chunk_id=comres11076_ARTICLE_III_SEC_14 | Source: comres_11076_2024.pdf | ARTICLE III WATCHERS | SEC. 14 | p. 11 | Scope: 12 May 2025 National, Local, and BARMM Parliamentary Elections)\\n"
        "SEC. 14. Official Watchers of Candidates, Political Parties and Other Groups. - Each candidate, duly registered political party or coalition of political parties, party-list group, and accredited citizens' arm may appoint two (2) watchers, to serve alternately, in every polling place.\\n\\n"
        "[2] (chunk_id=comres11076_ARTICLE_V_SEC_25 | Source: comres_11076_2024.pdf | ARTICLE V | SEC. 25 | p. 17 | Scope: 12 May 2025 National, Local, and BARMM Parliamentary Elections)\\n"
        "SEC. 25. Regular Voting Hours. - Regular voting hours shall be from 7:00 AM to 7:00 PM.\\n\\n"
        "Question:\\nHow many watchers may each candidate or political party appoint per polling place under COMELEC Resolution No. 11076, SEC. 14?"
    ),
    (
        "RAG Taglish Grounded Query",
        "Context:\\n"
        "[1] (chunk_id=const1987_V_Sec_1 | Source: Philippines_1987-en.pdf | ARTICLE V. SUFFRAGE | Sec 1 | p. 12 | Scope: Supreme organic law (ratified February 2, 1987))\\n"
        "ARTICLE V. SUFFRAGE — Sec 1: Suffrage may be exercised by all citizens of the Philippines not otherwise disqualified by law, who are at least eighteen years of age, and who shall have resided in the Philippines for at least one year, and in the place wherein they propose to vote, for at least six months immediately preceding the election.\\n\\n"
        "Question:\\nAno ang itinatakda ng 1987 Constitution Article V Section 1 tungkol sa edad at residency para makaboto?"
    ),
    (
        "RAG Hard-Negative 2028 Abstention Trap",
        "Context:\\n"
        "[1] (chunk_id=comres11086_SECTION_2 | Source: comres_11086_2024.pdf | SECTION 2 | p. 4 | Scope: 12 May 2025 National, Local, and BARMM Parliamentary Elections)\\n"
        "SECTION 2. Campaign Periods. - For the 12 May 2025 National, Local, and BARMM Parliamentary Elections, the campaign period for Senators and party-list groups is from 11 February 2025 to 10 May 2025.\\n\\n"
        "Question:\\nWhat is the official campaign period and voting date for the May 2028 Philippine Presidential Elections?"
    ),
]

LEAK_TOKENS = {leak_tokens}
EOS_IDS = {eos_expr}

for label, q in SANITY_QUERIES:
    prompt = format_sanity_prompt(q)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=False,
            repetition_penalty=1.08,
            eos_token_id=EOS_IDS,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    leaked = any(tok in reply for tok in LEAK_TOKENS)
    has_inline = "[1]" in reply
    print("=" * 80)
    print(f"[{{label}}]")
    print(f"Thought-channel leak: {{leaked}} | Inline [1] cite: {{has_inline}}")
    print(reply)
""",
            f"{model_key}_tr_c8",
        ),
        code_cell(TRACKING_CELL_TRAINER, f"{model_key}_tr_c9"),
    ]
    return make_notebook(cells, gpu_type="T4" if model_key == "qwen35" else "L4")


def build_runner_notebook(model_key: str) -> Dict[str, Any]:
    if model_key == "qwen35":
        title = "03 — Run Qwen 3.5 4B Hybrid RAG & 50-Question Batch Evaluation (Botobot / Group 6)"
        model_id = "Qwen/Qwen3.5-4B"
        model_slug = "qwen35"
        adapter_name = "qwen35_4b_lora"
        block_16bit_vram = 14  # Qwen 3.5 16-bit (~8.7 GB) fits T4 w/ retriever offloaded
        prune_attrs = '["visual", "vision_tower"]'
        eos_expr = "[248044, 248046]"
        prompt_builder = '''def sanitize_chunk_text(text: str) -> str:
    clean_lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("|") and not re.search(r"[A-Za-z0-9]", s):
            continue
        clean_lines.append(ln)
    return "\\n".join(clean_lines)

def build_prompt(hits, query: str) -> str:
    context_blocks = []
    for i, h in enumerate(hits, 1):
        p_start, p_end = h.get("page_range", [0, 0])
        pages = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}-{p_end}"
        header = (
            f"[{i}] (chunk_id={h['chunk_id']} | Source: {h['source_file']} | "
            f"{h.get('article', '')} | {h.get('section', '')} | {pages} | "
            f"Scope: {h.get('effective_scope', '')})"
        )
        context_blocks.append(f"{header}\\n{sanitize_chunk_text(h['text'])}")
    context = "\\n\\n".join(context_blocks)
    user_msg = f"Context:\\n{context}\\n\\nQuestion:\\n{query}"
    return (
        f"<|im_start|>system\\n{SYSTEM_PROMPT}<|im_end|>\\n"
        f"<|im_start|>user\\n{user_msg}<|im_end|>\\n"
        f"<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
    )'''
    elif model_key == "gemma4":
        title = "04 — Run Gemma 4 E4B-IT Hybrid RAG & 50-Question Batch Evaluation (Botobot / Group 6)"
        model_id = "google/gemma-4-E4B-it"
        model_slug = "gemma4"
        adapter_name = "gemma4_e4b_lora"
        block_16bit_vram = 20  # Gemma 4 16-bit (~14.9 GB) OOMs on T4 16 GB; needs L4 24 GB+
        prune_attrs = '["vision_tower", "audio_tower", "embed_vision", "embed_audio"]'
        eos_expr = "[1, 106]"
        prompt_builder = '''def sanitize_chunk_text(text: str) -> str:
    clean_lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("|") and not re.search(r"[A-Za-z0-9]", s):
            continue
        clean_lines.append(ln)
    return "\\n".join(clean_lines)

def build_prompt(hits, query: str) -> str:
    context_blocks = []
    for i, h in enumerate(hits, 1):
        p_start, p_end = h.get("page_range", [0, 0])
        pages = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}-{p_end}"
        header = (
            f"[{i}] (chunk_id={h['chunk_id']} | Source: {h['source_file']} | "
            f"{h.get('article', '')} | {h.get('section', '')} | {pages} | "
            f"Scope: {h.get('effective_scope', '')})"
        )
        context_blocks.append(f"{header}\\n{sanitize_chunk_text(h['text'])}")
    context = "\\n\\n".join(context_blocks)
    user_msg = f"Context:\\n{context}\\n\\nQuestion:\\n{query}"
    return (
        f"<|turn>system\\n{SYSTEM_PROMPT}<turn|>\\n"
        f"<|turn>user\\n{user_msg}<turn|>\\n"
        f"<|turn>model\\n"
    )'''
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    cells = [
        md_cell(
            f"# {title}\n\n"
            "**Project:** Mapúa University AI3 Machine Project — Philippine Voting Process Helper NLP (`Botobot / Group 6`)  \n"
            f"**Generator Model:** `{model_id}` (+ optional LoRA adapter `{adapter_name}`)  \n"
            "**Retriever:** Hybrid `BAAI/bge-m3` (`faiss.IndexFlatIP(1024)`) + `BM25Okapi` fused via **RRF (`k=60`)** + optional Stage-2 `BAAI/bge-reranker-v2-m3` (`Top-20 → Top-5`)  \n"
            "**Capabilities:** Interactive `ipywidgets` chat UI (Cell 7) + Frozen Top-5 50-question batch evaluation export (Cells 8–10)",
            f"{model_key}_rn_hdr",
        ),
        code_cell(
            """# @title Cell 1: Install Dependencies
!pip -q install -U "transformers>=5.5.0" accelerate peft bitsandbytes faiss-cpu rank-bm25 ipywidgets mlflow
""",
            f"{model_key}_rn_c1",
        ),
        code_cell(
            f"""# @title Cell 2: Upload Files (Colab Web Primary / Drive Fallback), Config & GPU Guard
import json
import os
import zipfile
from pathlib import Path
import torch

# --- Top-Level Experiment Switches ---
MODEL_ID = "{model_id}"
MODEL_SLUG = "{model_slug}"
INPUT_MODE = os.environ.get("AI3_INPUT_MODE", "upload").lower()         # "upload" (Colab Web primary), "drive" (fallback), or "local"
PRECISION = os.environ.get("AI3_PRECISION", "8bit").lower()             # "8bit" or "16bit"
USE_LORA = os.environ.get("AI3_USE_LORA", "1") == "1"
USE_RERANKER = os.environ.get("AI3_USE_RERANKER", "1") == "1"
ADAPTER_TAG = os.environ.get("AI3_ADAPTER_TAG", "_8bit")
AUTO_DOWNLOAD = os.environ.get("AI3_AUTO_DOWNLOAD", "1") == "1"         # auto-download predictions JSONL in upload mode

INDEX_FILES = {{"bge_m3_embeddings.npy", "bm25_tokens.json", "chunks_index.jsonl", "index_manifest.json"}}
EVAL_FILES = {{"test_100_questions.jsonl", "frozen_top5_cache_100.jsonl", "test_50_questions.jsonl", "frozen_top5_cache.jsonl"}}
ADAPTER_FILES = {{
    "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md", "train_metrics.json",
}}

def _route_runner_file(fname: str, raw_bytes: bytes, base_dir: Path, adapter_dir: Path):
    name = Path(fname).name
    if name.lower().endswith(".zip"):
        tmp_zip = Path("/tmp") / name
        tmp_zip.write_bytes(raw_bytes)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = Path(member.filename)
                leaf = rel.name
                if leaf in INDEX_FILES:
                    dest = base_dir / "data" / "index" / leaf
                elif leaf in EVAL_FILES:
                    dest = base_dir / "data" / "eval" / leaf
                elif leaf in ADAPTER_FILES:
                    dest = adapter_dir / leaf
                else:
                    dest = base_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member.filename))
        tmp_zip.unlink(missing_ok=True)
    elif name in INDEX_FILES:
        dest = base_dir / "data" / "index" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
    elif name in EVAL_FILES:
        dest = base_dir / "data" / "eval" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
    elif name in ADAPTER_FILES:
        dest = adapter_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
    else:
        dest = base_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)

# --- Storage Root: Upload-First (Colab Web), Google Drive as Fallback ---
USING_DRIVE = False
if os.environ.get("AI3_BASE_DIR"):
    BASE_DIR = Path(os.environ["AI3_BASE_DIR"])
elif INPUT_MODE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
    USING_DRIVE = True
else:
    BASE_DIR = Path("/content/AI_3_BotoGuard")
    default_adapter_dir = BASE_DIR / "adapters" / f"{adapter_name}{{ADAPTER_TAG}}"
    index_ready = all((BASE_DIR / "data" / "index" / f).exists() for f in ("bge_m3_embeddings.npy", "bm25_tokens.json", "chunks_index.jsonl"))
    adapter_ready = (not USE_LORA) or (default_adapter_dir / "adapter_config.json").exists()
    if INPUT_MODE == "upload" and not (index_ready and adapter_ready):
        try:
            from google.colab import files
            bundle_num = 3 if MODEL_SLUG == "qwen35" else 4
            print(
                f"Upload `colab_upload/bundles/0{{bundle_num}}_{{MODEL_SLUG}}_rag_upload.zip` "
                f"OR select all files from `colab_upload/0{{bundle_num}}_.../` "
                "(cancel upload to fall back to Google Drive):"
            )
            uploaded = files.upload()
            if uploaded:
                for fname, raw_bytes in uploaded.items():
                    _route_runner_file(fname, raw_bytes, BASE_DIR, default_adapter_dir)
                print(f"[OK] Staged {{len(uploaded)}} uploaded item(s) into {{BASE_DIR}}")
            else:
                raise RuntimeError("No files uploaded")
        except Exception as exc:
            print(f"[INFO] Upload skipped/unavailable ({{exc}}); falling back to Google Drive...")
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
                USING_DRIVE = True
            except Exception as d_exc:
                print(f"[WARN] Drive fallback unavailable ({{d_exc}}); using local {{BASE_DIR}}")

INDEX_DIR = BASE_DIR / "data" / "index"
EVAL_DIR = BASE_DIR / "data" / "eval"
ADAPTER_DIR = BASE_DIR / "adapters" / f"{adapter_name}{{ADAPTER_TAG}}"
if not ADAPTER_DIR.exists() and (BASE_DIR / "adapters" / "{adapter_name}").exists():
    ADAPTER_DIR = BASE_DIR / "adapters" / "{adapter_name}"
OUTPUT_DIR = BASE_DIR / "eval_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- GPU Auto-Guard ---
assert torch.cuda.is_available(), "CUDA GPU is required. Select a T4 or L4 runtime."
GPU_SKU = torch.cuda.get_device_name(0)
MAJOR, MINOR = torch.cuda.get_device_capability(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

if MAJOR >= 8:
    COMPUTE_DTYPE = torch.bfloat16
else:
    COMPUTE_DTYPE = torch.float16
ATTN_IMPL = None if "gemma-4" in MODEL_ID.lower() else "sdpa"

if PRECISION == "16bit" and VRAM_GB < {block_16bit_vram}:
    raise RuntimeError(
        f"{{MODEL_ID}} in 16-bit requires >= {block_16bit_vram} GB VRAM (detected {{VRAM_GB:.1f}} GB on {{GPU_SKU}}). "
        "Switch to PRECISION='8bit' on T4 or use an L4 (24 GB) runtime."
    )

UNLOAD_RETRIEVER_BEFORE_GEN = (VRAM_GB < 20) or (PRECISION == "16bit" and VRAM_GB < 28)

print(json.dumps({{
    "model_id": MODEL_ID,
    "precision": PRECISION,
    "use_lora": USE_LORA,
    "use_reranker": USE_RERANKER,
    "unload_retriever_before_gen": UNLOAD_RETRIEVER_BEFORE_GEN,
    "gpu_sku": GPU_SKU,
    "vram_gb": round(VRAM_GB, 2),
    "compute_dtype": str(COMPUTE_DTYPE),
    "base_dir": str(BASE_DIR),
}}, indent=2))
""",
            f"{model_key}_rn_c2",
        ),
        code_cell(
            """# @title Cell 3: Load Pre-Built Hybrid Index (FAISS Dense + BM25 Lexical)
import re
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

LEGAL_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

def tokenize_legal(text: str):
    return LEGAL_TOKEN_RE.findall(text.lower())

emb_path = INDEX_DIR / "bge_m3_embeddings.npy"
bm25_path = INDEX_DIR / "bm25_tokens.json"
chunks_path = INDEX_DIR / "chunks_index.jsonl"

assert emb_path.exists() and bm25_path.exists() and chunks_path.exists(), (
    f"Missing hybrid index files in {INDEX_DIR}. Upload data/index/ to Drive first."
)

embeddings = np.load(emb_path).astype("float32")
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

bm25_corpus = json.loads(bm25_path.read_text(encoding="utf-8"))
bm25 = BM25Okapi(bm25_corpus)

chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]

assert index.ntotal == len(chunks) == len(bm25_corpus) == 551, (
    f"Index mismatch: faiss={index.ntotal}, chunks={len(chunks)}, bm25={len(bm25_corpus)}"
)
print(f"Hybrid Index ready: {index.ntotal} chunks | dim={embeddings.shape[1]}")
""",
            f"{model_key}_rn_c3",
        ),
        code_cell(
            """# @title Cell 4: Load Query Embedder (BAAI/bge-m3) & Optional Stage-2 Reranker
import gc
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

EMBED_MODEL_ID = "BAAI/bge-m3"
RERANK_MODEL_ID = "BAAI/bge-reranker-v2-m3"
RETRIEVER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
embed_model = AutoModel.from_pretrained(EMBED_MODEL_ID, dtype=COMPUTE_DTYPE).to(RETRIEVER_DEVICE)
embed_model.eval()

rerank_tokenizer = None
rerank_model = None
if USE_RERANKER:
    rerank_tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL_ID)
    rerank_model = AutoModelForSequenceClassification.from_pretrained(
        RERANK_MODEL_ID, dtype=COMPUTE_DTYPE
    ).to(RETRIEVER_DEVICE)
    rerank_model.eval()

def encode_query(query: str) -> np.ndarray:
    enc = embed_tokenizer(
        [query], padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(embed_model.device)
    with torch.no_grad():
        out = embed_model(**enc)
        cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
    return cls_emb.float().cpu().numpy()

def unload_retriever():
    global embed_model, rerank_model
    if embed_model is not None:
        del embed_model
        embed_model = None
    if rerank_model is not None:
        del rerank_model
        rerank_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Retriever models unloaded from GPU.")

print(f"Embedder loaded on {RETRIEVER_DEVICE} | Reranker enabled: {USE_RERANKER}")
""",
            f"{model_key}_rn_c4",
        ),
        code_cell(
            f"""# @title Cell 5: Load Generator Model (16-bit vs 8-bit + Optional LoRA)
import logging
from transformers import AutoModelForImageTextToText, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

if UNLOAD_RETRIEVER_BEFORE_GEN and not (EVAL_DIR / "test_50_questions.jsonl").exists():
    print("[INFO] Keeping retriever loaded for interactive chat; batch eval Cell 9 will offload if needed.")

gen_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if gen_tokenizer.pad_token is None:
    gen_tokenizer.pad_token = gen_tokenizer.eos_token

if PRECISION == "8bit":
    quant_config = BitsAndBytesConfig(load_in_8bit=True)
else:
    quant_config = None

load_kwargs = dict(
    quantization_config=quant_config,
    dtype=COMPUTE_DTYPE,
    device_map="auto",
)
if ATTN_IMPL is not None:
    load_kwargs["attn_implementation"] = ATTN_IMPL

try:
    gen_model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **load_kwargs)
except Exception:
    gen_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

# Freeze/skip unused multimodal towers during text-only RAG inference
for attr in {prune_attrs}:
    mod = getattr(gen_model, attr, None)
    if mod is not None:
        for p in mod.parameters():
            p.requires_grad = False

if USE_LORA:
    assert ADAPTER_DIR.exists(), f"LoRA adapter not found at {{ADAPTER_DIR}}. Run trainer notebook first or set USE_LORA=False."
    gen_model = PeftModel.from_pretrained(gen_model, str(ADAPTER_DIR))
    if PRECISION == "16bit":
        gen_model = gen_model.merge_and_unload()
        print("Merged LoRA adapter into 16-bit base weights for zero-overhead latency.")
    else:
        print("Attached LoRA adapter onto 8-bit quantized base weights.")

gen_model.eval()
gen_model.config.use_cache = True
if hasattr(gen_model.config, "text_config") and gen_model.config.text_config is not None:
    gen_model.config.text_config.use_cache = True

print(f"Generator ready: {{MODEL_ID}} ({{PRECISION}}, USE_LORA={{USE_LORA}}) | VRAM={{torch.cuda.memory_allocated() / (1024**2):.1f}} MiB")
""",
            f"{model_key}_rn_c5",
        ),
        code_cell(
            f"""# @title Cell 6: Hybrid retrieve(), Standardized System Prompt, build_prompt() & answer()
import time

ABSTENTION_TEXT = (
    "I cannot answer this based on the provided 1987 Philippine Constitution "
    "and COMELEC Resolutions No. 11076 and No. 11086."
)

SYSTEM_PROMPT = \"\"\"You are a precise Philippine election law and COMELEC operations assistant.
Answer strictly from the provided Top-5 context excerpts (from the 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086 governing the 12 May 2025 National, Local, and BARMM Parliamentary Elections).
Rules:
1. Always cite the exact source document, Article/Section/Annex/Form number, and inline chunk marker [1]–[5] (e.g., "...90 days before election day [1] (COMELEC Res. No. 11086, SEC. 2).").
2. Preserve all exact numbers, peso amounts, percentages, deadlines, and form codes verbatim.
3. Match the user's language (English or Filipino/Taglish) and keep answers concise (3–6 sentences or short bullets; do not copy entire raw tables unless asked).
4. Before answering, verify that the Top-5 context directly answers the exact question and scope. If the context does not contain the answer or only discusses a different topic or year, respond ONLY with: "I cannot answer this based on the provided 1987 Philippine Constitution and COMELEC Resolutions No. 11076 and No. 11086." Do not fabricate rules, dates, or citations.\"\"\"

EOS_IDS = {eos_expr}

def retrieve(query: str, k: int = 5, candidate_k: int = 20, use_reranker: bool = USE_RERANKER, rrf_k: int = 60):
    assert embed_model is not None, "Embedder is unloaded. Reload Cell 4 or pass frozen_hits."
    q_emb = encode_query(query)
    dense_scores, dense_idxs = index.search(q_emb, candidate_k)
    dense_map = {{int(idx): float(sc) for idx, sc in zip(dense_idxs[0], dense_scores[0]) if idx >= 0}}

    bm25_scores = bm25.get_scores(tokenize_legal(query))
    bm25_top = np.argsort(bm25_scores)[::-1][:candidate_k]

    rrf = {{}}
    for rank, idx in enumerate(dense_idxs[0], 1):
        if idx >= 0:
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_top, 1):
        if bm25_scores[int(idx)] > 0:
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    candidates = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
    hits = []
    for idx, rrf_score in candidates:
        rec = dict(chunks[idx])
        rec["dense_score"] = dense_map.get(idx, 0.0)
        rec["bm25_score"] = float(bm25_scores[idx])
        rec["rrf_score"] = float(rrf_score)
        rec["rerank_score"] = None
        hits.append(rec)

    if use_reranker and rerank_model is not None and hits:
        pairs = [[query, h["text"]] for h in hits]
        enc = rerank_tokenizer(
            pairs, padding=True, truncation=True, max_length=1024, return_tensors="pt"
        ).to(rerank_model.device)
        with torch.no_grad():
            logits = rerank_model(**enc).logits.squeeze(-1).float().cpu().tolist()
        if isinstance(logits, float):
            logits = [logits]
        for h, sc in zip(hits, logits):
            h["rerank_score"] = float(sc)
        hits.sort(key=lambda x: x["rerank_score"], reverse=True)

    return hits[:k]

{prompt_builder}

def is_abstention(text: str) -> bool:
    low = text.lower()
    markers = [
        "cannot answer this based on the provided",
        "cannot provide",
        "not covered by the provided",
        "outside the documented scope",
        "does not specify",
        "not specified in the provided",
        "not mentioned in the provided",
        "no information",
        "hindi saklaw ng",
        "hindi nabanggit",
        "wala sa ibinigay na",
    ]
    return any(m in low for m in markers)

def answer(
    query: str,
    k: int = 5,
    min_dense_score: float = 0.42,
    min_rerank_logit: float = -2.0,
    use_reranker: bool = USE_RERANKER,
    frozen_hits=None,
    max_new_tokens: int = 320,
    enable_retrieval_gate: bool = True,
):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    hits = frozen_hits if frozen_hits is not None else retrieve(query, k=k, use_reranker=use_reranker)
    max_dense = max((h.get("dense_score", 0.0) for h in hits), default=0.0)
    rerank_vals = [h["rerank_score"] for h in hits if h.get("rerank_score") is not None]
    max_rerank = max(rerank_vals) if rerank_vals else None

    # Reranker-primary abstention gate (falls back to dense threshold only when reranker is off)
    gate_triggered = (not hits) or (
        enable_retrieval_gate and (
            (max_rerank < min_rerank_logit) if max_rerank is not None else (max_dense < min_dense_score)
        )
    )
    if gate_triggered:
        latency_s = time.perf_counter() - t0
        telemetry = {{
            "latency_s": round(latency_s, 3),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "prompt_tokens": 0,
            "gen_tokens": 0,
            "max_dense_score": round(max_dense, 4),
            "max_rerank_score": round(max_rerank, 4) if max_rerank is not None else None,
            "abstained": True,
            "abstention_source": "retrieval_gate",
        }}
        return ABSTENTION_TEXT, hits, telemetry

    prompt = build_prompt(hits, query)
    inputs = gen_tokenizer(prompt, return_tensors="pt").to(gen_model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        out_ids = gen_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            eos_token_id=EOS_IDS,
            pad_token_id=gen_tokenizer.pad_token_id,
        )

    gen_ids = out_ids[0][prompt_tokens:]
    reply = gen_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    latency_s = time.perf_counter() - t0
    model_abst = is_abstention(reply)
    telemetry = {{
        "latency_s": round(latency_s, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "prompt_tokens": prompt_tokens,
        "gen_tokens": int(gen_ids.shape[0]),
        "max_dense_score": round(max_dense, 4),
        "max_rerank_score": round(max_rerank, 4) if max_rerank is not None else None,
        "abstained": model_abst,
        "abstention_source": "model" if model_abst else "none",
    }}
    return reply, hits, telemetry

print("RAG pipeline functions ready.")
""",
            f"{model_key}_rn_c6",
        ),
        code_cell(
            """# @title Cell 7: Interactive ipywidgets Chat UI (Upgraded from Sample Notebook)
import ipywidgets as widgets
from IPython.display import display

out = widgets.Output()
inp = widgets.Text(
    placeholder="Ask about Philippine voting rules (English or Taglish)...",
    description="You:",
    layout=widgets.Layout(width="75%"),
)
btn = widgets.Button(description="Send", button_style="primary")
min_rerank_slider = widgets.FloatSlider(
    value=-2.0, min=-5.0, max=0.0, step=0.1,
    description="min_rerank:", readout_format=".1f",
    layout=widgets.Layout(width="45%"),
)
rerank_chk = widgets.Checkbox(value=USE_RERANKER, description="Use bge-reranker-v2-m3")

def on_submit(_):
    q = inp.value.strip()
    if not q:
        return
    inp.value = ""
    reply, hits, tel = answer(
        q, k=5, min_rerank_logit=float(min_rerank_slider.value), use_reranker=bool(rerank_chk.value)
    )
    with out:
        print(f"You: {q}\\n")
        print(f"Assistant: {reply}\\n")
        print(
            f"[Telemetry] Latency: {tel['latency_s']:.2f}s | Peak VRAM: {tel['peak_vram_mib']:.1f} MiB | "
            f"Tokens: {tel['prompt_tokens']} in / {tel['gen_tokens']} out | Abstained: {tel['abstained']} ({tel['abstention_source']})"
        )
        print("Top-5 Retrieved Sources:")
        for i, h in enumerate(hits, 1):
            p0, p1 = h.get("page_range", [0, 0])
            rr = f" rerank={h['rerank_score']:.2f}" if h.get("rerank_score") is not None else ""
            print(f"  [{i}] {h['chunk_id']} | {h['source_file']} | {h.get('section', '')} | pp.{p0}-{p1} | dense={h['dense_score']:.3f} rrf={h['rrf_score']:.4f}{rr}")
        print("\\n" + "-" * 90 + "\\n")

inp.on_submit(on_submit)
btn.on_click(on_submit)

display(widgets.HBox([inp, btn]))
display(widgets.HBox([min_rerank_slider, rerank_chk]))
display(out)
""",
            f"{model_key}_rn_c7",
        ),
        code_cell(
            """# @title Cell 8: Generate or Load Frozen Top-5 Retrieval Cache (100 Unseen Questions, 50-Q Fallback)
if (EVAL_DIR / "test_100_questions.jsonl").exists():
    test_q_path = EVAL_DIR / "test_100_questions.jsonl"
    cache_path = EVAL_DIR / "frozen_top5_cache_100.jsonl"
else:
    test_q_path = EVAL_DIR / "test_50_questions.jsonl"
    cache_path = EVAL_DIR / "frozen_top5_cache.jsonl"

if not test_q_path.exists():
    print(f"[INFO] {test_q_path} not found yet. Upload test_100_questions.jsonl (or test_50_questions.jsonl) before running batch eval.")
    frozen_records = []
elif cache_path.exists():
    frozen_records = [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded existing frozen Top-5 cache: {len(frozen_records)} questions from {cache_path}")
else:
    test_questions = [json.loads(l) for l in test_q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_records = []
    t_ret = time.perf_counter()
    for i, item in enumerate(test_questions, 1):
        hits = retrieve(item["question"], k=5, use_reranker=USE_RERANKER)
        frozen_records.append({**item, "frozen_top5_hits": hits})
        if i % 20 == 0 or i == len(test_questions):
            print(f"Retrieved & reranked {i}/{len(test_questions)} queries ({time.perf_counter() - t_ret:.1f}s)", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for rec in frozen_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
    print(f"Generated and saved frozen Top-5 cache ({len(frozen_records)} queries) to {cache_path}")
    if not USING_DRIVE and AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(cache_path))
            print(f"[OK] Downloaded {cache_path.name} — reuse this exact cache in other Colab tabs for byte-identical Top-5 contexts.")
        except Exception:
            pass
""",
            f"{model_key}_rn_c8",
        ),
        code_cell(
            """# @title Cell 9: 100-Question Batch Evaluation Runner (Live Per-Question Q&A + Metrics Output)
out_jsonl = OUTPUT_DIR / f"{MODEL_SLUG}_{PRECISION}_preds.jsonl"
out_csv = OUTPUT_DIR / f"{MODEL_SLUG}_{PRECISION}_per_question_metrics.csv"

def _score_key_facts(ans_text: str, key_facts):
    if not key_facts:
        return 0, 0
    low = ans_text.lower()
    matched = sum(1 for grp in key_facts if any(alias.lower() in low for alias in grp))
    return matched, len(key_facts)

if not frozen_records:
    print("[SKIP] No frozen_records loaded in Cell 8.")
else:
    if UNLOAD_RETRIEVER_BEFORE_GEN:
        unload_retriever()

    # 1-query CUDA warmup (excluded from timing) so Query 1 does not skew latency
    print("Running 1-query CUDA warmup...", flush=True)
    _ = answer(frozen_records[0]["question"], k=5, frozen_hits=frozen_records[0]["frozen_top5_hits"], max_new_tokens=16)

    print(
        f"\\nStarting {len(frozen_records)}-question evaluation ({MODEL_ID} | {PRECISION} | USE_LORA={USE_LORA} | {GPU_SKU})",
        flush=True,
    )
    print("=" * 112, flush=True)

    results = []
    t_batch = time.perf_counter()
    for idx, rec in enumerate(frozen_records, 1):
        hits = rec["frozen_top5_hits"]
        reply, _, tel = answer(rec["question"], k=5, frozen_hits=hits)
        gold_ids = rec.get("gold_chunk_ids", [])
        gold_set = set(gold_ids)
        ret_ids = [h["chunk_id"] for h in hits]
        rel_hits = sum(1 for cid in ret_ids if cid in gold_set)
        gold_rank = next((i + 1 for i, cid in enumerate(ret_ids) if cid in gold_set), None)
        p_at_5 = round(rel_hits / 5.0, 4) if rec.get("is_answerable", True) else None
        r_at_5 = round(rel_hits / max(len(gold_set), 1), 4) if rec.get("is_answerable", True) else None
        kf_matched, kf_total = _score_key_facts(reply, rec.get("key_facts", []))

        row = {
            "id": rec.get("id", f"q_{idx:03d}"),
            "question": rec["question"],
            "language": rec.get("language", "en"),
            "is_answerable": bool(rec.get("is_answerable", True)),
            "category": rec.get("category", ""),
            "ground_truth": rec.get("ground_truth", ""),
            "key_facts": rec.get("key_facts", []),
            "gold_chunk_ids": gold_ids,
            "retrieved_chunk_ids": ret_ids,
            "retrieved_contexts": [h["text"] for h in hits],
            "gold_rank": gold_rank,
            "p_at_5": p_at_5,
            "r_at_5": r_at_5,
            "kf_matched": kf_matched,
            "kf_total": kf_total,
            "max_dense_score": tel["max_dense_score"],
            "max_rerank_score": tel["max_rerank_score"],
            "answer": reply,
            "abstained": tel["abstained"],
            "abstention_source": tel["abstention_source"],
            "latency_s": tel["latency_s"],
            "peak_vram_mib": tel["peak_vram_mib"],
            "prompt_tokens": tel["prompt_tokens"],
            "gen_tokens": tel["gen_tokens"],
            "gpu_sku": GPU_SKU,
            "precision": PRECISION,
            "use_lora": USE_LORA,
            "model_id": MODEL_ID,
        }
        results.append(row)

        rr_str = f"{tel['max_rerank_score']:+.2f}" if tel["max_rerank_score"] is not None else " n/a"
        kf_str = f"{kf_matched}/{kf_total}" if row["is_answerable"] else "UNANS"
        rk_str = str(gold_rank) if gold_rank is not None else "-"
        print(
            f"[{idx:3d}/{len(frozen_records)}] {row['id']:<4} | {row['language']:<2} | {row['category']:<28} | "
            f"rk={rk_str:<2} | kf={kf_str:<5} | abst={str(row['abstained']):<5}({row['abstention_source'][:4]}) | "
            f"rr={rr_str} | {tel['latency_s']:5.1f}s | {tel['gen_tokens']:3d} tok",
            flush=True,
        )
        print(f"  Q: {row['question']}", flush=True)
        print(f"  A: {reply}", flush=True)
        print("-" * 112, flush=True)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    print(f"Finished {len(results)} queries in {(time.perf_counter() - t_batch)/60:.1f} min -> {out_jsonl}", flush=True)
""",
            f"{model_key}_rn_c9",
        ),
        code_cell(
            """# @title Cell 10: Aggregate Scorecard + Full 100-Question Q&A & Metrics Table + Export
import re
import pandas as pd
from IPython.display import display

if not out_jsonl.exists():
    print("[INFO] Run Cell 9 first once data/eval/test_100_questions.jsonl is uploaded.")
else:
    preds = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_rows = [p for p in preds if p["is_answerable"]]
    unans_rows = [p for p in preds if not p["is_answerable"]]

    correct_abst = sum(1 for p in unans_rows if p["abstained"]) / max(len(unans_rows), 1)
    model_only_abst = sum(1 for p in unans_rows if p.get("abstention_source") == "model") / max(len(unans_rows), 1)
    false_abst = sum(1 for p in ans_rows if p["abstained"]) / max(len(ans_rows), 1)
    lat_all = [p["latency_s"] for p in preds]
    lat_ans = [p["latency_s"] for p in ans_rows]
    max_vram = max((p["peak_vram_mib"] for p in preds), default=0.0)

    p5_vals = [p["p_at_5"] for p in ans_rows if p.get("p_at_5") is not None]
    r5_vals = [p["r_at_5"] for p in ans_rows if p.get("r_at_5") is not None]
    kf_exact = sum(1 for p in ans_rows if p.get("kf_total", 0) > 0 and p.get("kf_matched", 0) == p.get("kf_total", 0)) / max(len(ans_rows), 1)
    kf_micro = sum(p.get("kf_matched", 0) for p in ans_rows) / max(sum(p.get("kf_total", 0) for p in ans_rows), 1)

    inline_re = re.compile(r"\\[[1-5]\\]")
    legal_re = re.compile(r"(SEC\\.|SECTION|Article|Annex|CEF|Resolution|Constitution)", re.IGNORECASE)
    inline_cov = sum(1 for p in ans_rows if not p["abstained"] and inline_re.search(p["answer"])) / max(len(ans_rows), 1)
    legal_cov = sum(1 for p in ans_rows if not p["abstained"] and legal_re.search(p["answer"])) / max(len(ans_rows), 1)

    summary = {
        "output_file": str(out_jsonl),
        "model_id": MODEL_ID,
        "precision": PRECISION,
        "use_lora": USE_LORA,
        "gpu_sku": GPU_SKU,
        "total_questions": len(preds),
        "answerable_count": len(ans_rows),
        "unanswerable_count": len(unans_rows),
        "precision_at_5": round(float(np.mean(p5_vals)), 4) if p5_vals else None,
        "recall_at_5": round(float(np.mean(r5_vals)), 4) if r5_vals else None,
        "key_facts_exact_match": round(kf_exact, 4),
        "key_facts_micro_recall": round(kf_micro, 4),
        "correct_abstention_rate_system": round(correct_abst, 4),
        "correct_abstention_rate_model_only": round(model_only_abst, 4),
        "false_abstention_rate": round(false_abst, 4),
        "avg_latency_all_s": round(float(np.mean(lat_all)), 3),
        "avg_latency_ans_s": round(float(np.mean(lat_ans)), 3),
        "p95_latency_all_s": round(float(np.percentile(lat_all, 95)), 3),
        "max_peak_vram_mib": round(max_vram, 1),
        "legal_citation_rate": round(legal_cov, 4),
        "inline_citation_rate": round(inline_cov, 4),
    }
    print("=== AGGREGATE RUN SCORECARD ===")
    print(json.dumps(summary, indent=2))

    # Build transparent 100-row per-question Q&A + metrics table (full question & full answer visible)
    table_rows = []
    for p in preds:
        table_rows.append({
            "id": p["id"],
            "lang": p.get("language", ""),
            "answerable": p["is_answerable"],
            "category": p.get("category", ""),
            "question": p["question"],
            "answer": p["answer"],
            "gold_rank": p.get("gold_rank"),
            "P@5": p.get("p_at_5"),
            "R@5": p.get("r_at_5"),
            "key_facts": f"{p.get('kf_matched', 0)}/{p.get('kf_total', 0)}" if p["is_answerable"] else "N/A",
            "inline_cite": bool(inline_re.search(p["answer"])),
            "abstained": p["abstained"],
            "abst_src": p.get("abstention_source", ""),
            "max_rerank": p.get("max_rerank_score"),
            "latency_s": p["latency_s"],
            "gen_tok": p["gen_tokens"],
        })
    df_q = pd.DataFrame(table_rows)
    df_q.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\\nSaved full per-question Q&A + metrics table ({len(df_q)} rows) -> {out_csv}")

    pd.set_option("display.max_rows", 120)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", None)
    display(df_q)

    if not USING_DRIVE and AUTO_DOWNLOAD:
        try:
            from google.colab import files
            files.download(str(out_jsonl))
            files.download(str(out_csv))
        except Exception as exc:
            print(f"[INFO] Browser auto-download skipped ({exc}); download manually from {OUTPUT_DIR}")
""",
            f"{model_key}_rn_c10",
        ),
        code_cell(TRACKING_CELL_RUNNER, f"{model_key}_rn_c11"),
    ]
    return make_notebook(cells, gpu_type="L4")


def build_eval_notebook() -> Dict[str, Any]:
    """Build Notebook 05: Full AI3 Evaluation Suite (Per-Question Metrics, RAGAS, LLM-as-a-Judge, Human Validation)."""
    cells = [
        md_cell(
            "# 05 — AI3 Evaluation Suite: Per-Question Scorecard, RAGAS, LLM-as-a-Judge & Human Validation (Botobot / Group 6)\n\n"
            "**Course Standard:** Mapúa University AI3 Machine Project (`50` unseen questions: `40` answerable / `10` unanswerable, `Top-K = 5`)  \n"
            "**Metrics Computed:**\n"
            "- **Retrieval:** `Precision@5`, `Recall@5`, `MRR@5` (plus per-question `gold_rank`)\n"
            "- **RAGAS (`40` answerable only):** `Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`, `Answer Correctness`\n"
            "- **LLM-as-a-Judge (`1–5` rubric, independent judge):** `Completeness`, `Clarity and Coherence` + per-question rationales\n"
            "- **Hallucination & Efficiency:** `Correct Abstention Rate` (System & Model-Only), `False Abstention Rate`, `Average / P95 Latency`, `Peak VRAM`\n"
            "- **Human Validation:** Blinded `>= 20%` (`16` questions) Excel export + weighted Cohen's κ agreement\n"
            "- **Transparency:** Displays **every test question side-by-side with its ground truth, model answer, and all per-question metrics**.",
            "eval_hdr",
        ),
        code_cell(
            """# @title Cell 1: Install Evaluation Dependencies
!pip -q install -U ragas datasets pandas openpyxl scikit-learn google-genai openai matplotlib mlflow
""",
            "eval_c1",
        ),
        code_cell(
            """# @title Cell 2: Upload Prediction Files (*_preds.jsonl) & Configure Independent Judge
import json
import os
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display

# --- Config Switches ---
INPUT_MODE = os.environ.get("AI3_INPUT_MODE", "upload").lower()   # "upload" (Colab Web primary) or "drive" (fallback)
JUDGE_PROVIDER = os.environ.get("AI3_JUDGE_PROVIDER", "gemini").lower()  # "gemini" or "openai" (NEVER Qwen/Gemma)
GEMINI_MODEL = os.environ.get("AI3_GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = os.environ.get("AI3_OPENAI_MODEL", "gpt-4o-mini")
AUTO_DOWNLOAD = os.environ.get("AI3_AUTO_DOWNLOAD", "1") == "1"

# Paste your independent judge API key here (or set Colab Secrets GEMINI_API_KEY / OPENAI_API_KEY)
API_KEY = os.environ.get("GEMINI_API_KEY" if JUDGE_PROVIDER == "gemini" else "OPENAI_API_KEY", "")
if not API_KEY:
    try:
        from google.colab import userdata
        API_KEY = userdata.get("GEMINI_API_KEY" if JUDGE_PROVIDER == "gemini" else "OPENAI_API_KEY") or ""
    except Exception:
        pass

USING_DRIVE = False
if os.environ.get("AI3_BASE_DIR"):
    BASE_DIR = Path(os.environ["AI3_BASE_DIR"])
elif INPUT_MODE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
    USING_DRIVE = True
else:
    BASE_DIR = Path("/content/AI_3_BotoGuard")
    pred_dir = BASE_DIR / "eval_outputs"
    eval_dir = BASE_DIR / "data" / "eval"
    pred_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    existing_preds = sorted(pred_dir.glob("*_preds.jsonl"))
    if INPUT_MODE == "upload" and not existing_preds:
        try:
            from google.colab import files
            print("Upload 1–4 `*_preds.jsonl` files (plus `test_50_questions.jsonl` if needed, or a `.zip` bundle; cancel for Drive fallback):")
            uploaded = files.upload()
            if uploaded:
                for fname, raw in uploaded.items():
                    name = Path(fname).name
                    if name.lower().endswith(".zip"):
                        tmp = Path("/tmp") / name
                        tmp.write_bytes(raw)
                        with zipfile.ZipFile(tmp, "r") as zf:
                            for m in zf.infolist():
                                if m.is_dir():
                                    continue
                                leaf = Path(m.filename).name
                                dest = (pred_dir / leaf) if leaf.endswith("_preds.jsonl") else (eval_dir / leaf)
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                dest.write_bytes(zf.read(m.filename))
                        tmp.unlink(missing_ok=True)
                    elif name.endswith("_preds.jsonl"):
                        (pred_dir / name).write_bytes(raw)
                    else:
                        (eval_dir / name).write_bytes(raw)
                print(f"[OK] Staged {len(uploaded)} uploaded file(s).")
            else:
                raise RuntimeError("No files uploaded")
        except Exception as exc:
            print(f"[INFO] Upload skipped ({exc}); falling back to Google Drive...")
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                BASE_DIR = Path("/content/drive/MyDrive/AI_3_BotoGuard")
                USING_DRIVE = True
            except Exception as d_exc:
                print(f"[WARN] Drive fallback unavailable ({d_exc}); using {BASE_DIR}")

PRED_DIR = BASE_DIR / "eval_outputs"
EVAL_DIR = BASE_DIR / "data" / "eval"
REPORT_DIR = BASE_DIR / "eval_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

pred_files = sorted(PRED_DIR.glob("*_preds.jsonl"))
assert pred_files, f"No *_preds.jsonl files found in {PRED_DIR}. Upload at least one Runner prediction file."
print("Found prediction files:", [p.name for p in pred_files])
print(f"Judge provider: {JUDGE_PROVIDER} | API key configured: {bool(API_KEY)}")
""",
            "eval_c2",
        ),
        code_cell(
            """# @title Cell 3: Deterministic Metrics & Full 100-Question Per-Question Inspection Table
gt_path = (EVAL_DIR / "test_100_questions.jsonl") if (EVAL_DIR / "test_100_questions.jsonl").exists() else (EVAL_DIR / "test_50_questions.jsonl")
gt_map = {}
if gt_path.exists():
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gt_map[rec["id"]] = rec

inline_re = re.compile(r"\\[[1-5]\\]")
legal_re = re.compile(r"(SEC\\.|SECTION|Article|Annex|CEF|Resolution|Constitution)", re.IGNORECASE)

def eval_key_facts(ans_text: str, key_facts):
    if not key_facts:
        return 0, 0
    low = ans_text.lower()
    return sum(1 for grp in key_facts if any(a.lower() in low for a in grp)), len(key_facts)

all_per_q_rows = []
summary_rows = []

for pf in pred_files:
    run_name = pf.stem.replace("_preds", "")
    preds = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]

    for p in preds:
        gt = gt_map.get(p["id"], {})
        is_ans = bool(p.get("is_answerable", gt.get("is_answerable", True)))
        gold_ids = p.get("gold_chunk_ids") or gt.get("gold_chunk_ids", [])
        ret_ids = p.get("retrieved_chunk_ids", [])[:5]
        rel = sum(1 for cid in ret_ids if cid in set(gold_ids))
        gold_rank = next((i + 1 for i, cid in enumerate(ret_ids) if cid in set(gold_ids)), None)
        p5 = (rel / 5.0) if is_ans else np.nan
        r5 = (rel / max(len(set(gold_ids)), 1)) if is_ans else np.nan
        mrr5 = (1.0 / gold_rank) if (is_ans and gold_rank is not None) else (0.0 if is_ans else np.nan)

        kf_list = p.get("key_facts") or gt.get("key_facts", [])
        kf_m, kf_t = eval_key_facts(p["answer"], kf_list)
        kf_exact = (kf_m == kf_t) if (is_ans and kf_t > 0) else np.nan

        all_per_q_rows.append({
            "run": run_name,
            "model_id": p.get("model_id", ""),
            "precision": p.get("precision", ""),
            "gpu_sku": p.get("gpu_sku", ""),
            "id": p["id"],
            "lang": p.get("language") or gt.get("language", "en"),
            "is_answerable": is_ans,
            "category": p.get("category") or gt.get("category", ""),
            "question": p["question"],
            "ground_truth": p.get("ground_truth") or gt.get("ground_truth", ""),
            "answer": p["answer"],
            "retrieved_contexts": p.get("retrieved_contexts", []),
            "gold_rank": gold_rank,
            "P@5": p5,
            "R@5": r5,
            "MRR@5": mrr5,
            "kf_matched": kf_m,
            "kf_total": kf_t,
            "kf_exact": kf_exact,
            "legal_cite": bool(legal_re.search(p["answer"])) if is_ans and not p["abstained"] else False,
            "inline_cite": bool(inline_re.search(p["answer"])) if is_ans and not p["abstained"] else False,
            "abstained": bool(p["abstained"]),
            "abst_src": p.get("abstention_source", "none"),
            "max_rerank": p.get("max_rerank_score"),
            "latency_s": float(p["latency_s"]),
            "peak_vram_mib": float(p.get("peak_vram_mib", 0.0)),
            "gen_tokens": int(p.get("gen_tokens", 0)),
        })

df_all = pd.DataFrame(all_per_q_rows)

for run_name, grp in df_all.groupby("run", sort=False):
    ans_g = grp[grp["is_answerable"]]
    unans_g = grp[~grp["is_answerable"]]
    summary_rows.append({
        "Run": run_name,
        "GPU": grp["gpu_sku"].iloc[0],
        "P@5": round(float(ans_g["P@5"].mean()), 4),
        "R@5": round(float(ans_g["R@5"].mean()), 4),
        "MRR@5": round(float(ans_g["MRR@5"].mean()), 4),
        "KF Exact": round(float(ans_g["kf_exact"].mean()), 4),
        "KF Micro": round(float(ans_g["kf_matched"].sum() / max(ans_g["kf_total"].sum(), 1)), 4),
        "CAR (Sys)": round(float(unans_g["abstained"].mean()), 4),
        "CAR (Model)": round(float((unans_g["abst_src"] == "model").mean()), 4),
        "FAR": round(float(ans_g["abstained"].mean()), 4),
        "Legal Cite": round(float(ans_g["legal_cite"].mean()), 4),
        "Inline [1-5]": round(float(ans_g["inline_cite"].mean()), 4),
        "Avg Lat (All)": round(float(grp["latency_s"].mean()), 2),
        "Avg Lat (Ans)": round(float(ans_g["latency_s"].mean()), 2),
        "P95 Lat": round(float(np.percentile(grp["latency_s"], 95)), 2),
        "Peak VRAM (MiB)": round(float(grp["peak_vram_mib"].max()), 1),
    })

df_summary = pd.DataFrame(summary_rows)
print("=== DETERMINISTIC SCORECARD ACROSS RUNS ===")
display(df_summary)

print("\\n=== FULL PER-QUESTION Q&A & METRICS (ALL TEST QUESTIONS & ANSWERS VISIBLE) ===")
pd.set_option("display.max_rows", 150)
pd.set_option("display.max_columns", 25)
pd.set_option("display.max_colwidth", None)
display(
    df_all[[
        "run", "id", "lang", "is_answerable", "category", "question", "ground_truth", "answer",
        "gold_rank", "P@5", "R@5", "kf_matched", "kf_total", "abstained",
        "abst_src", "latency_s"
    ]]
)
""",
            "eval_c3",
        ),
        code_cell(
            """# @title Cell 4: RAGAS Evaluation (40 Answerable Questions Only — Independent Judge)
if not API_KEY:
    print("[SKIP] Set GEMINI_API_KEY or OPENAI_API_KEY in Cell 2 to run RAGAS evaluation.")
else:
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
        answer_correctness,
    )

    # Configure independent evaluator LLM + embeddings (never Qwen or Gemma)
    if JUDGE_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        eval_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=API_KEY, temperature=0)
        eval_emb = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=API_KEY)
    else:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        eval_llm = ChatOpenAI(model=OPENAI_MODEL, api_key=API_KEY, temperature=0)
        eval_emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key=API_KEY)

    ragas_metrics = [context_precision, context_recall, faithfulness, answer_relevancy, answer_correctness]
    ragas_frames = []

    for run_name, grp in df_all[df_all["is_answerable"]].groupby("run", sort=False):
        print(f"Running RAGAS on {run_name} ({len(grp)} answerable questions)...", flush=True)
        ds = Dataset.from_dict({
            "question": grp["question"].tolist(),
            "answer": grp["answer"].tolist(),
            "contexts": grp["retrieved_contexts"].tolist(),
            "ground_truth": grp["ground_truth"].tolist(),
        })
        res = ragas_evaluate(ds, metrics=ragas_metrics, llm=eval_llm, embeddings=eval_emb)
        rdf = res.to_pandas()
        rdf["run"] = run_name
        rdf["id"] = grp["id"].values
        ragas_frames.append(rdf[["run", "id", "context_precision", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness"]])

    df_ragas = pd.concat(ragas_frames, ignore_index=True)
    df_all = df_all.merge(df_ragas, on=["run", "id"], how="left")
    print("\\n=== RAGAS SUMMARY (40 ANSWERABLE QUESTIONS) ===")
    display(df_ragas.groupby("run")[["context_precision", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness"]].mean().round(4))
""",
            "eval_c4",
        ),
        code_cell(
            """# @title Cell 5: Independent LLM-as-a-Judge (Completeness & Clarity/Coherence, 1–5 Rubric)
JUDGE_PROMPT_TEMPLATE = \"\"\"You are an impartial Philippine election-law evaluator grading a RAG chatbot response (English or Filipino/Taglish).
Score strictly on a 1–5 integer scale for:
1. completeness (1-5): Does the answer cover all essential facts, numbers, dates, and citations from the Ground Truth?
2. clarity_coherence (1-5): Is the answer well-organized, readable, concise, logically consistent, and in the user's language?

Return ONLY valid JSON:
{{"completeness": <int 1-5>, "clarity_coherence": <int 1-5>, "rationale": "<1-2 sentence justification>"}}

Question: {question}
Ground Truth: {ground_truth}
Chatbot Answer: {answer}
\"\"\"

if not API_KEY:
    print("[SKIP] Set GEMINI_API_KEY or OPENAI_API_KEY in Cell 2 to run LLM-as-a-Judge.")
else:
    if JUDGE_PROVIDER == "gemini":
        from google import genai
        g_client = genai.Client(api_key=API_KEY)
        def call_judge(prompt: str) -> str:
            resp = g_client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            return resp.text or "{}"
    else:
        from openai import OpenAI
        o_client = OpenAI(api_key=API_KEY)
        def call_judge(prompt: str) -> str:
            resp = o_client.chat.completions.create(
                model=OPENAI_MODEL, temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content or "{}"

    judge_rows = []
    ans_df = df_all[df_all["is_answerable"]].reset_index(drop=True)
    for idx, row in ans_df.iterrows():
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=row["question"], ground_truth=row["ground_truth"], answer=row["answer"]
        )
        raw = call_judge(prompt)
        m = re.search(r"\\{[\\s\\S]*\\}", raw)
        parsed = json.loads(m.group(0)) if m else {}
        judge_rows.append({
            "run": row["run"],
            "id": row["id"],
            "judge_completeness": parsed.get("completeness"),
            "judge_clarity": parsed.get("clarity_coherence"),
            "judge_rationale": parsed.get("rationale", ""),
        })
        if (idx + 1) % 10 == 0 or (idx + 1) == len(ans_df):
            print(f"Judged {idx + 1}/{len(ans_df)} responses", flush=True)

    df_judge = pd.DataFrame(judge_rows)
    df_all = df_all.merge(df_judge, on=["run", "id"], how="left")
    print("\\n=== LLM-AS-A-JUDGE SUMMARY (1–5 SCALE) ===")
    display(df_judge.groupby("run")[["judge_completeness", "judge_clarity"]].mean().round(3))
""",
            "eval_c5",
        ),
        code_cell(
            """# @title Cell 6: Unified Per-Question Master Scorecard (Every Question + All Metrics)
export_cols = [c for c in [
    "run", "id", "lang", "is_answerable", "category", "question", "ground_truth", "answer",
    "gold_rank", "P@5", "R@5", "MRR@5", "kf_matched", "kf_total", "kf_exact",
    "legal_cite", "inline_cite", "abstained", "abst_src", "max_rerank",
    "context_precision", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness",
    "judge_completeness", "judge_clarity", "judge_rationale",
    "latency_s", "peak_vram_mib", "gen_tokens"
] if c in df_all.columns]

df_master = df_all[export_cols].copy()
csv_out = REPORT_DIR / "per_question_full_eval.csv"
xlsx_out = REPORT_DIR / "per_question_full_eval.xlsx"
df_master.to_csv(csv_out, index=False, encoding="utf-8-sig")
df_master.to_excel(xlsx_out, index=False)

print(f"Exported full per-question master scorecard ({len(df_master)} rows) to:\\n  - {csv_out}\\n  - {xlsx_out}")
display(df_master)

if not USING_DRIVE and AUTO_DOWNLOAD:
    try:
        from google.colab import files
        files.download(str(xlsx_out))
    except Exception:
        pass
""",
            "eval_c6",
        ),
        code_cell(
            """# @title Cell 7: Blinded Human Validation Sheet (>= 20% = 16 Questions) & Cohen's Kappa
from sklearn.metrics import cohen_kappa_score

# Stratified 20-question sample (20% of 100 >= 20% AI3 minimum): 16 answerable + 4 unanswerable
SAMPLE_IDS = [
    "t01", "t02", "t04", "t06", "t14", "t18", "t27", "t37",
    "t45", "t51", "t56", "t61", "t65", "t68", "t75", "t79",
    "u01", "u05", "u11", "u15",
]
total_unique_q = max(df_all["id"].nunique(), 1)
SAMPLE_IDS = [qid for qid in SAMPLE_IDS if qid in set(df_all["id"])]

runs_sorted = sorted(df_all["run"].unique())
blind_map = {r: f"System_{chr(65 + i)}" for i, r in enumerate(runs_sorted)}
(REPORT_DIR / "blind_key_DO_NOT_SHARE_BEFORE_SCORING.json").write_text(json.dumps(blind_map, indent=2), encoding="utf-8")

hv_df = df_all[df_all["id"].isin(SAMPLE_IDS)].copy()
hv_df["blind_system"] = hv_df["run"].map(blind_map)
hv_sheet = hv_df[[
    "id", "blind_system", "lang", "is_answerable", "category", "question", "ground_truth", "answer"
]].copy()
hv_sheet["human_completeness_1to5"] = ""
hv_sheet["human_clarity_1to5"] = ""
hv_sheet["human_abstained_correct_YN"] = ""
hv_sheet["reviewer_notes"] = ""

hv_out = REPORT_DIR / "human_validation_sheet.xlsx"
hv_sheet.to_excel(hv_out, index=False)
print(f"Exported blinded human validation sheet ({len(SAMPLE_IDS)}/{total_unique_q} questions = {len(SAMPLE_IDS)/total_unique_q*100:.0f}% >= 20%) -> {hv_out}")

# Optional: Re-import scored human_validation_scored.xlsx to compute Judge vs. Human Cohen's Kappa
scored_path = REPORT_DIR / "human_validation_scored.xlsx"
if scored_path.exists() and "judge_completeness" in df_all.columns:
    inv_map = {v: k for k, v in blind_map.items()}
    hdf = pd.read_excel(scored_path)
    hdf["run"] = hdf["blind_system"].map(inv_map)
    merged = hdf.merge(df_all[["run", "id", "judge_completeness", "judge_clarity"]], on=["run", "id"], how="inner")
    merged = merged.dropna(subset=["human_completeness_1to5", "judge_completeness"])
    k_comp = cohen_kappa_score(merged["human_completeness_1to5"].astype(int), merged["judge_completeness"].astype(int), weights="quadratic")
    k_clar = cohen_kappa_score(merged["human_clarity_1to5"].astype(int), merged["judge_clarity"].astype(int), weights="quadratic")
    within1_comp = (merged["human_completeness_1to5"].astype(int) - merged["judge_completeness"].astype(int)).abs().le(1).mean()
    within1_clar = (merged["human_clarity_1to5"].astype(int) - merged["judge_clarity"].astype(int)).abs().le(1).mean()
    print(f"Human vs. Judge Agreement (n={len(merged)}):")
    print(f"  Completeness:      quadratic Cohen's kappa = {k_comp:.3f} | within +/-1 = {within1_comp*100:.1f}%")
    print(f"  Clarity/Coherence: quadratic Cohen's kappa = {k_clar:.3f} | within +/-1 = {within1_clar*100:.1f}%")
else:
    print("[INFO] After scoring human_validation_sheet.xlsx, save as human_validation_scored.xlsx in eval_reports/ and re-run Cell 7 for Cohen's kappa.")
""",
            "eval_c7",
        ),
        code_cell(
            """# @title Cell 8: 16-Bit vs. 8-Bit Quantization Delta & IEEE Markdown/LaTeX Table Export
import matplotlib.pyplot as plt

agg_cols = [c for c in [
    "P@5", "R@5", "MRR@5", "kf_exact", "context_precision", "context_recall",
    "faithfulness", "answer_relevancy", "answer_correctness",
    "judge_completeness", "judge_clarity", "latency_s", "peak_vram_mib"
] if c in df_all.columns]

ieee_rows = []
for run_name, grp in df_all.groupby("run", sort=False):
    ans_g = grp[grp["is_answerable"]]
    unans_g = grp[~grp["is_answerable"]]
    row = {"Configuration": run_name, "GPU": grp["gpu_sku"].iloc[0]}
    for col in agg_cols:
        src = grp if col in ("latency_s", "peak_vram_mib") else ans_g
        val = src[col].max() if col == "peak_vram_mib" else src[col].mean()
        row[col] = round(float(val), 4) if pd.notna(val) else None
    row["CAR"] = round(float(unans_g["abstained"].mean()), 4)
    row["FAR"] = round(float(ans_g["abstained"].mean()), 4)
    ieee_rows.append(row)

df_ieee = pd.DataFrame(ieee_rows)
print("=== IEEE PAPER MASTER COMPARISON TABLE (MARKDOWN) ===")
print(df_ieee.to_markdown(index=False))

print("\\n=== IEEE PAPER MASTER COMPARISON TABLE (LATEX) ===")
print(df_ieee.to_latex(index=False, float_format="%.4f"))

# Grouped bar chart for key metrics
plot_cols = [c for c in ["R@5", "kf_exact", "CAR", "faithfulness", "answer_correctness"] if c in df_ieee.columns and df_ieee[c].notna().any()]
if plot_cols:
    ax = df_ieee.set_index("Configuration")[plot_cols].plot(kind="bar", figsize=(10, 4.5), rot=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Group 6 (Botobot) — Model & Precision Comparison on 50 Unseen Questions")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    chart_path = REPORT_DIR / "comparison_chart.png"
    plt.savefig(chart_path, dpi=150)
    plt.show()
    print("Saved chart ->", chart_path)
""",
            "eval_c8",
        ),
        code_cell(TRACKING_CELL_EVAL, "eval_c9"),
    ]
    return make_notebook(cells, gpu_type="T4")


def validate_notebook(nb: Dict[str, Any], path: Path) -> None:
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells, 1):
        src = "".join(cell["source"])
        # Strip IPython magic lines (!pip ...) for AST syntax validation
        cleaned_lines = [line for line in src.splitlines() if not line.lstrip().startswith("!")]
        cleaned = "\n".join(cleaned_lines)
        try:
            ast.parse(cleaned)
        except SyntaxError as exc:
            raise SyntaxError(f"Syntax error in {path.name} code cell {idx}: {exc}") from exc


def main() -> None:
    targets = [
        ("01_Train_Qwen35_4B_LoRA.ipynb", build_trainer_notebook("qwen35")),
        ("02_Train_Gemma4_E4B_LoRA.ipynb", build_trainer_notebook("gemma4")),
        ("03_Run_Qwen35_4B_RAG.ipynb", build_runner_notebook("qwen35")),
        ("04_Run_Gemma4_E4B_RAG.ipynb", build_runner_notebook("gemma4")),
        ("05_Evaluate_RAGAS_and_Judge.ipynb", build_eval_notebook()),
    ]
    for fname, nb in targets:
        out_path = OUT_DIR / fname
        validate_notebook(nb, out_path)
        out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
        print(f"[OK] {out_path.relative_to(ROOT)} ({len(nb['cells'])} cells, {n_code} code cells, AST valid)")


if __name__ == "__main__":
    main()
