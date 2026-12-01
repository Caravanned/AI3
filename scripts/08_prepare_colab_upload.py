"""
Prepare ready-to-upload Colab Web folders and single-file .zip bundles under colab_upload/.

Creates:
  colab_upload/
  ├── README.md
  ├── 01_Train_Qwen35_4B/           (train.jsonl, val.jsonl)
  ├── 02_Train_Gemma4_E4B/          (train.jsonl, val.jsonl)
  ├── 03_Run_Qwen35_4B_RAG/         (hybrid index + trained 8-bit Qwen 3.5 LoRA + eval files if present)
  ├── 04_Run_Gemma4_E4B_RAG/        (hybrid index + trained 8-bit Gemma 4 LoRA + eval files if present)
  └── bundles/
      ├── 01_qwen35_train_upload.zip
      ├── 02_gemma4_train_upload.zip
      ├── 03_qwen35_rag_upload.zip
      └── 04_gemma4_rag_upload.zip
"""

import shutil
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_ROOT = ROOT / "colab_upload"
BUNDLES_DIR = UPLOAD_ROOT / "bundles"

INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "data" / "eval"
SFT_DIR = ROOT / "data" / "sft"
ADAPTERS_DIR = ROOT / "adapters"


def copy_files(pairs: List[Tuple[Path, Path]]) -> List[Path]:
    copied = []
    for src, dst in pairs:
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def build_zip(src_dir: Path, zip_path: Path) -> float:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir).as_posix())
    return zip_path.stat().st_size / (1024 ** 2)


def main() -> None:
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)

    index_files = [
        "bge_m3_embeddings.npy",
        "bm25_tokens.json",
        "chunks_index.jsonl",
        "index_manifest.json",
    ]
    optional_eval_files = [
        "test_100_questions.jsonl",
        "frozen_top5_cache_100.jsonl",
        "test_50_questions.jsonl",
        "frozen_top5_cache.jsonl",
    ]
    adapter_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]

    specs = [
        (
            "01_Train_Qwen35_4B",
            "01_qwen35_train_upload.zip",
            [
                (SFT_DIR / "qwen35" / "train.jsonl", UPLOAD_ROOT / "01_Train_Qwen35_4B" / "train.jsonl"),
                (SFT_DIR / "qwen35" / "val.jsonl", UPLOAD_ROOT / "01_Train_Qwen35_4B" / "val.jsonl"),
            ],
        ),
        (
            "02_Train_Gemma4_E4B",
            "02_gemma4_train_upload.zip",
            [
                (SFT_DIR / "gemma4" / "train.jsonl", UPLOAD_ROOT / "02_Train_Gemma4_E4B" / "train.jsonl"),
                (SFT_DIR / "gemma4" / "val.jsonl", UPLOAD_ROOT / "02_Train_Gemma4_E4B" / "val.jsonl"),
            ],
        ),
        (
            "03_Run_Qwen35_4B_RAG",
            "03_qwen35_rag_upload.zip",
            [(INDEX_DIR / f, UPLOAD_ROOT / "03_Run_Qwen35_4B_RAG" / f) for f in index_files]
            + [(ADAPTERS_DIR / "qwen35_4b_lora_8bit_v2" / f, UPLOAD_ROOT / "03_Run_Qwen35_4B_RAG" / f) for f in adapter_files]
            + [(EVAL_DIR / f, UPLOAD_ROOT / "03_Run_Qwen35_4B_RAG" / f) for f in optional_eval_files],
        ),
        (
            "04_Run_Gemma4_E4B_RAG",
            "04_gemma4_rag_upload.zip",
            [(INDEX_DIR / f, UPLOAD_ROOT / "04_Run_Gemma4_E4B_RAG" / f) for f in index_files]
            + [(ADAPTERS_DIR / "gemma4_e4b_lora_8bit_v2" / f, UPLOAD_ROOT / "04_Run_Gemma4_E4B_RAG" / f) for f in adapter_files]
            + [(EVAL_DIR / f, UPLOAD_ROOT / "04_Run_Gemma4_E4B_RAG" / f) for f in optional_eval_files],
        ),
    ]

    summary_rows = []
    for folder_name, zip_name, pairs in specs:
        target_dir = UPLOAD_ROOT / folder_name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        copied = copy_files(pairs)
        zip_path = BUNDLES_DIR / zip_name
        zip_mb = build_zip(target_dir, zip_path)
        summary_rows.append((folder_name, len(copied), zip_name, zip_mb))
        print(f"[OK] colab_upload/{folder_name}/ ({len(copied)} files) -> colab_upload/bundles/{zip_name} ({zip_mb:.2f} MB)")

    readme = """# Colab Web Upload Folder (`colab_upload/`)

All 4 Group 6 notebooks in `notebooks/` now use **Colab Web Upload First** (`INPUT_MODE = "upload"`), with **Google Drive (`/content/drive/MyDrive/AI3_Botobot/`) as an automatic fallback** if you cancel the upload dialog or set `INPUT_MODE = "drive"`.

## How to Run Any Notebook in Google Colab Web

1. Open [Google Colab](https://colab.research.google.com/) and upload one of the notebooks from `notebooks/`.
2. Select a GPU runtime (**Runtime → Change runtime type → T4 GPU** for 8-bit, or **L4 GPU** for 16-bit vs. 8-bit).
3. Run **Cell 1** (install dependencies), then run **Cell 2** — click **Choose Files** and upload **either** the single `.zip` bundle (recommended, 1 click) **or** all individual files from the matching folder below:

| Notebook (`notebooks/`) | 1-Click Zip Bundle (`colab_upload/bundles/`) | Individual Files Folder (`colab_upload/`) | Contents |
|---|---|---|---|
| `01_Train_Qwen35_4B_LoRA.ipynb` | `01_qwen35_train_upload.zip` | `01_Train_Qwen35_4B/` | `train.jsonl` (431), `val.jsonl` (49) |
| `02_Train_Gemma4_E4B_LoRA.ipynb` | `02_gemma4_train_upload.zip` | `02_Train_Gemma4_E4B/` | `train.jsonl` (431), `val.jsonl` (49) |
| `03_Run_Qwen35_4B_RAG.ipynb` | `03_qwen35_rag_upload.zip` | `03_Run_Qwen35_4B_RAG/` | Hybrid index (`551` chunks) + trained 8-bit Qwen 3.5 LoRA adapter |
| `04_Run_Gemma4_E4B_RAG.ipynb` | `04_gemma4_rag_upload.zip` | `04_Run_Gemma4_E4B_RAG/` | Hybrid index (`551` chunks) + trained 8-bit Gemma 4 LoRA adapter |

## Automatic Output Download & Refreshing Bundles

- **Auto-download:** In upload mode, Trainer Cell 7 automatically zips and downloads your trained adapter (`*.zip`), and Runner Cell 10 downloads your 50-question evaluation predictions (`*_preds.jsonl`).
- **Google Drive Fallback:** If you prefer persistent Drive storage (or click **Cancel** on the upload picker), Cell 2 automatically mounts Google Drive at `/content/drive/MyDrive/AI3_Botobot/`.
- **Refresh after adding `test_50_questions.jsonl` or retraining:** Re-run `python scripts/08_prepare_colab_upload.py` to rebuild the folders and `.zip` bundles automatically.
"""
    (UPLOAD_ROOT / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print("[OK] Wrote colab_upload/README.md")


if __name__ == "__main__":
    main()
