# Colab Web Upload Folder (`colab_upload/`)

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
