# Session 1 — Verify Tracking End to End on Colab

**Goal:** prove the tracking plumbing works where it will actually run, before any real result depends on it.
**Needs:** Colab GPU runtime (T4 or L4), ~10 minutes, no API keys.
**Produces:** one MLflow run you can see, compare, and trace — plus a Drive copy of the store.

> **Status: prerequisites complete, awaiting execution.** The bundle, the module, and the cell have all been verified locally (see §6). What cannot be verified here is the GPU path, because this machine reports `NVML: Unknown Error` and has no `peft`/`trl`/`bitsandbytes`.

---

## 1. Upload

Use the **trainer bundle**, which now contains the tracking module:

| Upload | Contents |
|---|---|
| `colab_upload/bundles/01_qwen35_train_upload.zip` (0.42 MB) | `train.jsonl`, `val.jsonl`, `ai3_tracking.py` |
| or `colab_upload/01_Train_Qwen35_4B/` | the same three files, individually |

Upload `notebooks/01_Train_Qwen35_4B_LoRA.ipynb` to Colab and set **Runtime → Change runtime type → T4 GPU**.

## 2. Configure the smoke run

In the Cell 2 config area (or before running it), set the environment so this is a 2-step smoke, not a full training run:

```python
import os
os.environ["AI3_MAX_STEPS"] = "2"     # smoke: 2 optimizer steps
os.environ["AI3_TRACK_MLFLOW"] = "1"  # default; explicit for the session
os.environ["AI3_HF_PUSH"] = "0"       # no Hub upload in S1
```

Cell 1 already installs `mlflow` (full package — the SQLite backend needs `alembic`, which `mlflow-skinny` omits).

## 3. Run the notebook

Run Cells 1 → 9 in order. Cell 9 is the new tracking cell.

**Expected output of Cell 9** (values will differ):

```text
[tracking] mlflow=True uri=sqlite:////content/AI_3_BotoGuard/mlflow.db hf_push=False
[tracking] logged run qwen35_4b_lora_8bit_seed42 -> 8b30d6d4...
[tracking] training/qwen35_4b_lora_8bit_seed42 | git=n/a | mlflow=8b30d6d4... | hf=none
[tracking] manifest -> /content/AI_3_BotoGuard/manifests/qwen35_4b_lora_8bit_seed42.json
[tracking] compare runs with:  mlflow ui --backend-store-uri sqlite:////content/AI_3_BotoGuard/mlflow.db
```

`git=n/a` is correct on Colab: there is no git checkout there, so provenance records null instead of failing.

## 4. Verify the run is actually queryable

Paste as a new cell. It deliberately avoids `pandas` so it works even in a bare runtime:

```python
from mlflow.tracking import MlflowClient
client = MlflowClient(tracking_uri="sqlite:////content/AI_3_BotoGuard/mlflow.db")
exp = client.get_experiment_by_name("ai3-sft")
runs = client.search_runs([exp.experiment_id], order_by=["metrics.eval_loss ASC"])

print(f"{len(runs)} run(s) in ai3-sft")
for r in runs:
    print(f"  {r.data.tags.get('mlflow.runName')} | eval_loss={r.data.metrics.get('eval_loss')} | status={r.info.status}")
    print(f"  artifacts: {[a.path for a in client.list_artifacts(r.info.run_id)]}")
```

## 5. Copy the store to Drive

```python
import sys, pathlib
sys.path.insert(0, "/content/AI_3_BotoGuard")
from google.colab import drive
drive.mount("/content/drive")
!python /content/AI_3_BotoGuard/11_sync_tracking_to_drive.py \
    --source /content/AI_3_BotoGuard \
    --dest "/content/drive/MyDrive/AI_3_BotoGuard/tracking"
```

(If the script is not on the VM, download `mlflow.db`, `mlartifacts/`, and `manifests/` and run the same command locally against your downloaded copies.)

Then, on your machine:

```powershell
mlflow ui --backend-store-uri "sqlite:///G:/My Drive/AI_3_BotoGuard/tracking/mlflow.db"
```

## 6. What is already verified locally

| Check | Result |
|---|---|
| Cell 9 executes unmodified against real MLflow | run `qwen35_4b_lora_8bit_v2_seed42` logged, status `FINISHED` |
| Manifest is strict JSON (no `NaN`) despite `grad_norm: NaN` in `train_metrics.json` | passes; `nan@@/`inf` written as `null` |
| Artifact keys are OS-independent | POSIX paths, e.g. `adapters/qwen35_4b_lora_8bit_v2/train_metrics.json` |
| Comparison query ordered by metric | works via `MlflowClient` |
| Hub upload without a token | degrades: `pushed: False`, reason recorded |
| Notebook regeneration | byte-identical, all 5 notebooks AST-valid |
| Static name resolution | no unresolved names in any tracking cell |

## 7. Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| `[tracking] ai3_tracking.py not found` | module not uploaded | upload it next to the notebook, or use the zip bundle |
| `filesystem tracking backend ... maintenance mode` | a file-store URI was set | unset `AI3_MLFLOW_URI` (default is SQLite) |
| `No module named 'alembic'` | `mlflow-skinny` installed | `pip install mlflow` (full) |
| `[tracking] MLflow logging failed` | store path unwritable | check `BASE_DIR` exists; the manifest is still written |
| run present, no artifacts | artifact paths missing on the VM | confirm Cell 7 saved `train_metrics.json` + curves |

## 8. Acceptance — all four, or S1 is not done

- [ ] Cell 9 prints `logged run ... -> <run_id>`
- [ ] `manifests/<run>.json` exists and parses strictly (no `NaN`)
- [ ] `mlflow.db` exists and the client lists the run **with** its artifacts
- [ ] the store opens in `mlflow ui` from the Drive copy

**Do not start Session 2 (real training with Hub lineage) until all four are checked.** S2 re-runs training, and without S1 the run metadata is unrecoverable after the VM dies.
