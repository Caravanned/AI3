"""Notebook cell sources for experiment tracking.

Kept in their own module because scripts/07_generate_notebooks.py builds every
other cell as an f-string; these cells must be plain strings so that braces in
dict literals stay literal. They reference variables that already exist at
runtime in each notebook (BASE_DIR, ADAPTER_DIR, MODEL_ID, results, df_ieee...).

Split of responsibility:
  ai3_tracking.py          implementation (importable, unit-testable)
  scripts/tracking_cells.py notebook code (glue only)
  scripts/07_...py         assembles cells into notebooks
"""

TRACKING_CELL_TRAINER = """# @title Cell 9: Run Tracking (MLflow comparison + HF adapter lineage + manifest)
import sys as _sys

TRACKING_READY = False
try:
    _sys.path.insert(0, str(BASE_DIR))
    import ai3_tracking as _tr
    TRACKING_READY = True
except Exception as _exc:
    print(f"[tracking] ai3_tracking.py not found next to the notebook ({_exc}).")
    print("[tracking] Upload ai3_tracking.py to enable MLflow comparison and HF lineage.")

if TRACKING_READY:
    _settings = _tr.TrackingSettings.from_env(base_dir=BASE_DIR, experiment="ai3-sft")
    print(f"[tracking] mlflow={_settings.enabled} uri={_settings.tracking_uri} hf_push={_settings.hf_push}")

    _run_name = f"{MODEL_ID.split('/')[-1]}_{QUANT_MODE}{ADAPTER_TAG}_seed{SEED}"
    _metrics_path = ADAPTER_DIR / "train_metrics.json"
    _raw = json.loads(_metrics_path.read_text(encoding="utf-8")) if _metrics_path.exists() else {}
    _eval = _raw.get("eval_metrics") or {}

    _params = {
        "model_id": MODEL_ID,
        "quant_mode": QUANT_MODE,
        "epochs": NUM_EPOCHS,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "batch_size": globals().get("PER_DEVICE_BS"),
        "grad_accum": globals().get("GRAD_ACCUM"),
        "gpu": globals().get("GPU_NAME"),
        "vram_gb": globals().get("VRAM_GB"),
    }
    _metrics = {
        "train_loss": _raw.get("train_loss"),
        "eval_loss": _eval.get("eval_loss"),
        "val_token_accuracy": _eval.get("eval_mean_token_accuracy"),
        "peak_vram_mib": _raw.get("peak_vram_mib"),
        "elapsed_seconds": _raw.get("elapsed_seconds"),
    }
    _artifacts = [p for p in [
        _metrics_path,
        ADAPTER_DIR / "train_val_curves.png",
        ADAPTER_DIR / "adapter_config.json",
    ] if p.exists()]

    _tracking = _tr.log_run(
        experiment=_settings.experiment,
        run_name=_run_name,
        params=_params,
        metrics=_metrics,
        artifacts=_artifacts,
        tags={"kind": "training", "model_id": MODEL_ID, "quant_mode": QUANT_MODE, "adapter_tag": ADAPTER_TAG},
        settings=_settings,
    )

    _hf_repo = ""
    if _settings.hf_push and _settings.hf_prefix:
        _hf_repo = f"{_settings.hf_prefix}/{ADAPTER_DIR.name}"
    _lineage = (
        _tr.publish_adapter(ADAPTER_DIR, _hf_repo, token=_settings.hf_token)
        if _hf_repo
        else {"pushed": False, "reason": "set AI3_HF_PUSH=1 and AI3_HF_PREFIX to publish the adapter"}
    )

    _manifest = _tr.build_manifest(
        kind="training",
        run_name=_run_name,
        params=_params,
        metrics=_metrics,
        artifacts=_artifacts,
        base_dir=BASE_DIR,
        extra={
            "mlflow_run_id": _tracking.get("run_id"),
            "mlflow_tracking_uri": _settings.tracking_uri,
            "adapter": _lineage,
            "adapter_dir": str(ADAPTER_DIR),
            "eval_set": globals().get("EVAL_SET"),
        },
    )
    _manifest_path = _tr.write_manifest(BASE_DIR / "manifests" / f"{_run_name}.json", _manifest)
    print("[tracking] " + _tr.summarise(_manifest))
    print(f"[tracking] manifest -> {_manifest_path}")
    print("[tracking] compare runs with:  mlflow ui --backend-store-uri " + _settings.tracking_uri)
"""

TRACKING_CELL_RUNNER = """# @title Cell 11: Run Tracking (MLflow comparison + lineage manifest)
import sys as _sys

TRACKING_READY = False
try:
    _sys.path.insert(0, str(BASE_DIR))
    import ai3_tracking as _tr
    TRACKING_READY = True
except Exception as _exc:
    print(f"[tracking] ai3_tracking.py not found next to the notebook ({_exc}).")

if TRACKING_READY and "results" not in globals():
    print("[tracking] run Cell 9 first (no results); skipping run tracking.")
elif TRACKING_READY:
    _settings = _tr.TrackingSettings.from_env(base_dir=BASE_DIR, experiment="ai3-rag")

    def _mean(values):
        vals = [float(v) for v in values if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _p95(values):
        vals = sorted(float(v) for v in values if v is not None)
        if not vals:
            return None
        return round(vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))], 2)

    _ans = [r for r in results if r.get("is_answerable")]
    _unans = [r for r in results if not r.get("is_answerable")]
    _lat = [r.get("latency_s") for r in results]
    _mode = "lora" if USE_LORA else "base"
    _run_name = f"{MODEL_SLUG}_{PRECISION}_{_mode}_{GPU_SKU.split()[0]}"

    _params = {
        "model_id": MODEL_ID,
        "precision": PRECISION,
        "use_lora": USE_LORA,
        "use_reranker": globals().get("USE_RERANKER"),
        "gpu": GPU_SKU,
        "vram_gb": globals().get("VRAM_GB"),
        "top_k": 5,
        "eval_set": globals().get("EVAL_SET"),
        "n_questions": len(results),
    }
    _metrics = {
        "P@5": _mean([r.get("p_at_5") for r in _ans]),
        "R@5": _mean([r.get("r_at_5") for r in _ans]),
        "kf_exact_rate": _mean([1.0 if (r.get("kf_total") and r.get("kf_matched") == r.get("kf_total")) else 0.0 for r in _ans]),
        "CAR_system": _mean([1.0 if r.get("abstained") else 0.0 for r in _unans]),
        "CAR_model": _mean([1.0 if r.get("abstention_source") == "model" else 0.0 for r in _unans]),
        "FAR": _mean([1.0 if r.get("abstained") else 0.0 for r in _ans]),
        "latency_mean_s": _mean(_lat),
        "latency_p95_s": _p95(_lat),
        "peak_vram_mib": max([r.get("peak_vram_mib") or 0 for r in results], default=0) or None,
        "n_answerable": len(_ans),
        "n_unanswerable": len(_unans),
    }
    _artifacts = [p for p in [globals().get("out_jsonl"), globals().get("out_csv")] if p and Path(p).exists()]

    _tracking = _tr.log_run(
        experiment=_settings.experiment,
        run_name=_run_name,
        params=_params,
        metrics=_metrics,
        artifacts=_artifacts,
        tags={"kind": "rag_run", "model_id": MODEL_ID, "precision": PRECISION, "mode": _mode},
        settings=_settings,
    )

    _index_manifest = EVAL_DIR.parent / "index" / "index_manifest.json"
    _manifest = _tr.build_manifest(
        kind="rag_run",
        run_name=_run_name,
        params=_params,
        metrics=_metrics,
        artifacts=_artifacts,
        base_dir=BASE_DIR,
        extra={
            "mlflow_run_id": _tracking.get("run_id"),
            "mlflow_tracking_uri": _settings.tracking_uri,
            "eval_set": globals().get("EVAL_SET"),
            "system_prompt_sha256": _tr.sha256_text(globals().get("SYSTEM_PROMPT", "")),
            "index_manifest": json.loads(_index_manifest.read_text(encoding="utf-8")) if _index_manifest.exists() else None,
        },
    )
    _manifest_path = _tr.write_manifest(BASE_DIR / "manifests" / f"{_run_name}.json", _manifest)
    print("[tracking] " + _tr.summarise(_manifest))
    print(f"[tracking] manifest -> {_manifest_path}")
"""

TRACKING_CELL_EVAL = """# @title Cell 9: Evaluation Tracking (MLflow comparison across runs + manifest)
import sys as _sys

TRACKING_READY = False
try:
    _sys.path.insert(0, str(BASE_DIR))
    import ai3_tracking as _tr
    TRACKING_READY = True
except Exception as _exc:
    print(f"[tracking] ai3_tracking.py not found next to the notebook ({_exc}).")

if TRACKING_READY and "df_ieee" not in globals():
    print("[tracking] run Cell 8 first (df_ieee missing); skipping evaluation tracking.")
elif TRACKING_READY:
    _settings = _tr.TrackingSettings.from_env(base_dir=BASE_DIR, experiment="ai3-eval")
    _judge_model = GEMINI_MODEL if JUDGE_PROVIDER == "gemini" else OPENAI_MODEL
    _artifacts = [p for p in [
        REPORT_DIR / "per_question_full_eval.csv",
        REPORT_DIR / "per_question_full_eval.xlsx",
        REPORT_DIR / "comparison_chart.png",
        REPORT_DIR / "human_validation_sheet.xlsx",
    ] if p.exists()]

    _logged = []
    for _, _row in df_ieee.iterrows():
        _name = str(_row["Configuration"])
        _metrics = {
            str(_key): float(_row[_key])
            for _key in _row.index
            if isinstance(_row[_key], (int, float)) and not isinstance(_row[_key], bool)
        }
        _tracking = _tr.log_run(
            experiment=_settings.experiment,
            run_name=_name,
            params={
                "gpu": _row.get("GPU"),
                "judge_provider": JUDGE_PROVIDER,
                "judge_model": _judge_model,
                "eval_set": globals().get("EVAL_SET"),
            },
            metrics=_metrics,
            artifacts=_artifacts,
            tags={"kind": "evaluation", "configuration": _name},
            settings=_settings,
        )
        _logged.append({"configuration": _name, "mlflow_run_id": _tracking.get("run_id")})

    _manifest = _tr.build_manifest(
        kind="evaluation",
        run_name=f"eval_batch_{len(df_ieee)}runs",
        params={"judge_provider": JUDGE_PROVIDER, "judge_model": _judge_model},
        metrics={},
        artifacts=_artifacts,
        base_dir=BASE_DIR,
        extra={"runs": _logged, "mlflow_tracking_uri": _settings.tracking_uri,
               "eval_set": globals().get("EVAL_SET")},
    )
    _manifest_path = _tr.write_manifest(BASE_DIR / "manifests" / f"eval_batch_{len(df_ieee)}runs.json", _manifest)
    print(f"[tracking] logged {len(_logged)} configuration(s) to experiment '{_settings.experiment}'")
    print(f"[tracking] manifest -> {_manifest_path}")
    print("[tracking] compare runs with:  mlflow ui --backend-store-uri " + _settings.tracking_uri)
"""
