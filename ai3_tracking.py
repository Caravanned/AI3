#!/usr/bin/env python3
"""
AI3 experiment tracking: MLflow for run comparison, Hugging Face Hub for
artifact lineage, plus a run manifest that joins them back to git.

Why this exists
---------------
The project previously tracked training in flat files only (train_metrics.json,
train_val_curves.png, CHANGELOG.md). That answers "what happened once" but not
"which run was better" (comparison) or "which exact weights/dataset/prompt
produced this number" (lineage). This module supplies both, and records the
join key between them.

Design rules
------------
1. **Never break a run.** MLflow, huggingface_hub, git, and network access are
   all optional. Anything missing degrades to a printed notice and a manifest
   entry, never an exception.
2. **Strict JSON.** Artifacts are written through json_safe(), which turns
   NaN/Infinity into null. The old metrics files contained bare NaN literals
   and could not be parsed by strict readers.
3. **One manifest per run.** The manifest is the join key: MLflow run id ->
   HF revision -> git SHA -> index hash -> prompt hash.

Typical use (from a notebook cell)
----------------------------------
    from ai3_tracking import TrackingSettings, log_run, publish_adapter, \
        build_manifest, write_manifest

    settings = TrackingSettings.from_env(base_dir=BASE_DIR, experiment="ai3-sft")
    tracking = log_run(experiment=settings.experiment, run_name="Qwen3.5-4B_8bit",
                       params=params, metrics=metrics, artifacts=artifacts)
    lineage = publish_adapter(ADAPTER_DIR, "" if not settings.hf_push else "me/qwen-lora")
    manifest = build_manifest(kind="training", run_name="Qwen3.5-4B_8bit",
                              params=params, metrics=metrics, artifacts=artifacts,
                              extra={"mlflow_run_id": tracking["run_id"],
                                     "adapter": lineage})
    write_manifest(BASE_DIR / "manifests" / "Qwen3.5-4B_8bit.json", manifest)

Environment switches
--------------------
    AI3_TRACK_MLFLOW=0     disable MLflow logging entirely
    AI3_MLFLOW_URI=...     tracking store. Default: sqlite:///<base_dir>/mlflow.db
                           (MLflow 3.x puts the legacy file store in maintenance
                           mode and refuses it unless MLFLOW_ALLOW_FILE_STORE=true.
                           SQLite is a single file, so it syncs to Drive cleanly.)
    AI3_HF_PUSH=1          upload adapters to the Hub (needs HF_TOKEN)
    AI3_HF_PREFIX=user/repo-prefix   namespace for adapter repos
    HF_TOKEN / HUGGINGFACE_TOKEN     Hub credentials
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

MANIFEST_SCHEMA = "ai3.run_manifest/1"
_TRUTHY = {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_safe(value: Any) -> Any:
    """Recursively convert to strict-JSON types (NaN/Inf -> None)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    item = getattr(value, "item", None)  # numpy scalars
    if callable(item):
        try:
            return json_safe(item())
        except Exception:
            pass
    return str(value)


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_artifacts(paths: Iterable[str | Path], base_dir: str | Path | None = None) -> dict[str, str]:
    """Map artifact name -> sha256, so a manifest pins exact bytes."""
    base = Path(base_dir) if base_dir else None
    hashes: dict[str, str] = {}
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            continue
        label = p.relative_to(base).as_posix() if base and base in p.parents else p.name
        digest = sha256_file(p)
        if digest:
            hashes[label] = digest
    return hashes


def git_sha(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Best-effort git identity; returns nulls when git or a repo is absent."""
    cwd = str(repo_dir) if repo_dir else None
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                             text=True, timeout=15, check=True).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd,
                                capture_output=True, text=True, timeout=15).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=cwd,
                                    capture_output=True, text=True, timeout=15).stdout.strip())
        return {"sha": sha, "branch": branch or None, "dirty": dirty}
    except Exception:
        return {"sha": None, "branch": None, "dirty": None}


def provenance(base_dir: str | Path | None = None) -> dict[str, Any]:
    """Environment fingerprint: what produced the numbers."""
    info: dict[str, Any] = {
        "timestamp_utc": _now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": git_sha(base_dir),
    }
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["cuda"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"{cap[0]}.{cap[1]}"
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
    except Exception:
        info["torch"] = None
    for pkg in ("transformers", "peft", "bitsandbytes", "mlflow", "huggingface_hub", "ragas"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    return json_safe(info)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass
class TrackingSettings:
    enabled: bool = True
    tracking_uri: str = ""
    experiment: str = "ai3"
    hf_push: bool = False
    hf_prefix: str = ""
    hf_token: str | None = None
    base_dir: Path = Path(".")

    @classmethod
    def from_env(cls, base_dir: str | Path | None = None, experiment: str = "ai3") -> "TrackingSettings":
        base = Path(base_dir) if base_dir else Path(".").resolve()
        uri = os.environ.get("AI3_MLFLOW_URI") or f"sqlite:///{(base / 'mlflow.db').as_posix()}"
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
        return cls(
            enabled=os.environ.get("AI3_TRACK_MLFLOW", "1").strip().lower() in _TRUTHY,
            tracking_uri=uri,
            experiment=experiment,
            hf_push=os.environ.get("AI3_HF_PUSH", "0").strip().lower() in _TRUTHY,
            hf_prefix=os.environ.get("AI3_HF_PREFIX", "").strip("/"),
            hf_token=token,
            base_dir=base,
        )


# --------------------------------------------------------------------------- #
# MLflow (optional)
# --------------------------------------------------------------------------- #
def _import_mlflow(settings: TrackingSettings):
    if not settings.enabled:
        print("[tracking] MLflow disabled (AI3_TRACK_MLFLOW=0); manifest still written.")
        return None
    try:
        import mlflow  # type: ignore
    except Exception:
        print("[tracking] mlflow not installed; run  !pip install mlflow  to enable run comparison.")
        return None
    try:
        mlflow.set_tracking_uri(settings.tracking_uri)
    except Exception as exc:
        print(f"[tracking] could not set tracking uri {settings.tracking_uri}: {exc}")
        return None
    return mlflow


def _loggable_params(params: Mapping[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            clean[str(key)] = value if not isinstance(value, bool) else str(value)
        elif isinstance(value, (list, tuple, set)):
            clean[str(key)] = ",".join(str(v) for v in value)[:500]
        elif isinstance(value, Mapping):
            clean[str(key)] = json.dumps(json_safe(value))[:500]
        else:
            clean[str(key)] = str(value)[:500]
    return clean


def _loggable_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(number) or math.isinf(number):
            continue
        clean[str(key)] = number
    return clean


def _ensure_experiment(mlflow, settings: TrackingSettings, experiment: str) -> None:
    """Create the experiment with a co-located artifact root when it is new."""
    try:
        client = mlflow.tracking.MlflowClient()
        if client.get_experiment_by_name(experiment) is None:
            artifact_dir = Path(settings.base_dir) / "mlartifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            client.create_experiment(experiment, artifact_location=artifact_dir.as_uri())
    except Exception as exc:
        print(f"[tracking] experiment bootstrap skipped: {exc}")


def log_run(
    experiment: str,
    run_name: str,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    artifacts: Sequence[str | Path] | None = None,
    tags: Mapping[str, Any] | None = None,
    settings: TrackingSettings | None = None,
) -> dict[str, Any]:
    """Log one run. Returns a dict that is safe to embed in a manifest."""
    settings = settings or TrackingSettings.from_env(experiment=experiment)
    result: dict[str, Any] = {
        "tracked": False, "run_id": None, "experiment": experiment,
        "run_name": run_name, "tracking_uri": settings.tracking_uri,
        "artifacts": [], "reason": None,
    }
    mlflow = _import_mlflow(settings)
    if mlflow is None:
        result["reason"] = "mlflow unavailable or disabled"
        return result

    try:
        _ensure_experiment(mlflow, settings, experiment)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as active:
            if params:
                mlflow.log_params(_loggable_params(params))
            if metrics:
                usable = _loggable_metrics(metrics)
                if usable:
                    mlflow.log_metrics(usable)
            for key, value in (tags or {}).items():
                if value is not None:
                    mlflow.set_tag(str(key), str(value)[:500])
            mlflow.set_tag("ai3.schema", MANIFEST_SCHEMA)
            for artifact in artifacts or []:
                p = Path(artifact)
                try:
                    if p.is_dir():
                        mlflow.log_artifacts(str(p))
                        result["artifacts"].append(str(p))
                    elif p.is_file():
                        mlflow.log_artifact(str(p))
                        result["artifacts"].append(str(p))
                except Exception as exc:
                    print(f"[tracking] artifact skipped ({p.name}): {exc}")
            result["run_id"] = active.info.run_id
            result["experiment_id"] = active.info.experiment_id
            result["tracked"] = True
            print(f"[tracking] logged run {run_name} -> {active.info.run_id}")
    except Exception as exc:
        result["reason"] = f"mlflow error: {exc}"
        print(f"[tracking] MLflow logging failed (run continues): {exc}")
    return json_safe(result)


# --------------------------------------------------------------------------- #
# Hugging Face Hub (optional)
# --------------------------------------------------------------------------- #
def publish_adapter(
    adapter_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
    message: str | None = None,
) -> dict[str, Any]:
    """Push an adapter folder to the Hub and return the exact revision."""
    result: dict[str, Any] = {"pushed": False, "repo_id": repo_id, "revision": None,
                              "url": None, "reason": None}
    folder = Path(adapter_dir)
    if not folder.is_dir():
        result["reason"] = f"adapter dir not found: {folder}"
        return result
    resolved = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not resolved:
        result["reason"] = "no HF token (set HF_TOKEN or AI3_HF_PUSH=0)"
        print("[tracking] adapter upload skipped: no HF token.")
        return result
    if not repo_id:
        result["reason"] = "empty repo_id"
        return result
    try:
        from huggingface_hub import HfApi  # type: ignore
    except Exception:
        result["reason"] = "huggingface_hub not installed"
        print("[tracking] adapter upload skipped: pip install huggingface_hub")
        return result

    try:
        api = HfApi(token=resolved)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=message or f"Add adapter {folder.name}",
            ignore_patterns=["checkpoints/*", "*.tmp"],
        )
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        result.update({
            "pushed": True,
            "revision": getattr(info, "sha", None) or getattr(commit, "oid", None),
            "url": f"https://huggingface.co/{repo_id}",
        })
        print(f"[tracking] adapter pushed -> {result['url']} @ {result['revision']}")
    except Exception as exc:
        result["reason"] = f"hub error: {exc}"
        print(f"[tracking] adapter upload failed (run continues): {exc}")
    return json_safe(result)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def build_manifest(
    kind: str,
    run_name: str,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    artifacts: Sequence[str | Path] | None = None,
    extra: Mapping[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble the run manifest: the join key between every artifact of a run."""
    base = Path(base_dir) if base_dir else None
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "kind": kind,
        "run_name": run_name,
        "created_utc": _now(),
        "params": json_safe(dict(params or {})),
        "metrics": json_safe(dict(metrics or {})),
        "artifact_hashes": hash_artifacts(artifacts or [], base),
        "provenance": provenance(base),
    }
    for key, value in (extra or {}).items():
        manifest[key] = json_safe(value)
    return json_safe(manifest)


def write_manifest(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write strict JSON (no NaN), creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(dict(payload)), indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def summarise(manifest: Mapping[str, Any]) -> str:
    """One-line human summary, useful in notebook output."""
    git = (manifest.get("provenance") or {}).get("git") or {}
    adapter = manifest.get("adapter") or {}
    return (
        f"{manifest.get('kind')}/{manifest.get('run_name')} | "
        f"git={(git.get('sha') or 'n/a')[:8]} | "
        f"mlflow={(manifest.get('mlflow_run_id') or 'none')} | "
        f"hf={(adapter.get('revision') or 'none')}"
    )
