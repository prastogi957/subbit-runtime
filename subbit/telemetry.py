from __future__ import annotations

import json
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch


def _safe_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return "unknown"


def collect_environment_metadata() -> dict[str, Any]:
    """Capture deterministic hardware and software context for every benchmark or PTQ run."""
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "cpu"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if has_cuda
        else 0.0
    )
    gpu_sm_count = (
        int(torch.cuda.get_device_properties(0).multi_processor_count) if has_cuda else 0
    )

    return {
        "subbit_version": _safe_pkg_version("subbit-runtime"),
        "git_sha": _safe_git_sha(),
        "host_os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        "triton_version": _safe_pkg_version("triton"),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_sm_count": gpu_sm_count,
    }


def emit_telemetry_record(
    record_type: str,
    metrics: dict[str, Any],
    output_dir: str | Path = "telemetry/bronze",
    run_id: str | None = None,
) -> Path:
    """Append one flat JSONL telemetry event to `<output_dir>/<record_type>.jsonl`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{record_type}.jsonl"

    payload: dict[str, Any] = {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "record_type": record_type,
        **collect_environment_metadata(),
        **metrics,
    }

    with out_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")
    return out_file