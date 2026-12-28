"""FAIR4RS provenance hashing and run manifest writer (Ticket T3)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from sud_fm_bench import __version__


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA256 hex digest of a file using streaming reads."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA256; file not found: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _detect_git_state(cwd: Path | None = None) -> tuple[str, bool]:
    """Return (HEAD commit SHA, is_dirty) or ('unknown', False) if git is unavailable."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit, bool(dirty_output)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def _detect_executor_metadata() -> dict[str, str | None]:
    """Capture OS, Python, and optional PyTorch/CUDA runtime metadata."""
    device = "cpu"
    gpu_name: str | None = None
    cuda_version: str | None = None
    pytorch_version: str | None = None

    try:
        import torch  # type: ignore[import-not-found]

        pytorch_version = str(torch.__version__)
        cuda_version = str(torch.version.cuda) if torch.version.cuda is not None else None
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = str(torch.cuda.get_device_name(0))
    except ImportError:
        pass

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": sys.version.split()[0],
        "device": device,
        "gpu_name": gpu_name,
        "cuda_version": cuda_version,
        "pytorch_version": pytorch_version,
    }


def _extract_seeds_from_config(study_config_path: Path) -> dict[str, Any]:
    """Read the seeds block from a study YAML file if present."""
    with study_config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    seeds = raw.get("seeds", {})
    return dict(seeds) if isinstance(seeds, dict) else {}


def write_provenance_manifest(
    output_path: str | Path,
    *,
    study_config_path: str | Path,
    input_manifest_path: str | Path,
    outputs: dict[str, Path],
    extra: dict[str, Any] | None = None,
    run_id: str | None = None,
    reference_paths: dict[str, str | Path] | None = None,
    environment_lock_path: str | Path | None = None,
    random_seeds: dict[str, Any] | None = None,
) -> Path:
    """Write a FAIR4RS run provenance JSON manifest conforming to provenance_schema.json."""
    cfg_path = Path(study_config_path)
    manifest_path = Path(input_manifest_path)
    out_path = Path(output_path)

    git_commit, git_dirty = _detect_git_state(cwd=cfg_path.parent)
    seeds_payload = (
        dict(random_seeds) if random_seeds is not None else _extract_seeds_from_config(cfg_path)
    )

    payload: dict[str, Any] = {
        "run_id": run_id or str(uuid.uuid4()),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "workflow_version": __version__,
        "input_manifest_sha256": compute_sha256(manifest_path),
        "config_sha256": compute_sha256(cfg_path),
        "random_seeds": seeds_payload,
        "executor": _detect_executor_metadata(),
        "outputs_sha256": {name: compute_sha256(path) for name, path in sorted(outputs.items())},
    }

    if reference_paths:
        payload["reference_sha256"] = {
            name: compute_sha256(path) for name, path in sorted(reference_paths.items())
        }
    if environment_lock_path is not None:
        payload["environment_lock_sha256"] = compute_sha256(environment_lock_path)
    if extra:
        payload.update(extra)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
