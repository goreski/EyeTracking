"""Provenance stamped into every evaluation report, so a number in the paper can be
traced to the exact code, data and environment that produced it."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib import metadata
from pathlib import Path
import platform
import subprocess
import sys

TRACKED_PACKAGES = ("numpy", "scipy", "onnxruntime", "opencv-python", "mediapipe")


def sha256_of_file(path: Path | str) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_directory(path: Path | str, pattern: str = "*") -> str | None:
    """One hash over the names and contents of every matching file (sorted), for datasets."""
    path = Path(path)
    if not path.is_dir():
        return None
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob(pattern) if p.is_file()):
        digest.update(str(file.relative_to(path)).replace("\\", "/").encode())
        digest.update(sha256_of_file(file).encode())
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_provenance(repo: Path, seed: int, files: dict[str, Path | str] | None = None, extra: dict | None = None) -> dict:
    """`files` maps a label to a file whose SHA-256 is recorded (model, calibration json, manifest)."""
    status = _git(repo, "status", "--porcelain")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        # A dirty tree means the commit hash alone does not identify the code that ran.
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {name: _package_version(name) for name in TRACKED_PACKAGES},
        "file_sha256": {label: sha256_of_file(path) for label, path in (files or {}).items()},
        **(extra or {}),
    }
