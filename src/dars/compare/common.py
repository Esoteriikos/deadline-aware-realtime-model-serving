"""What every results file says about the machine and the code that made it."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

LIBRARIES = ("faster-whisper", "vllm", "kokoro", "lerobot", "mujoco", "torch")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip()


def describe_run() -> dict[str, Any]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    gpus: list[str] = []
    if "torch" in sys.modules:
        cuda = sys.modules["torch"].cuda
        gpus = [cuda.get_device_name(i) for i in range(cuda.device_count())]
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": "dars " + " ".join(sys.argv[1:]),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "gpus": gpus,
        "platform": platform.platform(),
        "processor": f"{platform.machine()}, {os.cpu_count()} cores",
        "runner": os.environ.get("RUNNER_ENVIRONMENT") and "GitHub Actions",
        "python": platform.python_version(),
        "versions": versions,
    }


def write_results(path: str | Path, rows: list[dict[str, Any]], **extra: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = {"run": describe_run(), **extra, "rows": rows}
    Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between ranks; None for no values."""
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    low = int(k)
    high = min(low + 1, len(xs) - 1)
    return round(xs[low] + (xs[high] - xs[low]) * (k - low), 2)


def markdown(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = ("-" if row.get(c) is None else str(row[c]) for c in columns)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
