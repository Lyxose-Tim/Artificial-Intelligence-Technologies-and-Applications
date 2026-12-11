"""Run directories (plan §9.6): STATUS / FLAGS, code snapshots, environment records."""
from __future__ import annotations

import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Optional

from .fileio import atomic_write_text, read_json, write_json

STATUSES = ("QUEUED", "RUNNING", "AWAIT_BUDGET", "DONE", "FAILED")
FLAG_NAMES = ("NEEDS_REVIEW", "HIT_MAX_ITER")


def read_status(run_dir: Path) -> Optional[str]:
    p = Path(run_dir) / "STATUS"
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8").strip() or None


def write_status(run_dir: Path, status: str) -> None:
    if status not in STATUSES:
        raise ValueError(status)
    atomic_write_text(Path(run_dir) / "STATUS", status + "\n")


def read_flags(run_dir: Path) -> dict[str, str]:
    p = Path(run_dir) / "FLAGS"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                name, _, detail = line.partition(":")
                out[name.strip()] = detail.strip()
    return out


def add_flag(run_dir: Path, name: str, detail: str = "") -> None:
    """FLAGS are independent of STATUS and never block downstream jobs (§9.4)."""
    flags = read_flags(run_dir)
    flags[name] = detail.replace("\n", " ")
    atomic_write_text(Path(run_dir) / "FLAGS", "".join(f"{k}: {v}\n" for k, v in flags.items()))


def write_failure(run_dir: Path, kind: str, message: str) -> None:
    write_json(Path(run_dir) / "failure.json", {"kind": kind, "message": message[-4000:], "time": time.time()})


def read_failure(run_dir: Path) -> Optional[dict]:
    p = Path(run_dir) / "failure.json"
    return read_json(p) if p.exists() else None


# ------------------------------------------------------------------ code snapshot
def _git(code_dir: Path, *args, binary=False):
    r = subprocess.run(["git", "-C", str(code_dir), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode("utf-8", "replace")


def snapshot_code(code_dir: Path, run_dir: Path, commit: str = "HEAD") -> dict:
    """Export ``commit`` of the dev repo to ``run_dir/code`` and apply the uncommitted diff.

    Writes code_hash.txt (commit) and git_diff.patch (uncommitted changes of tracked files; untracked
    files are not part of a run). The worker executes jobs from ``run_dir/code`` only (§9.6).
    """
    code_dir, run_dir = Path(code_dir), Path(run_dir)
    dst = run_dir / "code"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    sha = _git(code_dir, "rev-parse", commit).strip()
    tar_bytes = _git(code_dir, "archive", "--format=tar", sha, binary=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        tf.extractall(dst)
    diff = _git(code_dir, "diff", sha, "--binary", binary=True) if commit == "HEAD" else b""
    (run_dir / "git_diff.patch").write_bytes(diff)
    if diff.strip():
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(run_dir / "git_diff.patch")],
                       cwd=dst, check=True, capture_output=True)
    atomic_write_text(run_dir / "code_hash.txt", sha + ("+dirty\n" if diff.strip() else "\n"))
    return {"commit": sha, "dirty": bool(diff.strip())}


def write_env(run_dir: Path, extra: Optional[dict] = None) -> None:
    lines = [f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"python: {sys.version}",
             f"platform: {platform.platform()}", f"host: {platform.node()}"]
    for var in ("CUDA_VISIBLE_DEVICES", "PROJ", "CLIP_VIT_B16_PATH"):
        lines.append(f"{var}: {os.environ.get(var)}")
    try:
        import torch

        lines.append(f"torch: {torch.__version__} cuda {torch.version.cuda} cudnn {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                lines.append(f"gpu{i}: {torch.cuda.get_device_name(i)} cap {torch.cuda.get_device_capability(i)}")
    except Exception as e:  # pragma: no cover
        lines.append(f"torch: unavailable ({e})")
    for k, v in (extra or {}).items():
        lines.append(f"{k}: {v}")
    for title, cmd in (("nvidia-smi", ["nvidia-smi"]), ("pip freeze", [sys.executable, "-m", "pip", "freeze"])):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
        except Exception as e:
            out = f"unavailable: {e}"
        lines.append(f"\n===== {title} =====\n{out}")
    atomic_write_text(Path(run_dir) / "env.txt", "\n".join(lines) + "\n")
