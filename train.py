"""Entry point for ``tune`` / ``train`` jobs (plan §9.3).

    python train.py --config runs/<run_id>/config.resolved.yaml [--run-dir runs/<run_id>]

Exit codes (read by queue/worker.py, plan §9.5):
  0  finished (train_result.json: state = complete | await_budget)
  3  CUDA out of memory                -> FAILED, no automatic retry
  4  numerical error (NaN / Inf)       -> FAILED, no automatic retry
  5  shared memory / DataLoader failure -> FAILED, user confirms fallback (§12.3)
  6  other exception                   -> treated as an interruption (one automatic resume)
A process killed by a signal writes nothing and is also treated as an interruption.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch

from tapp import paths
from tapp.config import load_config
from tapp.engine import NumericError, Trainer, setup_determinism
from tapp.fileio import write_json
from tapp.runio import write_failure

EXIT_OOM, EXIT_NUMERIC, EXIT_DATALOADER, EXIT_OTHER = 3, 4, 5, 6


def classify(exc: BaseException) -> tuple[str, int]:
    msg = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in msg:
        return "oom", EXIT_OOM
    if isinstance(exc, NumericError):
        return "numeric", EXIT_NUMERIC
    low = msg.lower()
    if any(s in low for s in ("dataloader worker", "bus error", "shared memory", "/dev/shm", "shm")):
        return "dataloader", EXIT_DATALOADER
    return "error", EXIT_OTHER


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if cfg["run_kind"] not in ("tune", "train"):
        raise SystemExit(f"train.py runs tune/train jobs, got {cfg['run_kind']}")
    run_dir = Path(args.run_dir) if args.run_dir else paths.run_dir(cfg["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        setup_determinism(cfg["seed"])
        trainer = Trainer(cfg, run_dir, torch.device(args.device))
        res = trainer.train()
        if cfg.get("await_budget") and res["episodes_done"] >= int(cfg["train_episodes"]):
            res["state"] = "await_budget"
        write_json(run_dir / "train_result.json", res)
        return 0
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        kind, code = classify(exc)
        write_failure(run_dir, kind, traceback.format_exc())
        traceback.print_exc()
        return code


if __name__ == "__main__":
    sys.exit(main())
