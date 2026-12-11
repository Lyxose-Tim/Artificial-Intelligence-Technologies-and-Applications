"""Entry point for ``eval`` jobs: closed, diag4, r6, r7a, r7b (plan §9.3).

    python evaluate.py --config runs/<run_id>/config.resolved.yaml

Exit codes as in train.py.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch

from tapp import paths
from tapp.config import load_config
from tapp.engine import setup_determinism
from tapp.evaluation import run_eval
from tapp.fileio import write_json
from tapp.runio import write_failure
from train import classify


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if cfg["run_kind"] != "eval":
        raise SystemExit("evaluate.py runs eval jobs only")
    run_dir = Path(args.run_dir) if args.run_dir else paths.run_dir(cfg["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        setup_determinism(cfg.get("seed", 916))
        met = run_eval(cfg, run_dir, torch.device(args.device))
        write_json(run_dir / "train_result.json", {"state": "complete", "protocol": cfg["protocol"]})
        print({k: v for k, v in met.items() if not isinstance(v, dict)} if isinstance(met, dict) else met)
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
