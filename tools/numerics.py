"""Steps ③ and ④ of plan §9.5.

    python tools/numerics.py --select-kgrad --gpu 0     # -> params/ot_grad.yaml, reports/numerics_kgrad.json
    python tools/numerics.py --accept --gpu 0           # -> params/numerics_report.json (must PASS)
    python tools/numerics.py --accept --tag trained     # post-hoc re-check with trained B2 matrices (§4.4)

Uses params/cost_matrices_{ssv2,hmdb51}[_<tag>].npz from step ② as the real matrices (b) and uniform
synthetic matrices (a); covers every lambda / tau candidate of B2, A-O, A-M, S in {2,3,4}, M in {7,15}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select-kgrad", action="store_true")
    g.add_argument("--accept", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--k-grad", default=None, help="override (default: params/ot_grad.yaml)")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    import torch

    from tapp import paths
    from tapp.fileio import read_yaml, write_json, write_yaml
    from tapp.numerics import accept, select_kgrad

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = {}
    for ds in ("ssv2", "hmdb51"):
        p = paths.params_dir() / (f"cost_matrices_{ds}" + (f"_{args.tag}" if args.tag else "") + ".npz")
        if p.exists():
            z = np.load(p)
            for k in z.files:
                if k.startswith("S"):
                    real.setdefault(k, []).append(z[k])
        else:
            print(f"WARNING: {p} missing")
    real = {k: np.concatenate(v) for k, v in real.items()} or None
    if real is None:
        sys.exit("no real cost matrices: run tools/export_cost_matrices.py first (step ②)")

    if args.select_kgrad:
        res = select_kgrad(real, dev, args.n)
        write_json(paths.proj("reports", "numerics_kgrad.json"), res)
        if not res["reference_ok"]:
            sys.exit("reference failures > 5% in at least one cell: step ③ fails; report to the user")
        write_yaml(paths.params_dir() / "ot_grad.yaml",
                   {"k_grad": res["k_grad"], "rule": res["rule"], "report": "reports/numerics_kgrad.json"})
        print(f"K_grad = {res['k_grad']}")
    else:
        k = args.k_grad or read_yaml(paths.params_dir() / "ot_grad.yaml")["k_grad"]
        k = k if k == "full" else int(k)
        res = accept(real, k, dev, args.n)
        name = "numerics_report.json" if not args.tag else f"numerics_report_{args.tag}.json"
        write_json(paths.params_dir() / name, res)
        print(("PASS" if res["PASS"] else "FAIL"), "->", paths.params_dir() / name)
        sys.exit(0 if res["PASS"] else 1)


if __name__ == "__main__":
    main()
