"""Steps ③ and ④ of plan §9.5.

    python tools/numerics.py --select-kgrad --gpu 0     # -> params/ot_grad.yaml, reports/numerics_kgrad.json
    python tools/numerics.py --accept --gpu 0           # -> params/numerics_report.json (must PASS)
    python tools/numerics.py --accept --tag trained     # post-hoc re-check with trained B2 matrices (§4.4)
    python tools/numerics.py --select-kgrad --tag trained   # same, K table -> reports/numerics_kgrad_trained.json only

Uses params/cost_matrices_{ssv2,hmdb51}[_<tag>].npz from step ② as the real matrices (b) and uniform
synthetic matrices (a); covers every lambda / tau candidate of B2, A-O, A-M, S in {2,3,4}, M in {7,15}.
Both datasets' files are required; the real matrices of the two datasets are pooled per (S, M) group and
every group must allow --n draws without replacement (8 configs x 2 sources x 6 shapes = 96 cells).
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
    from tapp.numerics import NumericsInputError, accept, check_real, select_kgrad

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real, sources = {}, {}
    missing = []
    for ds in ("ssv2", "hmdb51"):
        p = paths.params_dir() / (f"cost_matrices_{ds}" + (f"_{args.tag}" if args.tag else "") + ".npz")
        if not p.exists():
            missing.append(str(p))
            continue
        z = np.load(p)
        groups = {k: int(len(z[k])) for k in z.files if k.startswith("S")}
        empty = [f"S{S}_M{M}" for S in (2, 3, 4) for M in (7, 15) if groups.get(f"S{S}_M{M}", 0) == 0]
        if empty:
            sys.exit(f"{p}: shape groups missing or empty: {empty} (rerun export_cost_matrices.py)")
        sources[ds] = {"file": p.name, "groups": groups, "meta": str(z["meta"]) if "meta" in z.files else None}
        for k in groups:
            real.setdefault(k, []).append(z[k])
    if missing:
        sys.exit(f"real cost matrices missing: {missing} (run tools/export_cost_matrices.py for both datasets)")
    real = {k: np.concatenate(v) for k, v in real.items()}
    try:
        check_real(real, args.n)
    except NumericsInputError as e:
        sys.exit(str(e))

    if args.select_kgrad:
        res = select_kgrad(real, dev, args.n)
        res["real_sources"] = sources
        if args.tag:  # post-hoc re-check (§4.4): report only, never touches ot_grad.yaml / the G1 report
            write_json(paths.proj("reports", f"numerics_kgrad_{args.tag}.json"), res)
            print(f"[{args.tag}] smallest K with max rel. grad error <= 1%: {res['k_grad']} (in use: "
                  f"{read_yaml(paths.params_dir() / 'ot_grad.yaml')['k_grad']}); reference_ok={res['reference_ok']}")
            return
        write_json(paths.proj("reports", "numerics_kgrad.json"), res)
        if not res["reference_ok"]:
            sys.exit("reference failures > 5% in at least one cell: step ③ fails; report to the user")
        write_yaml(paths.params_dir() / "ot_grad.yaml",
                   {"k_grad": res["k_grad"], "rule": res["rule"], "report": "reports/numerics_kgrad.json"})
        print(f"K_grad = {res['k_grad']} ({res['n_distinct_cells']}/{res['expected_cells']} cells, "
              f"{res['n_matrices']} matrices)")
    else:
        k = args.k_grad or read_yaml(paths.params_dir() / "ot_grad.yaml")["k_grad"]
        k = k if k == "full" else int(k)
        res = accept(real, k, dev, args.n)
        res["real_sources"] = sources
        name = "numerics_report.json" if not args.tag else f"numerics_report_{args.tag}.json"
        write_json(paths.params_dir() / name, res)
        print(("PASS" if res["PASS"] else "FAIL"), f"({res['n_distinct_cells']}/{res['expected_cells']} cells, "
              f"{res['n_matrices']} matrices)", "->", paths.params_dir() / name)
        sys.exit(0 if res["PASS"] else 1)


if __name__ == "__main__":
    main()
