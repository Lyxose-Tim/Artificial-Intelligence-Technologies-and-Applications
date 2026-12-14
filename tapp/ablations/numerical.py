"""Independent A-OM acceptance. This never enters the formal method grid."""
import math
from dataclasses import asdict

import numpy as np
import torch

from tapp import numerics as num
from tapp.scoring.ot import OTConfig
from .common import POST, checked, require, save

AOM = OTConfig(lam=0., tau=1., strict_col=True, eps=.05, grad_iters=50)
SOURCES = [f"params/cost_matrices_{ds}_trained.npz" for ds in ("ssv2", "hmdb51")]


def cell(c):
    sr, pr, gr, ok = num.reference_grad(c, AOM)
    sem, plan, grad, info = num.autograd_grad(c, AOM)
    finite = all(torch.isfinite(v).all().item() for v in (c, sr, pr, gr, sem, plan, grad))
    errors = {}
    for key, err in (("max_dP", (plan - pr).abs()), ("max_dsem", (sem - sr).abs()),
                     ("max_grad_rel", num.rel_err(grad, gr))):
        value = float(err[ok].max()) if ok.any() else math.inf
        errors[key] = value if math.isfinite(value) else None
    return dict(**errors, max_dP_step=info.max_dP if math.isfinite(info.max_dP) else None,
                finite=finite, ref_fail=int((~ok).sum()), reference_ok=num.ref_fail_ok(ok),
                **{k: v if not isinstance(v, float) or math.isfinite(v) else None
                   for k, v in asdict(info).items() if k != "max_dP"})


def passes(c):
    return (c["finite"] and c["reference_ok"] and c["ref_fail"] * 20 <= c["n"]
            and not c["hit_max"] and c["grad_iters"] == 50
            and all(c[k] is not None and math.isfinite(c[k])
                    for k in ("max_dP", "max_dsem", "max_grad_rel", "row_res", "col_res", "max_dP_step"))
            and c["max_dP"] <= 1e-7 and c["max_dsem"] <= 1e-7 and c["max_grad_rel"] <= .01
            and c["row_res"] < 1e-9 and c["col_res"] < 1e-6)


def gate(report):
    cells = report["cells"]
    expected = {(src, s, m) for src in ("synthetic", "real") for s, m in num.SHAPES}
    require(report["PASS"] and report["device"] == "cuda" and report["seed"] == 7
            and report["ot"] == asdict(AOM) and report["rho"] == 1
            and report["sources"] == {k: POST[k] for k in SOURCES}
            and len(cells) == len(expected) and {(c["source"], c["S"], c["M"]) for c in cells} == expected
            and all(c["n"] == 20 and c["PASS"] and passes(c) for c in cells), "A-OM gate failed")


def run(source, out, device):
    real = {}
    for name in SOURCES:
        with np.load(checked(source, name, POST), allow_pickle=False) as z:
            for s, m in num.SHAPES:
                k = f"S{s}_M{m}"
                a = z[k]
                require(a.shape == (200, m, s) and np.isfinite(a).all(), (name, k))
                real.setdefault(k, []).append(a)
    cells = []
    for src, s, m, c in num.cell_iter({k: np.concatenate(v) for k, v in real.items()}, 20, seed=7):
        rec = dict(source=src, S=s, M=m, n=len(c), **cell(c.to(device)))
        rec["PASS"] = passes(rec)
        cells.append(rec)
        print(rec, flush=True)
    report = dict(ot=asdict(AOM), rho=AOM.rho, cells=cells, device=str(device), seed=7,
                  n_cells=len(cells), n_checks=sum(c["n"] for c in cells),
                  sources={k: POST[k] for k in SOURCES}, PASS=all(c["PASS"] for c in cells))
    save(out / "acceptance.json", report)
    if torch.device(device).type == "cuda":
        gate(report)
    else:
        require(report["PASS"], "Local CPU numerical check failed")
