"""Collect the evidence for gate G0 (step ①) or G1 (steps ②-⑥) into one markdown report for the user.

    python tools/gate_report.py --g0      # -> reports/G0_report.md
    python tools/gate_report.py --g1      # -> reports/G1_report.md

G0 runs ``pytest`` itself (CPU) and reads the reports written by gpu_selftest.py, baseline_accept.py,
make_inits.py --verify (re-run here), prepare_data.py --audit and make_episodes.py (sha256 files).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json, read_yaml  # noqa: E402

CODE = Path(__file__).resolve().parent.parent


def _run(cmd):
    r = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-3000:]


def g0() -> list[str]:
    md = ["# G0 report (plan §9.5 step ①)", ""]
    code, out = _run([sys.executable, "-m", "pytest", "-q"])
    md += [f"## pytest: {'PASS' if code == 0 else 'FAIL'}", "```", out.strip()[-1500:], "```"]
    code, out = _run([sys.executable, "tools/make_inits.py", "--verify"])
    md += [f"## init files: {'PASS' if code == 0 else 'FAIL'}", "```", out.strip(), "```"]
    for f in sorted(paths.proj("reports").glob("gpu_selftest_*.json")):
        r = read_json(f)
        md.append(f"## {f.name}: {'PASS' if r['PASS'] else 'FAIL'} ({r['device_name']})")
        for m, c in r["checks"].items():
            md.append(f"- {m}: {c}")
    for f in sorted(paths.proj("reports").glob("baseline_accept_*.json")):
        r = read_json(f)
        md.append(f"## {f.name}: {'PASS' if r['PASS'] else 'FAIL'}")
        for k, v in r.items():
            if isinstance(v, dict):
                md.append(f"- {k}: PASS={v.get('PASS')} " + str({kk: vv for kk, vv in v.items() if kk not in ('PASS', 'errors')})[:400])
    for ds in ("hmdb51", "ssv2"):
        a = paths.data_dir(ds) / "audit" / "data_audit.json"
        if a.exists():
            r = read_json(a)
            dec = (paths.data_dir(ds) / "audit" / "decisions.yaml").exists()
            md.append(f"## data audit {ds}: {r['n_videos']} videos, {r['n_anomalies']} anomalies"
                      f"{' (decisions.yaml present)' if dec else ''}")
        eps = sorted((paths.episodes_dir() / ds).glob("*.sha256"))
        md.append(f"## episode manifests {ds}: " + ", ".join(e.name.replace('.json.sha256', '') for e in eps))
    return md


def g1() -> list[str]:
    md = ["# G1 report (plan §9.5 steps ②-⑥)", ""]
    for ds in ("ssv2", "hmdb51"):
        p = paths.params_dir() / f"cost_matrices_{ds}.npz"
        md.append(f"- ② cost matrices {ds}: {'present' if p.exists() else 'MISSING'}")
        if p.exists():
            import json

            import numpy as np

            meta = json.loads(str(np.load(p)["meta"]))
            md.append(f"  texts {meta.get('texts')}; Tv-reachable S in val {meta.get('tv_reachable_S_in_val')}")
            for g, c in sorted(meta.get("counts", {}).items()):
                md.append(f"  - {g}: {c}")
    kg = paths.params_dir() / "ot_grad.yaml"
    if kg.exists():
        md.append(f"- ③ K_grad = {read_yaml(kg)['k_grad']}")
        rep = read_json(paths.proj("reports", "numerics_kgrad.json"))
        md.append(f"  reference_ok {rep.get('reference_ok')}; cells {rep.get('n_distinct_cells')}/"
                  f"{rep.get('expected_cells')}; matrices {rep.get('n_matrices')}")
        md += ["", "| method | source | S | M | ref fail | K10 | K30 | K50 | K100 |", "|---|---|---|---|---|---|---|---|---|"]
        for c in rep["cells"]:
            md.append(f"| {c['method']} | {c['source']} | {c['S']} | {c['M']} | {c['ref_fail']} | "
                      + " | ".join(f"{c[f'max_rel_err_K{k}']:.2e}" for k in (10, 30, 50, 100)) + " |")
    nr = paths.params_dir() / "numerics_report.json"
    if nr.exists():
        r = read_json(nr)
        md += ["", f"- ④ numerics acceptance: {'PASS' if r['PASS'] else 'FAIL'} (K_grad {r['k_grad']}; cells "
               f"{r.get('n_distinct_cells')}/{r.get('expected_cells')}; matrices {r.get('n_matrices')})", "",
               "| method | source | S | M | max dP | max dsem | grad rel | iters med/max | fwd+bwd s | pass |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for c in r["cells"]:
            md.append(f"| {c['method']} | {c['source']} | {c['S']} | {c['M']} | {c['max_dP']:.1e} | {c['max_dsem']:.1e} | "
                      f"{c['max_grad_rel']:.1e} | {c['iters_median']:.0f}/{c['iters_max']} | {c['episode_fwd_bwd_s']:.4f} | {c['PASS']} |")
    cal = paths.params_dir() / "calib.json"
    if cal.exists():
        c = read_json(cal)
        md += ["", f"- ⑤ calibration ({c.get('device')}): train s/episode {c['train']}", f"  eval s/episode {c['eval']}",
               f"  concurrency {c.get('concurrency')}"]
    bs = paths.proj("reports", "budget_simulate.json")
    if bs.exists():
        b = read_json(bs)
        md += ["", f"- ⑥ H0 {b.get('h0')}  submit {b.get('submit')}  freeze {b.get('freeze')}  first batch {b.get('first_batch')}"]
        for E in ("E10000", "E20000"):
            if E in b:
                v = b[E]
                md.append(f"  - {E}: ok={v['ok']} (train before freeze {v['c1_train_before_freeze']}, eval within 4 h "
                          f"{v['c2_eval_within_4h']}, GPU hours {v['gpu_hours_needed']:.0f}/{v['gpu_hours_available']:.0f} "
                          f"<= 80% {v['c3_gpu_hours']}); late {v['late_train_jobs']}")
    for f in ("budget_simulate.json", "budget_first_batch.json"):
        p = paths.proj("reports", f)
        if p.exists():
            md += ["", f"- ⑥ {f}: ```{read_json(p)}```"[:3000]]
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", action="store_true")
    ap.add_argument("--g1", action="store_true")
    args = ap.parse_args()
    for flag, f, name in ((args.g0, g0, "G0_report.md"), (args.g1, g1, "G1_report.md")):
        if flag:
            out = paths.proj("reports", name)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(f()) + "\n", encoding="utf-8")
            print("->", out)


if __name__ == "__main__":
    main()
