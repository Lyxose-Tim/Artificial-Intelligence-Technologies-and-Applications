"""Result tables (plan §13). Numbers are read only from runs/<run_id>/ files (hard rule 2).

    python tools/summarize.py                 # -> reports/tables.md and reports/tables.json

Tables: 1 main results (B0, B1, B2, V0, V1; per seed, mean and range / std; three branches);
2 implementation differences (X1-X6, B0-B0-T and B0-B0-P paired bootstrap, diag4 with its caveat);
3 SSv2 mechanism ablation (B2, A-O, A-M, B3: paired differences vs B2, latency, OT iterations);
4 R7-B; 5 R7-A; score-scale table; tuning candidates; budget lock; S distribution; flags.
Missing runs are shown as "—" (never filled with planned values).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json, read_yaml, write_json  # noqa: E402
from tapp.metrics import paired_bootstrap  # noqa: E402
from tapp.runio import read_flags, read_status  # noqa: E402

X_TABLE = [
    ("X1", "semantic score: code = per-frame cosine averaged over 9 terms; paper Eq.14-15 = pool features then cosine",
     "models.py L103-106", "main line uses the code version (D1); B0-P trains the paper version"),
    ("X2", "semantic matrix [class x query] multiplied element-wise with visual [query x class]",
     "models.py L103-111; run.py L46, L51", "fixed (D2); B0-T keeps the old layout"),
    ("X3", "Eq.13 residual adds the next frame (q[frame+1]); paper adds the previous frame",
     "models.py L79-80", "kept (D9)"),
    ("X4", "num_gpus: 3 with DataParallel splits the 5 support videos 2/2/1 for Task-MSA",
     "config.yaml; models.py L25-27", "single GPU per episode (D5)"),
    ("X5", "validation loader points at the test list; validated once at epoch 9",
     "run.py L172-200, L78", "independent val list every 2,000 episodes (D7)"),
    ("X6", "MultiStepLR created but never assigned or stepped: constant learning rate",
     "run.py L18", "constant learning rate kept"),
]

DATASETS = ("ssv2", "hmdb51")
SEEDS = (916, 2026, 3407)


def metrics(run_id: str, proto: str = "closed"):
    p = paths.run_dir(f"eval-{proto}_{run_id}") / f"metrics_{proto}.json"
    return read_json(p) if p.exists() else None


def preds(run_id: str, proto: str = "closed"):
    p = paths.run_dir(f"eval-{proto}_{run_id}") / f"preds_{proto}.npz"
    return np.load(p) if p.exists() else None


def per_episode_acc(z, branch="fused"):
    return (z[branch].argmax(-1) == z["y"]).mean(1)


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def budget_of(run_id):
    p = paths.run_dir(run_id) / "config.resolved.yaml"
    return read_yaml(p).get("train_episodes") if p.exists() else None


def table1(md, js):
    md.append("## Table 1 — main results (closed set, 10,000 test episodes)\n")
    md.append("| dataset | method | budget | seeds | fused per seed | fused mean | range/std | vis mean | sem mean |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        for m in ("B0", "B1", "B2", "V0", "V1"):
            vals = {}
            for s in SEEDS:
                r = metrics(f"{m}_{ds}_s{s}")
                if r:
                    vals[s] = r
            if not vals:
                md.append(f"| {ds} | {m} | — | 0 | — | — | — | — | — |")
                continue
            fused = [v["acc_fused"]["mean"] for v in vals.values()]
            spread = (f"±{np.std(fused, ddof=1):.2f} (std)" if len(fused) >= 3 else
                      f"{max(fused) - min(fused):.2f} (range)" if len(fused) == 2 else "—")
            md.append(f"| {ds} | {m} | {budget_of(f'{m}_{ds}_s916')} | {len(vals)} | "
                      + ", ".join(f"s{s}: {v['acc_fused']['mean']:.2f}±{v['acc_fused']['ci95']:.2f}" for s, v in vals.items())
                      + f" | {np.mean(fused):.2f} | {spread} | {np.mean([v['acc_vis']['mean'] for v in vals.values()]):.2f}"
                      f" | {np.mean([v['acc_sem']['mean'] for v in vals.values()]):.2f} |")
            js.setdefault("table1", {})[f"{ds}/{m}"] = {str(s): v for s, v in vals.items()}
    md.append("")


def paired(a_run, b_run, proto="closed"):
    za, zb = preds(a_run, proto), preds(b_run, proto)
    if za is None or zb is None:
        return None
    if not np.array_equal(za["episode"], zb["episode"]):
        raise ValueError("episode lists differ")
    return paired_bootstrap(per_episode_acc(za), per_episode_acc(zb))


def table2(md, js):
    md.append("## Table 2 — implementation differences\n")
    md.append("| id | difference | location | handling |\n|---|---|---|---|")
    for row in X_TABLE:
        md.append("| " + " | ".join(row) + " |")
    md.append("\n| comparison (SSv2, seed 916) | diff (pp) | 95% bootstrap |\n|---|---|---|")
    for a, b in (("B0", "B0-T"), ("B0", "B0-P")):
        r = paired(f"{a}_ssv2_s916", f"{b}_ssv2_s916")
        md.append(f"| {a} − {b} | {fmt(r and r['diff'])} | [{fmt(r and r['lo'])}, {fmt(r and r['hi'])}] |")
        js.setdefault("table2", {})[f"{a}-{b}"] = r
    p = paths.run_dir("eval-diag4_B0_ssv2_s916") / "metrics_diag4.json"
    if p.exists():
        d = read_json(p)
        md.append("\n| checkpoint/group | vis | sem | fused |\n|---|---|---|---|")
        for k, v in d.items():
            if isinstance(v, dict):
                md.append(f"| {k} | {v['acc_vis']['mean']:.2f} | {v['acc_sem']['mean']:.2f} | {v['acc_fused']['mean']:.2f} |")
        md.append(f"\n> {d['note']}")
        js["diag4"] = d
    md.append("")


def table3(md, js):
    md.append("## Table 3 — SSv2 mechanism ablation (seed 916, paired vs B2)\n")
    md.append("| method | fused | diff vs B2 (pp) | 95% CI | eval latency (s/ep) | OT iters mean | HIT_MAX frac |")
    md.append("|---|---|---|---|---|---|---|")
    for m in ("B2", "A-O", "A-M", "B3"):
        r = metrics(f"{m}_ssv2_s916")
        d = paired(f"{m}_ssv2_s916", "B2_ssv2_s916") if m != "B2" else None
        md.append(f"| {m} | {fmt(r and r['acc_fused']['mean'])} | {fmt(d and d['diff'])} | "
                  f"[{fmt(d and d['lo'])}, {fmt(d and d['hi'])}] | {fmt(r and r['latency_s_mean'], 4)} | "
                  f"{fmt(r and r.get('ot_iters_mean'), 1)} | {fmt(r and r.get('ot_hit_max_frac'), 4)} |")
    md.append("")


def table_scale(md, js):
    md.append("## Score scales (closed-set, per method)\n")
    md.append("| run | vis mean±std [min,max] | sem mean±std [min,max] | fused mean±std |\n|---|---|---|---|")
    for d in sorted(paths.proj("runs").glob("eval-closed_*")) if paths.proj("runs").exists() else []:
        p = d / "metrics_closed.json"
        if p.exists():
            r = read_json(p)
            v, s, f = r["scale_vis"], r["scale_sem"], r["scale_fused"]
            md.append(f"| {d.name[12:]} | {v['mean']:.3f}±{v['std']:.3f} [{v['min']:.3f},{v['max']:.3f}] | "
                      f"{s['mean']:.3f}±{s['std']:.3f} [{s['min']:.3f},{s['max']:.3f}] | {f['mean']:.2f}±{f['std']:.2f} |")
    md.append("\nB3 (Soft-DTW) and B0-P (pooled) semantic scores are on a different scale from the P-based methods.\n")


def table_r7(md, js):
    md.append("## Table 4 — R7-B cross-dataset\n\n| source run | target | all classes | non-overlap |\n|---|---|---|---|")
    for d in sorted(paths.proj("runs").glob("eval-r7b_*")) if paths.proj("runs").exists() else []:
        p = d / "metrics_r7b.json"
        if p.exists():
            r = read_json(p)
            md.append(f"| {d.name[9:]} | {r['target_dataset']} | {r['r7b']['acc_fused']['mean']:.2f} | "
                      f"{r['r7b_nooverlap']['acc_fused']['mean']:.2f} |")
    md.append("\n## Table 5 — R7-A open set\n\n| run | signal | AUROC | OSCR | known acc (fused) |\n|---|---|---|---|---|")
    for d in sorted(paths.proj("runs").glob("eval-r7a_*")) if paths.proj("runs").exists() else []:
        p = d / "metrics_r7a.json"
        if p.exists():
            r = read_json(p)
            is_v1 = d.name[9:].startswith("V1_")
            for sig in ("MSP", "match_entropy", "pred_entropy"):
                if sig in r and (sig != "match_entropy" or is_v1):  # §8.1: matching entropy is V1 only
                    md.append(f"| {d.name[9:]} | {sig} | {r[sig]['auroc']:.4f} | {r[sig]['oscr']:.4f} | "
                              f"{r['known_acc_fused']['mean']:.2f} |")
    md.append("\nThe 95%-known-acceptance operating point is fitted per signal on r7a_val "
              "(metrics_r7a.json: operating_points); the table reports threshold-free AUROC / OSCR.\n")


def appendix(md, js):
    md.append("## Appendix\n")
    for f in ("budget_lock.yaml", "ssv2_C.yaml", "hmdb51_C.yaml", "ssv2_B3.yaml", "ot_grad.yaml"):
        p = paths.params_dir() / f
        if p.exists():
            js[f] = read_yaml(p)
            md.append(f"- `{f}`: selected = {js[f].get('selected', js[f].get('ssv2_train_episodes', js[f].get('k_grad')))}")
    md.append("\n| run | STATUS | FLAGS |\n|---|---|---|")
    if paths.proj("runs").exists():
        for d in sorted(paths.proj("runs").iterdir()):
            fl = read_flags(d)
            if fl or read_status(d) == "FAILED":
                md.append(f"| {d.name} | {read_status(d)} | {fl} |")


def main():
    md, js = ["# Results tables (generated from runs/; no planned values)\n"], {}
    for f in (table1, table2, table3, table_scale, table_r7, appendix):
        f(md, js)
    out = paths.proj("reports", "tables.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json(paths.proj("reports", "tables.json"), js)
    print("->", out)


if __name__ == "__main__":
    main()
