"""Frozen inputs and output conventions shared by the exploratory analyses."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tapp import paths
from tapp.fileio import read_json, sha256_file

HERE = Path(__file__).resolve().parent
ARCHIVE = paths.CODE_ROOT / "posthoc_8921e96"
METHODS = ("B2", "A-O", "A-M", "A-OM")
SWAPS = ("B2_ssv2_s916", "B2_ssv2_s2026", "A-O_ssv2_s916")
NEW = ("A-OM_ssv2_s916", "A-O_ssv2_s2026", "A-M_ssv2_s2026", "A-OM_ssv2_s2026")
BRANCHES = ("vis", "sem", "fused")
VARIANTS = ("own", "constref", "fixed", "uniform")


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def save(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)
    with path.open("x", encoding="utf8") as stream:
        stream.write(data + "\n")


def arrays(path, **values):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def sums(path):
    return {line[66:]: line[:64] for line in path.read_text(encoding="utf8").splitlines()}


FORMAL = sums(HERE / "formal.sha256")
POST = sums(ARCHIVE / "results_SHA256SUMS.txt")


def checked(root, name, table=FORMAL):
    path = root / name
    require(sha256_file(path) == table[name], f"Input hash mismatch: {path}")
    return path


def p1_file(source, rid):
    return checked(source, f"posthoc/swap/{rid}_swap_val.npz", POST)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_order(data, count=500):
    require(np.array_equal(data["episode"], np.arange(count)), "Unexpected episode order")
    require(np.array_equal(data["y"], np.tile(np.arange(5), (count, 1))), "Unexpected labels")


def check_scores(x, count):
    require(x.shape == (count, 5, 5) and np.isfinite(x).all(), "Invalid query-class scores")


def load_swap(source, rid):
    z = load_arrays(p1_file(source, rid))
    check_order(z)
    rec = read_json(ARCHIVE / "swap_summary.json")[rid]
    require(rec["split"] == "val" and rec["n_episodes"] == 500, rid)
    check_scores(z["vis"], 500)
    for v in VARIANTS:
        s, f = z[v + "_sem"], z[v + "_fused"]
        for key, scores in (("sem", s), ("fused", f)):
            check_scores(scores, 500)
            acc = 100 * (scores.argmax(-1) == z["y"]).mean()
            require(abs(acc - rec[v]["acc_" + key]) < 1e-5, (rid, v, key))
        require(np.array_equal(z["vis"] * s * 64, f), f"{rid} {v} multiplication")
    if rid.startswith("A-O_"):
        for key in ("_sem", "_fused"):
            require(np.array_equal(z["constref" + key], z["uniform" + key]), "A-O equivalence")
    return z
