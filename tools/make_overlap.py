"""R7-B overlapping-class list (plan §8.2): keyword pre-screen, then user confirmation, then frozen.

    python tools/make_overlap.py --propose      # writes params/overlap.proposed.yaml
    # the user reviews / edits, sets  confirmed: true  and saves it as params/overlap.yaml
    python tools/make_overlap.py --check        # validates params/overlap.yaml

For each direction src -> tgt the target test classes that overlap with any source class the source
model has seen (train classes; validation classes counted too by default, ``count_source_val``) are
listed. Known example: HMDB ``pour`` vs SSv2 train ``pouring something into something``.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import SPLIT_LABELS, hmdb_c, smsm_c  # noqa: E402
from tapp.fileio import read_yaml, write_yaml  # noqa: E402

NAMES = {"hmdb51": hmdb_c, "ssv2": smsm_c}
STOP = {"something", "of", "a", "the", "into", "onto", "from", "with", "without", "it", "up", "down", "to", "and",
        "so", "that", "its", "on", "in", "out", "behind", "next", "over", "one", "end", "part", "pretending", "or"}


def stem(w: str) -> str:
    w = w.lower()
    for suf in ("ing", "es", "s", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def words(name: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-zA-Z]+", name) if w.lower() not in STOP}


def labels(ds, splits):
    out = []
    for s in splits:
        lo, hi = SPLIT_LABELS[ds][s]
        out += list(range(lo, hi + 1))
    return out


def propose(count_source_val: bool = True) -> dict:
    res = {"confirmed": False, "count_source_val": count_source_val,
           "method": "shared content-word stems between class names (pre-screen only; user confirms)",
           "directions": {}}
    for src, tgt in (("ssv2", "hmdb51"), ("hmdb51", "ssv2")):
        src_l = labels(src, ["train", "val"] if count_source_val else ["train"])
        cands = []
        for t in labels(tgt, ["test"]):
            tw = words(NAMES[tgt][t])
            hits = [NAMES[src][s] for s in src_l if tw & words(NAMES[src][s])]
            if hits:
                cands.append({"label": t, "name": NAMES[tgt][t], "matches": hits})
        res["directions"][f"{src}_to_{tgt}"] = {
            "candidates": cands,
            "target_overlap_labels": [c["label"] for c in cands],
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--propose", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train-only", action="store_true", help="do not count source validation classes")
    args = ap.parse_args()
    if args.propose:
        out = paths.params_dir() / "overlap.proposed.yaml"
        r = propose(not args.train_only)
        write_yaml(out, r)
        for d, v in r["directions"].items():
            print(d, [c["name"] for c in v["candidates"]])
        print(f"-> {out}; review, set confirmed: true and save as params/overlap.yaml")
    if args.check:
        ov = read_yaml(paths.params_dir() / "overlap.yaml")
        assert ov.get("confirmed") is True, "not confirmed"
        for src, tgt in (("ssv2", "hmdb51"), ("hmdb51", "ssv2")):
            lab = ov["directions"][f"{src}_to_{tgt}"]["target_overlap_labels"]
            pool = [c for c in labels(tgt, ["test"]) if c not in lab]
            print(f"{src}->{tgt}: {len(lab)} overlapping, {len(pool)} non-overlapping target classes")
            assert len(pool) >= 5, "non-overlap pool must have at least 5 classes for 5-way episodes"


if __name__ == "__main__":
    main()
