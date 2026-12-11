"""Freeze the list of SSv2 test videos used for the alignment figure (plan §13, Fig. 1).

Must run before any result is looked at; the choice depends only on a fixed seed and the test manifest.

    python tools/make_vis_list.py [--n 18]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import class_key  # noqa: E402
from tapp.data.episodes import load_manifest, read_annotation  # noqa: E402
from tapp.fileio import write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = paths.proj("reports", "vis_list.json")
    if out.exists():
        sys.exit(f"{out} exists and is frozen")
    m = load_manifest(paths.episodes_dir() / "ssv2" / "test.json")
    rows = read_annotation(paths.resolve(m["annotation"]))
    rng = np.random.default_rng(args.seed)
    pos = rng.choice(len(m["episodes"]), size=args.n, replace=False)
    items = []
    for p in pos:
        ep = m["episodes"][int(p)]
        slot = int(rng.integers(len(ep["classes"])))
        vid = ep["query"][slot][0]
        items.append({"episode_pos": int(p), "query_slot": slot, "video": rows[vid][0],
                      "class": class_key("ssv2", ep["classes"][slot])})
    write_json(out, {"created": dt.datetime.now().isoformat(timespec="seconds"), "seed": args.seed, "items": items})
    print(out, len(items))


if __name__ == "__main__":
    main()
