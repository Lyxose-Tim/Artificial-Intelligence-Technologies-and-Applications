"""Generate all episode manifests (plan §5.4) with fixed seeds and sha256 files.

    python tools/make_episodes.py --dataset hmdb51 --all
    python tools/make_episodes.py --dataset ssv2 --all
    python tools/make_episodes.py --r7b            # needs params/overlap.yaml (confirmed: true)

Manifests: $PROJ/episodes/<ds>/{train_s916,train_s2026,train_s3407,val,test,r6,r7a_val,r7a_test}.json
and $PROJ/episodes/<tgt>/r7b_<src>_to_<tgt>[_nooverlap].json. Existing manifests are never overwritten
unless --force (they are frozen once runs use them). Refuses to run while the data audit has
anomalies without a decision file (audit/decisions.yaml).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import canonical_dataset, data_dirname  # noqa: E402
from tapp.data.episodes import make_manifest, save_manifest  # noqa: E402
from tapp.fileio import read_json, read_yaml  # noqa: E402

# fixed manifest seeds (training manifests use the run seed)
SEEDS = {"val": 11, "test": 12, "r6": 13, "r7a_val": 14, "r7a_test": 15, "r7b": 16, "r7b_nooverlap": 17}
COUNTS = {"train": 20000, "val": 500, "test": 10000, "r6": 300, "r7a": 1000, "r7b": 1000}
TRAIN_SEEDS = (916, 2026, 3407)


def ann_rel(ds: str, split: str) -> str:
    return f"data/{data_dirname(ds)}/annotations/{split}.txt"


def check_audit(ds: str, allow: bool) -> None:
    a = paths.data_dir(ds) / "audit" / "data_audit.json"
    if not a.exists():
        msg = f"{a} missing: run tools/prepare_data.py --audit first"
        if allow:
            print("WARNING:", msg)
            return
        sys.exit(msg)
    rep = read_json(a)
    if rep["n_anomalies"]:
        dec = paths.data_dir(ds) / "audit" / "decisions.yaml"
        if not dec.exists():
            msg = f"{rep['n_anomalies']} audit anomalies without {dec}; the user must decide first"
            if allow:
                print("WARNING:", msg)
                return
            sys.exit(msg)
        problems = decision_problems(rep, read_yaml(dec))
        if problems:
            sys.exit(f"{dec} does not settle the audit:\n  - " + "\n  - ".join(problems))
        print(f"{ds}: {rep['n_anomalies']} audit anomalies covered by {dec.name}")


def decision_problems(audit: dict, dec: dict) -> list[str]:
    """decisions.yaml must name the dataset, the decider and a decision for every anomalous video.

    Only "keep" is implemented (the video stays; sampling uses the decoded count in annotations/*.txt).
    """
    probs = []
    if dec.get("dataset") != audit.get("dataset"):
        probs.append(f"dataset {dec.get('dataset')!r} != audit {audit.get('dataset')!r}")
    if not dec.get("decided_by") or str(dec.get("decided_by")).startswith("<"):
        probs.append("decided_by missing")
    vids = dec.get("videos") or {}
    missing = [a["video"] for a in audit["anomalies"] if a["video"] not in vids]
    if missing:
        probs.append(f"{len(missing)} anomalous video(s) without a decision, e.g. {missing[:3]}")
    bad = sorted({str(v.get("decision")) if isinstance(v, dict) else "<not a mapping>"
                  for v in vids.values() if not (isinstance(v, dict) and v.get("decision") == "keep")})
    if bad:
        probs.append(f"unsupported decision(s) {bad}: only 'keep' is implemented")
    return probs


def write(m: dict, ds: str, name: str, force: bool) -> None:
    out = paths.episodes_dir() / ds / f"{name}.json"
    if out.exists() and not force:
        print(f"exists, kept: {out}")
        return
    h = save_manifest(m, out)
    print(f"{out}  {m['n_episodes']} episodes  sha256={h[:16]}")


def gen(ds: str, name: str, split: str, n: int, seed: int, kind: str, force: bool, **kw) -> None:
    ann = paths.proj(ann_rel(ds, split))
    m = make_manifest(name, ds, split, ann, n, seed, kind=kind, annotation_rel=ann_rel(ds, split), **kw)
    write(m, ds, name, force)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="subset of: train val test r6 r7a")
    ap.add_argument("--r7b", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-audit-anomalies", action="store_true")
    args = ap.parse_args()

    if args.dataset:
        ds = canonical_dataset(args.dataset)
        check_audit(ds, args.allow_audit_anomalies)
        what = set(args.only or ["train", "val", "test", "r6", "r7a"]) if (args.all or args.only) else set()
        if "train" in what:
            for s in TRAIN_SEEDS:
                gen(ds, f"train_s{s}", "train", COUNTS["train"], s, "train", args.force)
        if "val" in what:
            gen(ds, "val", "val", COUNTS["val"], SEEDS["val"], "closed", args.force)
        if "test" in what:
            gen(ds, "test", "test", COUNTS["test"], SEEDS["test"], "closed", args.force)
        if "r6" in what:
            gen(ds, "r6", "test", COUNTS["r6"], SEEDS["r6"], "closed", args.force)
        if "r7a" in what:
            gen(ds, "r7a_val", "val", COUNTS["r7a"], SEEDS["r7a_val"], "r7a", args.force)
            gen(ds, "r7a_test", "test", COUNTS["r7a"], SEEDS["r7a_test"], "r7a", args.force)

    if args.r7b:
        ov_path = paths.params_dir() / "overlap.yaml"
        if not ov_path.exists():
            sys.exit("params/overlap.yaml missing (tools/make_overlap.py --propose, then user confirmation)")
        ov = read_yaml(ov_path)
        if not ov.get("confirmed"):
            sys.exit("params/overlap.yaml is not confirmed by the user (confirmed: true)")
        for src, tgt in (("ssv2", "hmdb51"), ("hmdb51", "ssv2")):
            name = f"r7b_{src}_to_{tgt}"
            gen(tgt, name, "test", COUNTS["r7b"], SEEDS["r7b"], "closed", args.force)
            over = set(ov["directions"][f"{src}_to_{tgt}"]["target_overlap_labels"])
            from tapp.data.episodes import read_annotation

            labels = sorted({r[2] for r in read_annotation(paths.proj(ann_rel(tgt, "test")))})
            pool = [c for c in labels if c not in over]
            gen(tgt, name + "_nooverlap", "test", COUNTS["r7b"], SEEDS["r7b_nooverlap"], "closed", args.force,
                class_pool=pool)


if __name__ == "__main__":
    main()
