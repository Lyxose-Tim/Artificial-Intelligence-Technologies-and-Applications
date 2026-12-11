"""Corpus quality control and freezing (plan §5.3).

    python tools/check_corpus.py --dataset hmdb51 --corpus corpus_v/classes_hmdb51.yml
    python tools/check_corpus.py --dataset all                    # Tv + both paraphrases, both datasets
    python tools/check_corpus.py --sign --reviewer <name>          # after every review item is ticked

Hard checks (failing blocks V0 / V1): keys identical to hmdb_c / smsm_c; n_stages in {2,3,4} and equal
to the list length; every full prompt passes ``clip.tokenize(truncate=False)`` (<= 77 tokens);
paraphrases keep the per-class stage count; raw outputs and metadata exist.
Review prompts (written to corpus_v/QC_review.md as unticked boxes "- [ ]" for the user):
CLIP text cosine >= 0.95 between stages of one class; duplicate sentences; negation words
(not / without / fail / pretend) lost or added vs T0; direction words changed; success / failure state
changed; label object words lost; stage order inconsistent with T0; stage length outside 4-25 words.
``--sign`` writes corpus_v/QC_PASS with the sha256 of every corpus and raw file; the corpus is then frozen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import CLASSNAMES, canonical_dataset  # noqa: E402
from tapp.corpus import load_corpus, parse_corpus_dict, prompt  # noqa: E402
from tapp.fileio import read_yaml, sha256_file, write_json  # noqa: E402

NEG = ("not", "without", "fail", "fails", "failing", "pretend", "pretending", "pretends", "never", "no")
DIR = ("left", "right", "up", "down", "into", "out of", "onto", "towards", "away", "behind", "under", "over")
STATE = ("succeed", "succeeds", "success", "successfully", "fail", "fails", "falls", "collapse", "collapsing",
         "break", "breaks", "until")
STOP = {"something", "a", "the", "of", "and", "it", "its", "to", "so", "that", "with", "on", "in", "one", "end",
        "part", "your", "camera", "pretending", "without", "not", "into", "onto", "from", "up", "down", "out"}


def words(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def has(text: str, w: str) -> bool:
    return re.search(r"\b" + re.escape(w) + r"\b", text.lower()) is not None


def hard_checks(ds: str, stages: dict, require_n: bool, raw_meta: dict | None, root: Path) -> list[str]:
    import clip

    errs = []
    keys = CLASSNAMES[ds]
    missing = [k for k in keys if k not in stages]
    extra = [k for k in stages if k not in keys]
    if missing:
        errs.append(f"missing keys: {missing[:5]} ({len(missing)})")
    if extra:
        errs.append(f"unknown keys: {extra[:5]} ({len(extra)})")
    for k, lst in stages.items():
        if not 2 <= len(lst) <= 4:
            errs.append(f"{k}: n_stages {len(lst)} not in {{2,3,4}}")
        for s in lst:
            try:
                clip.tokenize([prompt(k, s)], truncate=False)
            except RuntimeError as e:
                errs.append(f"{k}: prompt too long ({e})")
    if require_n and raw_meta is not None:
        for k, v in raw_meta.items():
            if isinstance(v, dict) and not str(k).startswith("_") and v.get("n_stages") != len(v.get("sub_act_en_li", [])):
                errs.append(f"{k}: n_stages field != list length")
    if raw_meta is not None:
        meta = raw_meta.get("_meta", {})
        for need in ("model", "prompt_id", "date", "raw_files"):
            if not meta.get(need):
                errs.append(f"_meta.{need} missing")
        for f in meta.get("raw_files", []):
            if not (root / "raw" / f).exists():
                errs.append(f"raw file missing: raw/{f}")
    return errs


def review(ds: str, stages: dict, t0: dict, clip_model=None) -> list[str]:
    items = []
    for k, lst in stages.items():
        ref = " ".join(t0[k])
        new = " ".join(lst)
        if len(set(lst)) < len(lst):
            items.append(f"{k}: duplicate sentences")
        for w in NEG:
            if has(ref, w) != has(new, w):
                items.append(f"{k}: negation word '{w}' {'lost' if has(ref, w) else 'added'}")
        for w in DIR:
            if has(ref, w) != has(new, w):
                items.append(f"{k}: direction word '{w}' {'lost' if has(ref, w) else 'added'}")
        for w in STATE:
            if has(ref, w) != has(new, w):
                items.append(f"{k}: state word '{w}' {'lost' if has(ref, w) else 'added'}")
        for w in set(words(k)) - STOP:
            stem = w[:5]
            if not any(x.startswith(stem) for x in words(new)):
                items.append(f"{k}: label word '{w}' not found in the stages")
        for j, s in enumerate(lst):
            n = len(words(s))
            if not 4 <= n <= 25:
                items.append(f"{k}: stage {j + 1} has {n} words")
        # order: best-matching new stage for every T0 stage must be non-decreasing
        match = []
        for s0 in t0[k]:
            w0 = set(words(s0)) - STOP
            scores = [len(w0 & (set(words(s)) - STOP)) for s in lst]
            match.append(max(range(len(lst)), key=lambda j: (scores[j], -j)) if max(scores) > 0 else None)
        m = [x for x in match if x is not None]
        if any(b < a for a, b in zip(m, m[1:])):
            items.append(f"{k}: stage order may differ from T0 (matches {match})")
    if clip_model is not None:
        import torch

        model, dev = clip_model
        import clip

        with torch.no_grad():
            for k, lst in stages.items():
                f = model.encode_text(clip.tokenize(lst).to(dev)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                sim = f @ f.t()
                for a in range(len(lst)):
                    for b in range(a + 1, len(lst)):
                        if sim[a, b] >= 0.95:
                            items.append(f"{k}: stages {a + 1} and {b + 1} CLIP cosine {sim[a, b]:.3f} >= 0.95")
    return items


def load_clip_text():
    try:
        import clip
        import torch

        model, _ = clip.load(str(paths.clip_path()), device="cpu", jit=False)
        return model.eval(), "cpu"
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: CLIP model unavailable ({e}); cosine review items skipped")
        return None


def check_one(ds: str, path: Path, kind: str, root: Path, clip_model, ref_counts: dict | None) -> tuple[list, list, dict]:
    raw = read_yaml(path)
    stages = parse_corpus_dict(raw)
    errs = hard_checks(ds, stages, kind == "Tv", raw, root)
    if ref_counts is not None:
        for k, n in ref_counts.items():
            if k in stages and len(stages[k]) != n:
                errs.append(f"{k}: paraphrase has {len(stages[k])} stages, source {n}")
    t0 = load_corpus(ds, "T0").stages
    items = review(ds, stages, t0, clip_model)
    dist = dict(sorted(Counter(len(v) for v in stages.values()).items()))
    return errs, items, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--corpus", default=None, help="single file to check (Tv format)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--sign", action="store_true")
    ap.add_argument("--reviewer", default=None)
    args = ap.parse_args()
    root = Path(args.root) if args.root else paths.proj_root()
    qc_dir = root / "corpus_v"
    if args.sign:
        return sign(root, args.reviewer)
    clip_model = None if args.no_clip else load_clip_text()
    dss = ["hmdb51", "ssv2"] if args.dataset == "all" else [canonical_dataset(args.dataset)]
    report, all_items, ok = {}, [], True
    for ds in dss:
        targets = []
        if args.corpus:
            targets.append(("Tv", Path(args.corpus), None))
        else:
            tv = root / "corpus_v" / f"classes_{ds}.yml"
            targets.append(("Tv", tv, None))
            t0_counts = {k: len(v) for k, v in load_corpus(ds, "T0").stages.items()}
            targets.append(("T0alt", root / "corpus_alt" / f"T0_{ds}.yml", t0_counts))
            if tv.exists():
                tv_counts = {k: len(v) for k, v in parse_corpus_dict(read_yaml(tv)).items()}
                targets.append(("Tvalt", root / "corpus_alt" / f"Tv_{ds}.yml", tv_counts))
        for kind, p, refc in targets:
            if not p.exists():
                print(f"[{ds}/{kind}] MISSING {p}")
                ok = False
                continue
            errs, items, dist = check_one(ds, p, kind, root, clip_model, refc)
            ok &= not errs
            report[f"{ds}/{kind}"] = {"file": str(p), "hard_errors": errs, "review": items, "S_distribution": dist}
            all_items += [f"[{ds}/{kind}] {i}" for i in items]
            print(f"[{ds}/{kind}] hard errors: {len(errs)}  review items: {len(items)}  S distribution: {dist}")
            for e in errs[:20]:
                print("   HARD:", e)
            if kind == "Tv" and dist.get(3, 0) >= 0.9 * sum(dist.values()):
                print("   NOTE: almost all classes have S = 3; V1 - B2 has limited explanatory power (§5.3)")
    qc_dir.mkdir(parents=True, exist_ok=True)
    write_json(qc_dir / "QC_report.json", {"hard_pass": ok, "date": dt.datetime.now().isoformat(timespec="seconds"),
                                           "results": report})
    md = ["# Corpus review (tick every item after checking: - [x])", ""]
    md += [f"- [ ] {i}" for i in all_items] or ["(no review items)"]
    (qc_dir / "QC_review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"hard checks {'PASSED' if ok else 'FAILED'}; review list -> {qc_dir / 'QC_review.md'}")
    sys.exit(0 if ok else 1)


def sign(root: Path, reviewer: str | None):
    qc = root / "corpus_v"
    rep = read_yaml(qc / "QC_report.json") if (qc / "QC_report.json").exists() else None
    if not rep or not rep.get("hard_pass"):
        sys.exit("hard checks have not passed (run check_corpus.py first)")
    review = (qc / "QC_review.md").read_text(encoding="utf-8")
    open_items = [l for l in review.splitlines() if l.startswith("- [ ]")]
    if open_items:
        sys.exit(f"{len(open_items)} review item(s) not ticked in QC_review.md")
    if not reviewer:
        sys.exit("--reviewer is required")
    files = sorted([*qc.glob("*.yml"), *(root / "corpus_alt").glob("*.yml"), *(root / "raw").glob("*.json"),
                    qc / "QC_review.md", qc / "QC_report.json"])
    lines = [f"reviewer: {reviewer}", f"date: {dt.datetime.now().isoformat(timespec='seconds')}", "sha256:"]
    lines += [f"  {sha256_file(f)}  {f.relative_to(root).as_posix()}" for f in files]
    (qc / "QC_PASS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"corpus frozen: {qc / 'QC_PASS'} ({len(files)} files)")


if __name__ == "__main__":
    main()
