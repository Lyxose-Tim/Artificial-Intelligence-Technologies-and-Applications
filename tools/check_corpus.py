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
Tv' (paraphrase of Tv) additionally gets the negation / direction / state / order prompts against its
direct source Tv ("vs Tv:" items), on top of the plan's comparison with T0.

A formal QC run needs the original CLIP weights: if CLIP cannot be loaded the run stops instead of
skipping the cosine review; ``--no-clip`` is for development only and such a report cannot be signed.
QC_report.json records the sha256 of every checked input at check time.
``--sign`` refuses unless the report covers all six files (hmdb51 / ssv2 x Tv, T0alt, Tvalt) without hard
errors, the CLIP review ran, every input still has its check-time hash, and QC_review.md holds exactly the
report's review items, all ticked. It then writes corpus_v/QC_PASS (sha256 of corpus, raw and QC files);
the corpus is frozen.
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
from tapp.corpus import corpus_path, load_corpus, parse_corpus_dict, prompt  # noqa: E402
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


_DIR_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(w) for w in DIR), key=len, reverse=True)) + r")\b")


def dir_sequence(text: str) -> list[str]:
    return _DIR_RE.findall(text.lower())


def dedup(seq: list[str]) -> list[str]:
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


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
        # same direction words but in another order ("right to left" -> "left to right")
        dr, dn = dir_sequence(ref), dir_sequence(new)
        if dr and dn and set(dr) == set(dn) and dedup(dr) != dedup(dn):
            items.append(f"{k}: direction word order changed ({' > '.join(dedup(dr))} vs {' > '.join(dedup(dn))})")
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


EXPECTED = {f"{d}/{k}" for d in ("hmdb51", "ssv2") for k in ("Tv", "T0alt", "Tvalt")}
SOURCE_KINDS = ("negation word", "direction word", "state word", "stage order")


def load_clip_text():
    try:
        import clip

        model, _ = clip.load(str(paths.clip_path()), device="cpu", jit=False)
        return model.eval(), "cpu"
    except Exception as e:  # noqa: BLE001
        sys.exit(f"ERROR: CLIP model unavailable ({e}); the cosine review cannot run. Fix CLIP_VIT_B16_PATH "
                 "(or use --no-clip for a development run that cannot be signed).")


def input_hashes(root: Path, corpus_files: list[Path]) -> dict:
    files = [*corpus_files, *sorted((root / "raw").glob("*.json"))]
    files += [corpus_path(d, "T0") for d in ("hmdb51", "ssv2")]
    out = {}
    for f in files:
        f = Path(f)
        if f.exists():
            try:
                name = f.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                name = f.resolve().as_posix()
            out[name] = sha256_file(f)
    return out


def check_one(ds: str, path: Path, kind: str, root: Path, clip_model, ref_counts: dict | None,
              source: dict | None = None) -> tuple[list, list, dict]:
    raw = read_yaml(path)
    stages = parse_corpus_dict(raw)
    errs = hard_checks(ds, stages, kind == "Tv", raw, root)
    if ref_counts is not None:
        for k, n in ref_counts.items():
            if k in stages and len(stages[k]) != n:
                errs.append(f"{k}: paraphrase has {len(stages[k])} stages, source {n}")
    t0 = load_corpus(ds, "T0").stages
    items = review(ds, stages, t0, clip_model)
    if source is not None:  # Tv': also compare with its direct source Tv (same stage count)
        common = {k: v for k, v in stages.items() if k in source}
        items += [f"vs Tv: {i.replace('from T0', 'from Tv')}" for i in review(ds, common, source, None)
                  if any(w in i for w in SOURCE_KINDS)]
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
    report, all_items, ok, checked = {}, [], True, []
    tv_stages = None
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
                tv_stages = parse_corpus_dict(read_yaml(tv))
                tv_counts = {k: len(v) for k, v in tv_stages.items()}
                targets.append(("Tvalt", root / "corpus_alt" / f"Tv_{ds}.yml", tv_counts))
        for kind, p, refc in targets:
            if not p.exists():
                print(f"[{ds}/{kind}] MISSING {p}")
                ok = False
                continue
            checked.append(p)
            errs, items, dist = check_one(ds, p, kind, root, clip_model, refc,
                                          tv_stages if kind == "Tvalt" else None)
            ok &= not errs
            report[f"{ds}/{kind}"] = {"file": str(p), "hard_errors": errs, "review": items, "S_distribution": dist}
            all_items += [f"[{ds}/{kind}] {i}" for i in items]
            print(f"[{ds}/{kind}] hard errors: {len(errs)}  review items: {len(items)}  S distribution: {dist}")
            for e in errs[:20]:
                print("   HARD:", e)
            if kind == "Tv" and dist.get(3, 0) >= 0.9 * sum(dist.values()):
                print("   NOTE: almost all classes have S = 3; V1 - B2 has limited explanatory power (§5.3)")
    qc_dir.mkdir(parents=True, exist_ok=True)
    complete = set(report) == EXPECTED and not args.corpus
    write_json(qc_dir / "QC_report.json", {"hard_pass": ok, "date": dt.datetime.now().isoformat(timespec="seconds"),
                                           "clip_review": clip_model is not None, "complete": complete,
                                           "clip_sha256": sha256_file(paths.clip_path()) if clip_model else None,
                                           "input_sha256": input_hashes(root, checked),
                                           "review_items": all_items, "results": report})
    md = ["# Corpus review (tick every item after checking: - [x])", ""]
    md += [f"- [ ] {i}" for i in all_items] or ["(no review items)"]
    (qc_dir / "QC_review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"hard checks {'PASSED' if ok else 'FAILED'}; review list -> {qc_dir / 'QC_review.md'}")
    if not complete or clip_model is None:
        print("NOTE: this report is not signable (needs --dataset all over all six files, with the CLIP review)")
    sys.exit(0 if ok else 1)


def sign_problems(root: Path) -> list[str]:
    """Everything that blocks signing (empty list = signable)."""
    qc = root / "corpus_v"
    p = qc / "QC_report.json"
    if not p.exists():
        return ["QC_report.json missing (run check_corpus.py --dataset all first)"]
    rep = read_yaml(p)
    probs = []
    if not rep.get("hard_pass"):
        probs.append("hard checks have not passed")
    if set(rep.get("results", {})) != EXPECTED or not rep.get("complete"):
        probs.append(f"report does not cover exactly the six files {sorted(EXPECTED)} "
                     f"(has {sorted(rep.get('results', {}))}); rerun with --dataset all")
    if any(r.get("hard_errors") for r in rep.get("results", {}).values()):
        probs.append("hard errors listed in the report")
    if not rep.get("clip_review"):
        probs.append("the CLIP cosine review did not run (--no-clip or CLIP unavailable)")
    elif rep.get("clip_sha256") != sha256_file(paths.clip_path()):
        probs.append("CLIP weight differs from the one used at check time")
    recorded = rep.get("input_sha256") or {}
    corpus_files = [Path(r["file"]) for r in rep.get("results", {}).values()]
    now = input_hashes(root, corpus_files)
    if not recorded:
        probs.append("report has no input hashes (written by an older check_corpus.py); rerun the check")
    elif now != recorded:
        changed = sorted(set(now.items()) ^ set(recorded.items()))
        probs.append(f"inputs changed since the check: {sorted({k for k, _ in changed})[:10]}")
    review = (qc / "QC_review.md").read_text(encoding="utf-8") if (qc / "QC_review.md").exists() else ""
    lines = [l for l in review.splitlines() if l.startswith("- [")]
    open_items = [l for l in lines if l.startswith("- [ ]")]
    if open_items:
        probs.append(f"{len(open_items)} review item(s) not ticked in QC_review.md")
    expected = [f"- [x] {i}" for i in rep.get("review_items", [])]
    if lines != expected and not open_items:
        probs.append("QC_review.md items differ from the report (keep the original lines, tick with lowercase x)")
    return probs


def sign(root: Path, reviewer: str | None):
    qc = root / "corpus_v"
    if not reviewer:
        sys.exit("--reviewer is required")
    probs = sign_problems(root)
    if probs:
        sys.exit("cannot sign:\n  - " + "\n  - ".join(probs))
    files = sorted([*qc.glob("*.yml"), *(root / "corpus_alt").glob("*.yml"), *(root / "raw").glob("*.json"),
                    qc / "QC_review.md", qc / "QC_report.json"])
    lines = [f"reviewer: {reviewer}", f"date: {dt.datetime.now().isoformat(timespec='seconds')}", "sha256:"]
    lines += [f"  {sha256_file(f)}  {f.relative_to(root).as_posix()}" for f in files]
    (qc / "QC_PASS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"corpus frozen: {qc / 'QC_PASS'} ({len(files)} files)")


if __name__ == "__main__":
    main()
