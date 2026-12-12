"""LLM corpus generation, API path (env doc §5.1, §5.3). Runs on the local machine.

    set LLM_BASE_URL=https://.../v1   (Ollama: http://localhost:11434/v1)
    set LLM_API_KEY=...               (Ollama: any string)
    set LLM_MODEL=...
    python tools/gen_corpus.py --dataset hmdb51 --llm llm1 --step tv      # LLM-1 -> raw/ + corpus_v/
    python tools/gen_corpus.py --dataset hmdb51 --llm llm2 --step alt-t0  # LLM-2 paraphrase of T0
    python tools/gen_corpus.py --dataset hmdb51 --llm llm2 --step alt-tv  # LLM-2 paraphrase of Tv
    python tools/gen_corpus.py --dataset hmdb51 --step tv --dump-prompts prompts/   # web path: prompts only

temperature = 0, seed = 0 sent first; only a request the service rejects *because of* 'seed' is resent
without it (recorded per attempt: service.request.seed_sent / seed_fallback_reason); JSON-only replies; a batch whose JSON fails to
parse or breaks a hard rule is retried at most twice (every attempt is saved). Output dir: --root
(default $PROJ): raw/{ds}_{llm}_{step}_{batch}.json, corpus_v/classes_{ds}.yml, corpus_alt/{T0,Tv}_{ds}.yml.
LLM-1 and LLM-2 must come from different model families (otherwise R6.3(c) is a cross-prompt test).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import canonical_dataset  # noqa: E402
from tapp.corpus import load_corpus, parse_corpus_dict  # noqa: E402
from tapp.corpus_gen import (all_keys, batches, build_corpus_yaml, extract_json, llm1_prompt,  # noqa: E402
                             llm2_prompt, llm2_repair_prompt, merge_raw, prompt_id, validate_llm1, validate_llm2)
from tapp.fileio import read_yaml, write_json, write_yaml  # noqa: E402


def _rejects_seed(e: Exception) -> bool:
    """Only a request the service rejected because of the 'seed' parameter falls back to no seed."""
    status = getattr(e, "status_code", None)
    return (status in (400, 422) or isinstance(e, TypeError)) and "seed" in str(e).lower()


def call_llm(client, model: str, prompt: str, seed: int = 0) -> tuple[str, dict]:
    """temperature 0; seed sent first. Returns (text, request/response record)."""
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=0)
    req = {"temperature": 0, "seed_requested": seed, "seed_sent": True, "seed_fallback_reason": None}
    try:
        r = client.chat.completions.create(seed=seed, **kw)
    except Exception as e:  # noqa: BLE001
        if not _rejects_seed(e):
            raise
        req.update(seed_sent=False, seed_fallback_reason=f"{type(e).__name__}: {str(e)[:300]}")
        r = client.chat.completions.create(**kw)
    return r.choices[0].message.content, {"model": getattr(r, "model", model), "id": getattr(r, "id", None),
                                          "system_fingerprint": getattr(r, "system_fingerprint", None),
                                          "finish_reason": getattr(r.choices[0], "finish_reason", None),
                                          "request": req}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--llm", default="llm1", help="label of the model (llm1 / llm2 / ...)")
    ap.add_argument("--step", required=True, choices=["tv", "alt-t0", "alt-tv"])
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--root", default=None)
    ap.add_argument("--dump-prompts", default=None, help="only write the batch prompts (web path)")
    ap.add_argument("--keys-file", default=None,
                    help="with --dump-prompts: one redo batch of these class keys (JSON list) instead of all batches")
    ap.add_argument("--batch-id", type=int, default=None, help="with --keys-file / --repair-file: batch number")
    ap.add_argument("--repair-file", default=None,
                    help="with --dump-prompts (LLM-2 only): JSON {key: [stage numbers]} -> one stage-repair batch "
                         "built from the current corpus_alt/ paraphrases (writes .txt, .keys.json, .fix.json)")
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()
    ds = canonical_dataset(args.dataset)
    root = Path(args.root) if args.root else paths.proj_root()
    keys = all_keys(ds)
    if args.step == "tv":
        ref = None
        make = lambda ks: llm1_prompt(ds, ks)  # noqa: E731
    else:
        src = load_corpus(ds, "T0") if args.step == "alt-t0" else _load_tv(root, ds)
        ref = src.stages if hasattr(src, "stages") else src
        make = lambda ks: llm2_prompt(ref, ks, args.step)  # noqa: E731
    bl = batches(keys, args.batch_size)
    ids = list(range(len(bl)))
    if args.keys_file:
        sel = json.loads(Path(args.keys_file).read_text(encoding="utf-8"))
        unknown = [k for k in sel if k not in keys]
        if unknown or not args.dump_prompts or args.batch_id is None or args.batch_id < len(bl):
            sys.exit(f"--keys-file needs --dump-prompts and --batch-id >= {len(bl)}; unknown keys: {unknown}")
        bl, ids = [sel], [args.batch_id]
    if args.repair_file:
        fix = json.loads(Path(args.repair_file).read_text(encoding="utf-8"))
        if args.step == "tv" or not args.dump_prompts or args.batch_id is None or args.batch_id < len(bl):
            sys.exit(f"--repair-file needs an LLM-2 step, --dump-prompts and --batch-id >= {len(bl)}")
        cur = parse_corpus_dict(read_yaml(root / "corpus_alt" / f"{'T0' if args.step == 'alt-t0' else 'Tv'}_{ds}.yml"))
        unknown = [k for k in fix if k not in keys]
        if unknown:
            sys.exit(f"unknown keys: {unknown}")
        before = {k: cur[k] for k in fix}
        out = Path(args.dump_prompts)
        out.mkdir(parents=True, exist_ok=True)
        stem = out / f"{ds}_{args.step}_{args.batch_id:02d}"
        stem.with_suffix(".txt").write_text(llm2_repair_prompt(ref, before, fix, args.step), encoding="utf-8", newline="\n")
        stem.with_suffix(".keys.json").write_text(json.dumps(list(fix), ensure_ascii=False), encoding="utf-8", newline="\n")
        stem.with_suffix(".fix.json").write_text(json.dumps({"fix": fix, "before": before}, ensure_ascii=False, indent=1),
                                                 encoding="utf-8", newline="\n")
        print(f"repair prompt written: {stem}.txt ({len(fix)} classes)")
        return

    if args.dump_prompts:
        out = Path(args.dump_prompts)
        out.mkdir(parents=True, exist_ok=True)
        for b, ks in zip(ids, bl):
            (out / f"{ds}_{args.step}_{b:02d}.txt").write_text(make(ks), encoding="utf-8", newline="\n")
            (out / f"{ds}_{args.step}_{b:02d}.keys.json").write_text(json.dumps(ks, ensure_ascii=False), encoding="utf-8", newline="\n")
        print(f"{len(bl)} prompts written to {out}; paste each, save the full reply as raw/{ds}_<llm>_{args.step}_<batch>.json")
        return

    from openai import OpenAI

    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY", "none"))
    model = os.environ["LLM_MODEL"]
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raws = []
    for b, ks in enumerate(bl):
        prompt = make(ks)
        for attempt in range(args.max_retries + 1):
            f = raw_dir / f"{ds}_{args.llm}_{args.step}_{b:02d}_try{attempt}.json"
            try:
                text, info = call_llm(client, model, prompt)
                call_error = None
            except Exception as e:  # noqa: BLE001  (network / service error: recorded, counts as an attempt)
                text, info, call_error = "", {}, f"{type(e).__name__}: {str(e)[:500]}"
            rec = {"dataset": ds, "llm": args.llm, "step": args.step, "batch": b, "attempt": attempt, "keys": ks,
                   "prompt_id": prompt_id(args.step), "prompt": prompt, "reply_text": text, "model": model, "service": info,
                   "base_url": os.environ["LLM_BASE_URL"], "temperature": 0,
                   "seed_sent": info.get("request", {}).get("seed_sent"), "call_error": call_error,
                   "date": dt.datetime.now().isoformat(timespec="seconds"), "path": "api"}
            write_json(f, rec)
            if call_error:
                errs = [f"call: {call_error}"]
            else:
                try:
                    rep = extract_json(text)
                    errs = validate_llm1(rep, ks) if ref is None else validate_llm2(rep, ref, ks)
                except Exception as e:  # noqa: BLE001
                    errs = [f"parse: {e}"]
            rec["file"] = f.name
            print(f"batch {b} try {attempt}: {'OK' if not errs else errs[:3]}"
                  + ("" if rec["seed_sent"] in (True, None) else "  (seed rejected by the service; sent without seed)"))
            if not errs:
                raws.append(rec)
                break
            time.sleep(1)
        else:
            print(f"batch {b}: still failing after {args.max_retries} retries -> regenerate or use the web path")
            raws.append(rec)
    finalize(root, ds, args.step, args.llm, model, raws, ref)


def _load_tv(root: Path, ds: str):
    return parse_corpus_dict(read_yaml(root / "corpus_v" / f"classes_{ds}.yml"))


def finalize(root: Path, ds: str, step: str, llm: str, model: str, raws: list[dict], ref) -> None:
    stages, problems, where, superseded = merge_raw(raws, "llm1" if ref is None else "llm2", ref)
    meta = {"generator": llm, "model": model, "prompt_id": prompt_id(step), "date": dt.date.today().isoformat(),
            "method": raws[0].get("path", "api") if raws else None, "step": step,
            "raw_files": sorted({r["file"] for r in raws}), "raw_files_by_key": where, "problems": problems}
    if superseded:
        meta["superseded"] = superseded
        meta["redo_reasons"] = {r["file"]: r.get("redo_reason") for r in raws if r.get("redo")}
        meta["repairs"] = {r["file"]: {"fix": r["repair"]["fix"], "reason": r.get("repair_reason")}
                           for r in raws if r.get("repair")}
    if problems:
        write_json(root / "raw" / f"{ds}_{llm}_{step}_problems.json", problems)
        print(f"{len(problems)} problem(s); fix the listed batches before writing the corpus:")
        for p in problems[:20]:
            print("  ", p)
        sys.exit(1)
    if step == "tv":
        out = root / "corpus_v" / f"classes_{ds}.yml"
    else:
        out = root / "corpus_alt" / f"{'T0' if step == 'alt-t0' else 'Tv'}_{ds}.yml"
    write_yaml(out, build_corpus_yaml(ds, stages, meta))
    print(f"written {out}")


if __name__ == "__main__":
    main()
