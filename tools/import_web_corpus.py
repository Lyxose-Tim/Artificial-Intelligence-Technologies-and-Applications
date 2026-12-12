"""Import corpus replies obtained through a web chat (env doc §5.1, web path).

1. Write the batch prompts:   python tools/gen_corpus.py --dataset hmdb51 --step tv --dump-prompts prompts/
2. Paste each prompt into the chat; save the *complete* reply text of batch b as
   raw/{ds}_{llm}_{step}_{bb}.txt (or .json containing the reply text).
3. Import:
   python tools/import_web_corpus.py --dataset hmdb51 --step tv --llm llm1 --raw raw/ --prompts prompts/ \
       --product "ChatGPT" --model-name "<model shown in the UI>" --date 2026-12-11

Batches with unparsable JSON or rule violations are listed; regenerate those batches and re-run.
Each reply is stored as raw/{ds}_{llm}_{step}_{bb}.json with product / model / date / prompt_id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import canonical_dataset  # noqa: E402
from tapp.corpus import load_corpus  # noqa: E402
from tapp.corpus_gen import llm2_prompt, llm2_repair_prompt, llm1_prompt, prompt_id, repair_prompt_id  # noqa: E402
from tapp.fileio import write_json  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_corpus import _load_tv, finalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--step", required=True, choices=["tv", "alt-t0", "alt-tv"])
    ap.add_argument("--llm", required=True)
    ap.add_argument("--raw", required=True, help="directory with the saved replies")
    ap.add_argument("--prompts", required=True, help="directory written by gen_corpus.py --dump-prompts")
    ap.add_argument("--product", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--path", default="web", choices=["web", "agent"],
                    help="web = pasted chat replies; agent = one fresh sub-agent conversation per batch")
    ap.add_argument("--effort", default=None, help="reasoning effort shown / requested, recorded as is")
    ap.add_argument("--redo-batches", nargs="*", type=int, default=[],
                    help="batch numbers that regenerate already generated classes (they replace those classes)")
    ap.add_argument("--redo-reason", default=None, help="why the redo batches were generated (recorded)")
    ap.add_argument("--repair-reason", default=None,
                    help="why the stage-repair batches (prompts with a .fix.json) were generated (recorded)")
    args = ap.parse_args()
    ds = canonical_dataset(args.dataset)
    root = Path(args.root) if args.root else paths.proj_root()
    pdir, rdir = Path(args.prompts), Path(args.raw)
    ref = None
    if args.step == "alt-t0":
        ref = load_corpus(ds, "T0").stages
    elif args.step == "alt-tv":
        ref = _load_tv(root, ds)
    raws = []
    for kf in sorted(pdir.glob(f"{ds}_{args.step}_*.keys.json")):
        b = kf.name.split("_")[-1].split(".")[0]
        keys = json.loads(kf.read_text(encoding="utf-8"))
        cands = [rdir / f"{ds}_{args.llm}_{args.step}_{b}{ext}" for ext in (".txt", ".json")]
        src = next((c for c in cands if c.exists()), None)
        if src is None:
            print(f"batch {b}: reply file missing ({cands[0].name})")
            continue
        text = src.read_text(encoding="utf-8")
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "reply_text" in obj:
                text = obj["reply_text"]
        except json.JSONDecodeError:
            pass
        prompt_text = (pdir / kf.name.replace(".keys.json", ".txt")).read_text(encoding="utf-8")
        fixf = pdir / kf.name.replace(".keys.json", ".fix.json")
        repair = json.loads(fixf.read_text(encoding="utf-8")) if fixf.exists() else None
        if repair is not None:
            if args.step == "tv" or not args.repair_reason or list(repair["fix"]) != keys:
                sys.exit(f"batch {b}: stage repair needs an LLM-2 step, --repair-reason and matching keys")
            expected, pid = llm2_repair_prompt(ref, repair["before"], repair["fix"], args.step), repair_prompt_id(args.step)
        else:
            expected = llm1_prompt(ds, keys) if args.step == "tv" else llm2_prompt(ref, keys, args.step)
            pid = prompt_id(args.step)
        if prompt_text != expected:
            sys.exit(f"batch {b}: {kf.name.replace('.keys.json', '.txt')} differs from the checkout's "
                     f"{pid} prompt; re-export with gen_corpus.py --dump-prompts")
        rec = {"dataset": ds, "llm": args.llm, "step": args.step, "batch": int(b), "keys": keys,
               "prompt_id": pid, "prompt": prompt_text,
               "reply_text": text, "product": args.product, "model": args.model_name, "date": args.date,
               "path": args.path, "effort": args.effort, "reply_file": src.name}
        if int(b) in args.redo_batches:
            rec.update(redo=True, redo_reason=args.redo_reason)
        if repair is not None:
            rec.update(repair=repair, repair_reason=args.repair_reason)
        out = root / "raw" / f"{ds}_{args.llm}_{args.step}_{b}.json"
        if out.exists() and out.resolve() == src.resolve():
            out = out.with_name(out.stem + ".record.json")  # keep the user's reply file untouched
        write_json(out, rec)
        rec["file"] = out.name
        raws.append(rec)
    finalize(root, ds, args.step, args.llm, f"{args.product} / {args.model_name}", raws, ref)


if __name__ == "__main__":
    main()
