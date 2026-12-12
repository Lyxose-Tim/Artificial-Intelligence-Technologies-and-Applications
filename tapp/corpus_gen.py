"""Shared logic of the corpus tools (env doc §5; plan §5.3).

prompt_v1 (LLM-1: decide n_stages and write stages) and the LLM-2 paraphrase prompts are fixed here;
raw replies are stored per batch as ``raw/{ds}_{llm}_{step}_{batch}.json`` with metadata.

LLM-2 prompts (2026-12-12, user decision): ``prompt_v2_alt_t0`` drops the 5-18 word rule and asks for
paraphrases close to the original length (T0 sentences are often 2-4 words); ``prompt_v2_alt_tv`` keeps
5-18 words as the recommended range, also close to the Tv sentence length. Both ask to reword every
sentence. The env-doc prompt (``prompt_v1`` for LLM-2, ``LLM2_PROMPT_V1``) was used only in the archived
Qwen pre-experiment. ``prompt_v3_*`` (same-generality rule; over-constrained: forced passives, fronted
phrases) and ``prompt_v4_*`` (user wording; still narrowed or drifted) were tried and rejected by the user, who
restored the v2 output as the formal LLM-2 corpus (kept as ``LLM2_PROMPTS_V3`` / ``LLM2_PROMPTS_V4``).
Stages the user flags in review are fixed one by one with ``llm2_repair_prompt`` (``repair_v1_*``): only the
listed stages may change, every other stage must be copied unchanged (checked in ``merge_raw``).
"""
from __future__ import annotations

import json
import re
from typing import Optional

from .classnames import CLASSNAMES, canonical_dataset
from .corpus import load_corpus

PROMPT_ID = "prompt_v1"

LLM1_PROMPT = """You decompose an action class into temporally ordered, visually observable stages,
for matching short video clips (2-6 seconds) against text.

For each class below you get its key, label and an existing 3-stage description.
Rules:
1. Choose n_stages in {{2, 3, 4}}:
   - 2 if the clip shows one continuous motion or a static state with a single change;
   - 3 for a typical start / main action / end structure;
   - 4 only if four clearly distinct visible phases exist. Never invent steps to reach 4.
2. Build stages by merging or splitting elements of the existing description. Do not add new objects or events.
3. Keep negations, failure/pretending states, directions and object names exactly as in the label.
4. One sentence per stage, 5-18 words, describing what is visible (body, hand, object state). Keep temporal order.
5. Output JSON only: {{"<key exactly as given>": {{"n_stages": k, "stages": ["...", "..."]}}, ...}}

Classes:
{classes}"""

LLM2_PROMPT_V1 = """Paraphrase each stage sentence below. Keep the number of stages, their order and their meaning.
Keep negations, failure/pretending states, directions and object names.
Do not add or remove objects, actions or details. 5-18 words per sentence.
Output JSON only: {{"<key>": {{"stages": ["...", ...]}}, ...}}

{classes}"""

_LLM2_HEAD = """Paraphrase each stage sentence below. Keep the number of stages, their order and their meaning.
Keep negations, failure/pretending states, directions and object names.
Do not add or remove objects, actions or details.
"""
_LLM2_TAIL = """Output JSON only: {{"<key>": {{"stages": ["...", ...]}}, ...}}

{classes}"""

LLM2_PROMPTS_V2 = {  # 2026-12-12 first Opus run; the formal LLM-2 prompt (flagged stages repaired, see below)
    "alt-t0": _LLM2_HEAD + "Reword every sentence (do not copy it unchanged). Keep each paraphrase close to the length "
                           "of its original sentence,\nabout the same number of words, even when the original is very short.\n"
              + _LLM2_TAIL,
    "alt-tv": _LLM2_HEAD + "Reword every sentence (do not copy it unchanged). Keep each paraphrase close to the length "
                           "of its original sentence;\n5-18 words per sentence is the recommended range.\n"
              + _LLM2_TAIL,
}

_GENERALITY = ("Keep the same level of generality as the original: do not replace a word with a narrower or more\n"
               "specific one (for example 'move' -> 'slide', 'drink' -> 'sip', 'seat' -> 'chair', 'push' -> 'shove'),\n"
               "and do not add manner, force, speed or other detail the original does not state.\n"
               "Prefer close synonyms and changes of sentence structure (word order, voice) over new verbs.\n")

LLM2_PROMPTS_V3 = {  # rejected: over-constrained, produced forced passives / fronted phrases
    "alt-t0": _LLM2_HEAD + _GENERALITY + "Reword every sentence (do not copy it unchanged). Keep each paraphrase close "
                                         "to the length of its original sentence,\nabout the same number of words, "
                                         "even when the original is very short.\n" + _LLM2_TAIL,
    "alt-tv": _LLM2_HEAD + _GENERALITY + "Reword every sentence (do not copy it unchanged). Keep each paraphrase close "
                                         "to the length of its original sentence;\n5-18 words per sentence is the "
                                         "recommended range.\n" + _LLM2_TAIL,
}

# prompt_v4 (2026-12-12): the user's wording, plus a per-step length line, a do-not-correct line and the narrowing
# examples seen in the v4 draft pilot (archived; the draft without examples still produced move -> slide, throw -> toss);
# semantic fidelity and natural English first.
_V4_BODY = """Paraphrase each stage sentence below in natural, idiomatic English,
as if independently describing the same visible action.

Preserve the number and order of stages, the original meaning,
and the level of generality.

Keep negations, failure and pretending states, directions,
object identities, and action outcomes unchanged.

Do not introduce or remove actions, objects, or details.
Do not make the original meaning more specific or more general
(for example, do not turn 'move' into 'slide', 'throw' into 'toss', 'push' into 'shove', or 'grasp' into 'grab').

Use natural wording and sentence structures.
Retain original words whenever they are the most accurate choice.
Reword each sentence without copying it verbatim.
If an original sentence is unusual or imprecise, paraphrase what it says; do not correct it.

Avoid forced synonym substitutions, unnatural word order,
and unnecessary passive constructions.

"""
_V4_TAIL = """
Prioritize semantic fidelity and naturalness over the degree
of surface-level difference.

""" + _LLM2_TAIL

LLM2_PROMPTS_V4 = {  # rejected by the user (2026-12-12); archived run
    "alt-t0": _V4_BODY + "Keep each paraphrase roughly the length of its original sentence, even when it is very short.\n"
              + _V4_TAIL,
    "alt-tv": _V4_BODY + "Keep each paraphrase roughly the length of its original sentence;\n"
                         "5-18 words per sentence is the recommended range.\n" + _V4_TAIL,
}
LLM2_PROMPTS = LLM2_PROMPTS_V2
PROMPT_IDS = {"tv": PROMPT_ID, "alt-t0": "prompt_v2_alt_t0", "alt-tv": "prompt_v2_alt_tv"}

# Stage-level repair of paraphrases flagged in the human review (2026-12-12, user decision): the whole class is
# shown for context, only the listed stages are rewritten, the rest must be copied unchanged.
REPAIR_PROMPT_IDS = {"alt-t0": "repair_v1_alt_t0", "alt-tv": "repair_v1_alt_tv"}
_REPAIR = """Some paraphrases below were rejected in a human review because they do not keep the meaning or the
level of generality of the original sentence (for example, a narrower or more specific word, or an added or
dropped detail).
For each class you get the original stage sentences, the current paraphrases, and the stage numbers to rewrite.
Rewrite only those stages: paraphrase the original sentence again in natural English. Keep its meaning, its
level of generality, negations, failure/pretending states, directions and object names. Do not add or remove
objects, actions or details. Reword the sentence (do not copy it unchanged) and keep it close to the length of
the original{length}.
Copy every other stage of the current paraphrase exactly, character for character.
Output JSON only, with all stages of each class in order: {{"<key>": {{"stages": ["...", ...]}}, ...}}

{classes}"""
_REPAIR_LENGTH = {"alt-t0": "", "alt-tv": "; 5-18 words per sentence is the recommended range"}


def prompt_id(step: str) -> str:
    return PROMPT_IDS[step]


def repair_prompt_id(step: str) -> str:
    return REPAIR_PROMPT_IDS[step]


def llm2_repair_prompt(src: dict[str, list[str]], before: dict[str, list[str]], fix: dict[str, list[int]],
                       step: str) -> str:
    """fix: key -> 1-based stage numbers to rewrite; before: the current paraphrase of each key."""
    lines = [f'- key: "{k}" | original: {json.dumps(src[k], ensure_ascii=False)} | current: '
             f'{json.dumps(before[k], ensure_ascii=False)} | rewrite stages: {json.dumps(fix[k])}' for k in fix]
    return _REPAIR.format(length=_REPAIR_LENGTH[step], classes="\n".join(lines))


def batches(keys: list[str], size: int = 12) -> list[list[str]]:
    return [keys[i: i + size] for i in range(0, len(keys), size)]


def llm1_prompt(dataset: str, keys: list[str]) -> str:
    t0 = load_corpus(dataset, "T0")
    raw_labels = _labels(dataset)
    lines = []
    for k in keys:
        ex = json.dumps(t0.stages[k], ensure_ascii=False)
        lines.append(f'- key: "{k}" | label: "{raw_labels.get(k, k)}" | existing: {ex}')
    return LLM1_PROMPT.format(classes="\n".join(lines))


def llm2_prompt(stages: dict[str, list[str]], keys: list[str], step: str) -> str:
    """step: 'alt-t0' (source T0) or 'alt-tv' (source Tv); see LLM2_PROMPTS."""
    lines = [f'- key: "{k}" | stages: {json.dumps(stages[k], ensure_ascii=False)}' for k in keys]
    return LLM2_PROMPTS[step].format(classes="\n".join(lines))


def _labels(dataset: str) -> dict:
    import yaml

    from .corpus import corpus_path

    raw = yaml.safe_load(open(corpus_path(dataset, "T0"), encoding="utf-8"))
    return {k: v.get("label", k) for k, v in raw.items() if isinstance(v, dict)}


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def extract_json(text: str) -> dict:
    """Parse a reply that should be JSON only (tolerates a ```json fence and a BOM).

    Duplicate keys are an error (json.loads would silently keep the last one).
    """
    t = text.strip().lstrip("\ufeff").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j < 0:
            raise ValueError("no JSON object in reply")
        t = t[i: j + 1]
    obj = json.loads(t, object_pairs_hook=_unique_pairs)
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def _stage_errors(k: str, st) -> list[str]:
    if not isinstance(st, list):
        return [f"{k}: stages is not a list"]
    bad = [i + 1 for i, x in enumerate(st) if not isinstance(x, str) or not x.strip()]
    return [f"{k}: stage(s) {bad} empty or not text"] if bad else []


def validate_llm1(reply: dict, keys: list[str]) -> list[str]:
    errs = []
    for k in keys:
        if k not in reply:
            errs.append(f"{k}: missing")
            continue
        v = reply[k]
        st = v.get("stages") if isinstance(v, dict) else None
        n = v.get("n_stages") if isinstance(v, dict) else None
        if not isinstance(st, list) or type(n) is not int or n not in (2, 3, 4) or len(st) != n:
            errs.append(f"{k}: n_stages={n!r} stages={None if not isinstance(st, list) else len(st)}")
        else:
            errs += _stage_errors(k, st)
    extra = set(reply) - set(keys)
    if extra:
        errs.append(f"unexpected keys {sorted(extra)[:3]}")
    return errs


def validate_llm2(reply: dict, ref: dict[str, list[str]], keys: list[str]) -> list[str]:
    errs = []
    for k in keys:
        v = reply.get(k)
        st = v.get("stages") if isinstance(v, dict) else None
        if not isinstance(st, list) or len(st) != len(ref[k]):
            errs.append(f"{k}: stage count {None if not isinstance(st, list) else len(st)} != {len(ref[k])}")
        else:
            errs += _stage_errors(k, st)
    extra = set(reply) - set(keys)
    if extra:
        errs.append(f"unexpected keys {sorted(extra)[:3]}")
    return errs


def all_keys(dataset: str) -> list[str]:
    return list(CLASSNAMES[canonical_dataset(dataset)])


def build_corpus_yaml(dataset: str, stages: dict[str, list[str]], meta: dict, with_n: bool = True) -> dict:
    labels = _labels(dataset)
    out = {"_meta": meta}
    for k in all_keys(dataset):
        if k not in stages:
            raise KeyError(f"{k} missing")
        e = {"label": labels.get(k, k)}
        if with_n:
            e["n_stages"] = len(stages[k])
        e["sub_act_en_li"] = stages[k]
        e["meta"] = {"prompt_id": meta.get("prompt_id"), "source": meta.get("raw_files_by_key", {}).get(k)}
        out[k] = e
    return out


def merge_raw(raw_files: list[dict], kind: str, ref: Optional[dict] = None) -> tuple[dict, list[str], dict, dict]:
    """raw_files: [{'batch', 'keys', 'reply_text', 'file', 'redo'?, 'repair'?}] -> stages, problems, key->file, superseded.

    Redo batches (``redo: True``: a fresh conversation for selected classes after a semantic review) are
    applied after the regular batches; for each of their keys the earlier source file is listed in
    ``superseded`` (key -> [files]) and stays in raw/ as evidence.
    Repair batches (``repair: {'fix': key -> [stage numbers], 'before': key -> stages}``) come last, in batch
    order: ``before`` must equal the merged stages so far, and only the listed stages may differ in the reply.
    """
    stages, problems, where, superseded = {}, [], {}, {}
    order = lambda r: (2 if r.get("repair") else 1 if r.get("redo") else 0, int(r.get("batch", 0)))  # noqa: E731
    for rf in sorted(raw_files, key=order):
        try:
            rep = extract_json(rf["reply_text"])
        except Exception as e:  # noqa: BLE001
            problems.append(f"{rf['file']}: JSON parse failed ({e})")
            continue
        errs = validate_llm1(rep, rf["keys"]) if kind == "llm1" else validate_llm2(rep, ref, rf["keys"])
        problems += [f"{rf['file']}: {e}" for e in errs]
        rp = rf.get("repair")
        if rp is not None:
            problems += [f"{rf['file']}: {e}" for e in repair_errors(rep, rp, stages, rf["keys"])]
            if errs or any(p.startswith(rf["file"]) for p in problems):
                continue
        for k in rf["keys"]:
            if k in rep and isinstance(rep[k], dict) and isinstance(rep[k].get("stages"), list):
                if k in where:
                    if not (rf.get("redo") or rp is not None):
                        problems.append(f"{rf['file']}: {k} already generated in {where[k]} (not a redo batch)")
                        continue
                    superseded.setdefault(k, []).append(where[k])
                stages[k] = [str(s).strip() for s in rep[k]["stages"]]
                where[k] = rf["file"]
    return stages, problems, where, superseded


def repair_errors(rep: dict, repair: dict, current: dict, keys: list[str]) -> list[str]:
    """Only the listed stages may change; the record's 'before' must be the current merged state."""
    fix, before, errs = repair.get("fix", {}), repair.get("before", {}), []
    if set(fix) != set(keys) or set(before) != set(keys):
        return [f"repair keys {sorted(fix)} / before {sorted(before)} differ from batch keys"]
    for k in keys:
        if current.get(k) != before[k]:
            errs.append(f"{k}: 'before' differs from the current stages")
            continue
        new = rep.get(k, {}).get("stages") if isinstance(rep.get(k), dict) else None
        nums = fix[k]
        if not nums or any(type(i) is not int or not 1 <= i <= len(before[k]) for i in nums):
            errs.append(f"{k}: bad stage numbers {nums}")
            continue
        if not isinstance(new, list) or len(new) != len(before[k]):
            continue  # reported by validate_llm2
        moved = [i + 1 for i, (a, b) in enumerate(zip(before[k], new)) if (i + 1) not in nums and a != str(b).strip()]
        if moved:
            errs.append(f"{k}: stage(s) {moved} changed but not listed for repair")
    return errs
