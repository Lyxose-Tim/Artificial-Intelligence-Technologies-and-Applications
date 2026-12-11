"""Corpora (plan §5.3) and text perturbations (R6.3).

Corpus names:
  T0      official ``corpus/classes_{hmdb51|somethingcmn}.yml`` shipped with the code
  Tv      ``$PROJ/corpus_v/classes_{ds}.yml``      (LLM-1, variable number of stages)
  T0alt   ``$PROJ/corpus_alt/T0_{ds}.yml``         (LLM-2 paraphrase of T0)
  Tvalt   ``$PROJ/corpus_alt/Tv_{ds}.yml``         (LLM-2 paraphrase of Tv)
  any other value is a path to a yml in the same format.

Format (per class key, keys identical to ``hmdb_c`` / ``smsm_c``):
  <key>: {label: ..., n_stages: k (optional for T0), sub_act_en_li: [...], meta: {...}}
Keys beginning with ``_`` are file-level metadata and ignored.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from . import paths
from .classnames import CLASSNAMES, OFFICIAL_CORPUS_STEM, canonical_dataset

PROMPT_TEMPLATE = "A video of action about {key}: {sentence}"


def prompt(key: str, sentence: str) -> str:
    return PROMPT_TEMPLATE.format(key=key, sentence=sentence)


@dataclass
class Corpus:
    name: str
    dataset: str
    stages: dict  # key -> list[str]
    source: str = ""
    sha256: str = ""
    perturbation: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def sentences(self, key: str) -> list[str]:
        return self.stages[key]

    def n_stages(self, key: str) -> int:
        return len(self.stages[key])

    def prompts(self, key: str) -> list[str]:
        return [prompt(key, s) for s in self.stages[key]]

    @property
    def cache_id(self) -> str:
        """Identity of (corpus version, stage order) for text-feature caching (§6.5)."""
        blob = json.dumps(self.stages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return f"{self.name}:{self.perturbation or 'none'}:{hashlib.sha256(blob).hexdigest()[:16]}"


def corpus_path(dataset: str, which: str) -> Path:
    ds = canonical_dataset(dataset)
    if which == "T0":
        return paths.CODE_ROOT / "corpus" / f"classes_{OFFICIAL_CORPUS_STEM[ds]}.yml"
    if which == "Tv":
        return paths.proj("corpus_v", f"classes_{ds}.yml")
    if which == "T0alt":
        return paths.proj("corpus_alt", f"T0_{ds}.yml")
    if which == "Tvalt":
        return paths.proj("corpus_alt", f"Tv_{ds}.yml")
    return paths.resolve(which)


def parse_corpus_dict(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict):
            lst = v.get("sub_act_en_li", v.get("stages"))
        else:
            lst = v
        if not isinstance(lst, list):
            raise ValueError(f"class {k!r}: no stage list")
        out[str(k)] = [str(s) for s in lst]
    return out


def load_corpus(dataset: str, which: str = "T0", require_all: bool = True) -> Corpus:
    ds = canonical_dataset(dataset)
    p = corpus_path(ds, which)
    raw_bytes = Path(p).read_bytes()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    stages = parse_corpus_dict(raw)
    if require_all:
        missing = [k for k in CLASSNAMES[ds] if k not in stages]
        if missing:
            raise KeyError(f"corpus {p} lacks {len(missing)} classes, e.g. {missing[:3]}")
    return Corpus(name=which if which in ("T0", "Tv", "T0alt", "Tvalt") else Path(p).stem, dataset=ds,
                  stages=stages, source=str(p), sha256=hashlib.sha256(raw_bytes).hexdigest(),
                  meta=raw.get("_meta", {}) if isinstance(raw, dict) else {})


def perturb(corpus: Corpus, mode: Optional[str], seed: int = 916) -> Corpus:
    """R6.3 (a) 'reverse' stage order; (b) 'permute' = fixed random permutation per class.

    For S = 2 the permutation is forced to be the reversal (the only non-identity order) and the
    class is listed in ``meta['permute_equals_reverse']``.
    """
    if mode in (None, "none"):
        return corpus
    new, same = {}, []
    for k, lst in corpus.stages.items():
        if mode == "reverse":
            new[k] = list(reversed(lst))
        elif mode == "permute":
            S = len(lst)
            rng = random.Random(f"{seed}:{corpus.dataset}:{k}")
            idx = list(range(S))
            if S == 2:
                idx = [1, 0]
                same.append(k)
            else:
                while idx == list(range(S)):
                    rng.shuffle(idx)
            new[k] = [lst[i] for i in idx]
        else:
            raise ValueError(mode)
    meta = dict(corpus.meta)
    if same:
        meta["permute_equals_reverse"] = same
    return Corpus(name=corpus.name, dataset=corpus.dataset, stages=new, source=corpus.source,
                  sha256=corpus.sha256, perturbation=mode, meta=meta)
