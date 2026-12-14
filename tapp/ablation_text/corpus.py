"""Immutable E3 inputs. Never invoke the original corpus signing code."""
from collections import Counter
import csv
import io
import re

import numpy as np
import yaml
from tapp.ablations.common import require
from tapp.classnames import smsm_c, SPLIT_LABELS
from tapp.corpus import Corpus, PROMPT_TEMPLATE
from tapp.fileio import read_json, sha256_file
from tapp.paths import CODE_ROOT

HOME = CODE_ROOT / 'corpus_e3_v2'
PILOT_TD = '836df2631594438b412626c6b16799ed33dd651d6d230aa77a21d32fa1bfb350'
KEYS = tuple(smsm_c[:76])
SPLITS = {'train': slice(0, 64), 'val': slice(64, 76)}
TEXTS = ('T0', 'Ta', 'Td')
PATHS = dict(T0=CODE_ROOT / 'corpus/classes_somethingcmn.yml',
             Ta=CODE_ROOT / 'corpus_snapshot/2026-12-12_signed/corpus_alt/T0_ssv2.yml',
             Td=HOME / 'Td_ssv2.yml')
ORIGINAL = dict(T0='316b1280934f482b4c971a3714125151ee5e754daf52cb8d08ea05f14fb9079a',
                Ta='3759c0de32cb48419518d8aad5b947ed93259f9d86c3ab690116edb13be0c0ab')
MARKER = re.compile(r'\b(first|second|third|finally|initially|lastly|stage\s*\d+|step\s*\d+)\b', re.I)


def validate(stages, new=True):
    require(set(stages) == set(KEYS) and len(KEYS) == 76, 'train/val coverage')
    seen = set()
    for key, sentences in stages.items():
        require(isinstance(sentences, list) and len(sentences) == 3, key)
        for s in sentences:
            require(isinstance(s, str) and s.strip(), key)
            norm = ' '.join(s.casefold().split()).rstrip('.')
            if new:
                require(s.isascii() and re.search('[A-Za-z]', s) and norm not in seen, key)
                require(not MARKER.search(s) and key.casefold() not in norm, key)
                require('<|' not in s and '\n' not in s and '|' not in s, key)
            seen.add(norm)


def load(name, digest):
    p = PATHS[name]
    require(sha256_file(p) == digest, f'Changed {name}')
    raw = yaml.safe_load(p.read_bytes())
    require({k for k in raw if not k.startswith('_')} ==
            set(KEYS if name == 'Td' else smsm_c), name)
    stages = {k: raw[k]['sub_act_en_li'] for k in KEYS}
    validate(stages, name == 'Td')
    return Corpus(name, 'ssv2', stages, str(p), digest)


def frozen():
    lock = read_json(HOME / 'freeze.json')
    require(lock['protocol'] == 'E3-Td-v2' and lock['hashes']['Td'] != PILOT_TD,
            'Pilot Td cannot enter E3 v2')
    require(lock['prompt'] == PROMPT_TEMPLATE and all(
        SPLIT_LABELS['ssv2'][s] == (a.start, a.stop - 1) for s, a in SPLITS.items()), 'mapping')
    require(all(sha256_file(HOME / k) == h for k, h in lock['records'].items()), 'QC changed')
    require(all(lock['hashes'][k] == v for k, v in ORIGINAL.items()), 'original pins')
    return {name: load(name, lock['hashes'][name]) for name in TEXTS}


def distribution(values):
    return dict(n=len(values), mean=float(np.mean(values)),
                min_p05_median_p95_max=np.percentile(values, [0, 5, 50, 95, 100]).tolist())


def quality(corpora, reviews=None):
    import clip
    rows, report = [], {}
    if reviews is None:
        reviews = read_json(HOME / 'review.json')
    require([r['action'] for r in reviews] == list(KEYS) and all(
        len(r['notes']) == 3 and all(isinstance(x, str) and x.strip() for x in r['notes'])
        for r in reviews), 'Missing sentence review')
    for i, key in enumerate(KEYS):
        rows.append(dict(id=i, split='train' if i < 64 else 'val', key=key,
                         review_1=reviews[i]['notes'][0], review_2=reviews[i]['notes'][1],
                         review_3=reviews[i]['notes'][2], conflict=reviews[i]['conflict'],
                         reviewer='Automated linguistic review, no human signature'))
    for name, c in corpora.items():
        sentences = []
        for i, key in enumerate(KEYS):
            prompts = c.prompts(key)
            tokens = clip.tokenize(prompts, context_length=77, truncate=False)
            for j, s in enumerate(c.stages[key]):
                n = int(tokens[j].argmax()) + 1  # EOT has highest id, token zero can be valid
                words = len(s.split())
                sentences.append((s, words, n, bool(MARKER.search(s)), key.lower() in s.lower()))
                rows[i][name + str(j + 1)] = s
                rows[i][name + str(j + 1) + '_tokens'] = n
        report[name] = {}
        for split, sl in {**SPLITS, 'all': slice(0, 76)}.items():
            sub = sentences[3 * sl.start:3 * sl.stop]
            counts = Counter(a[0].strip().lower() for a in sub)
            report[name][split] = dict(words=distribution([a[1] for a in sub]),
                prompt_tokens=distribution([a[2] for a in sub]),
                duplicates=sum(n - 1 for n in counts.values()), markers=sum(a[3] for a in sub),
                name_repeats=sum(a[4] for a in sub))
    table = io.StringIO()
    w = csv.DictWriter(table, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return report, table.getvalue()
