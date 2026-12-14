"""Rebuild E3-Td-v2 from sealed generation and independent review records in a temporary directory."""
import json
from pathlib import Path
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tapp.ablation_text.corpus import (HOME, ORIGINAL, KEYS, load, quality, validate, PROMPT_TEMPLATE)
from tapp.ablations.common import require
from tapp.corpus import Corpus
from tapp.fileio import read_json, sha256_file


def dump(path, data):
    with path.open('x', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def build(out):
    original = load('T0', ORIGINAL['T0'])
    meta = read_json(HOME / 'provenance.json')
    files = ['provenance.json', 'build.py']
    edits, reviews, texts = [], [], {}
    for spec in meta['batches']:
        d = HOME / spec['directory']
        require((d / 'prompt.txt').read_bytes() == (HOME / 'batch1/prompt.txt').read_bytes(),
                'Inconsistent generation prompt')
        files += [spec['directory'] + '/' + p for p in
                  ('input.json', 'output.json', 'prompt.txt', 'review.json')]
        source, raw, qc = [read_json(d / name) for name in ('input.json', 'output.json', 'review.json')]
        start, last = spec['ids_inclusive']
        for i, a, b, review in zip(range(start, last+1), source, raw, qc, strict=True):
            key = KEYS[i]
            require(a == dict(action=key, T0=original.stages[key]), 'Non-T0 input')
            require(b['action'] == key == review['action'] and key not in texts, key)
            stages = list(b['stages'])
            for change in review['edits']:
                j = change['stage'] - 1
                require(0 <= j < 3 and stages[j] == change['before'] and change['reason'], key)
                stages[j] = change['after']
                edits.append(dict(id=i, action=key, reviewer=spec['reviewer'], **change))
            reviews.append(review)
            texts[key] = stages
    validate(texts)
    require(tuple(texts) == KEYS, 'Order mismatch')
    td = out / 'Td_ssv2.yml'
    with td.open('x', encoding='utf8', newline='\n') as f:
        yaml.safe_dump({k: dict(label=k, n_stages=3, sub_act_en_li=v) for k, v in texts.items()},
                       f, width=115, sort_keys=False)
    dump(out / 'edits.json', edits)
    dump(out / 'review.json', reviews)
    # Ta is consulted only for reporting after Td has been completely materialized.
    hashes = dict(ORIGINAL, Td=sha256_file(td))
    corpora = dict(T0=original, Ta=load('Ta', ORIGINAL['Ta']),
                   Td=Corpus('Td', 'ssv2', texts, str(td), hashes['Td']))
    report, table = quality(corpora, reviews)
    dump(out / 'qc.json', report)
    with (out / 'comparison.csv').open('x', encoding='utf8', newline='\n') as f:
        f.write(table)
    records = {p: sha256_file(HOME / p) for p in files}
    records.update({k: sha256_file(out / k) for k in
                    ('edits.json', 'review.json', 'comparison.csv', 'qc.json')})
    dump(out / 'freeze.json', dict(protocol=meta['protocol'], prompt=PROMPT_TEMPLATE,
         date=meta['date'], records=records, hashes=hashes, human_signed=False,
         status='Sealed before any v2 embedding diagnostics or classification'))
    print(hashes, len(reviews), 'classes', len(edits), 'QC edits')
    print(report['Td'])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        for p in Path(tmp).iterdir():
            require(p.read_bytes() == (HOME / p.name).read_bytes(), p.name)
