"""Reproduce draft edits and freeze artifacts in a fresh directory, without writing to the lock."""
import json
from pathlib import Path
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tapp.ablation_text.corpus import (HOME, PATHS, KEYS, ORIGINAL, load, validate, quality,
                                       PROMPT_TEMPLATE)
from tapp.ablations.common import require
from tapp.fileio import sha256_file


def build(out):
    originals = {n: load(n, h) for n, h in ORIGINAL.items()}
    edits = json.loads((HOME / 'edits.json').read_text())
    draft = (HOME / 'draft.psv').read_text().splitlines()
    require(len(draft) == 76, 'draft')
    result = {}
    for i, row in enumerate(draft):
        label, a, b, c, note = row.split('|')
        require(int(label) == i and note, i)
        sentences = [a, b, c]
        for edit in edits:
            if edit['id'] == i:
                sentences[edit['stage'] - 1] = edit['sentence']
        result[KEYS[i]] = dict(label=KEYS[i], n_stages=3, sub_act_en_li=sentences)
    validate({k: v['sub_act_en_li'] for k, v in result.items()})
    PATHS['Td'] = out / 'Td_ssv2.yml'
    with PATHS['Td'].open('x', encoding='utf8', newline='\n') as f:
        yaml.safe_dump(result, f, sort_keys=False, width=110)
    hashes = dict(ORIGINAL, Td=sha256_file(PATHS['Td']))
    stats, table = quality(dict(originals, Td=load('Td', hashes['Td'])))
    with (out / 'comparison.csv').open('x', encoding='utf8', newline='\n') as f:
        f.write(table)
    for name, obj in [('qc.json', stats), ('freeze.json', None)]:
        if obj is None:
            records = {p.name: sha256_file(p) for p in
                       (HOME/'draft.psv', HOME/'edits.json', HOME/'generation.md',
                        out/'comparison.csv', out/'qc.json')}
            obj = dict(hashes=hashes, records=records, prompt=PROMPT_TEMPLATE,
                       date='2026-12-14', status='frozen before E3 diagnostics, no human signature')
        with (out / name).open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    print(hashes)
    print({k: v['all'] for k, v in stats.items()})


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        for p in Path(tmp).iterdir():
            require(p.read_bytes() == (HOME / p.name).read_bytes(), p.name)
