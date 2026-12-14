"""Post-freeze summaries only. Never edit any corpus. Read both CPU reports and verify pairings."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tapp.ablations.common import require, save
from tapp.ablations.statistics import paired
from tapp.ablation_text.corpus import HOME, TEXTS, frozen
from tapp.ablation_text.text import PAIRS
from tapp.fileio import read_json, sha256_file

HERE = Path(__file__).resolve().parent
METRICS = ('D_text', 'adjacent', 'minimum', 'between_centres')


def describe(out):
    current = read_json(HERE / 'text.json')
    pilot = read_json(HERE.parent / 'e3_diagnostics/text_cpu.json')
    require(current['hashes'] == {t: c.sha256 for t, c in frozen().items()}, 'Text drift')
    with (HOME / 'comparison.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    summary = dict(commit_frozen='5188f3810ae8348e9a80b81a6f1d09af5abea8f7601f5e29bfe3215f5fa7ee7d',
                   input_sha256=sha256_file(HERE / 'text.json'), lengths={}, encoders={})
    table = []
    for split in ('train', 'val'):
        records = [r for r in rows if r['split'] == split]
        length = {}
        for t in TEXTS:
            for k in ('words', 'tokens'):
                length[f'{t}/{k}'] = np.mean([[len(r[t+i].split()) if k == 'words'
                    else int(r[t+i+'_tokens']) for i in '123'] for r in records], axis=1)
        for a, b in PAIRS:
            for k in ('words', 'tokens'):
                length[f'{a}-{b}/{k}'] = length[f'{a}/{k}'] - length[f'{b}/{k}']
        summary['lengths'][split] = paired(length)
        for encoder, info in current['results'].items():
            old = pilot['results'][encoder][split]
            data = info[split]
            require(old['keys'] == data['keys'] == [r['key'] for r in records], 'Class order')
            entry = summary['encoders'].setdefault(encoder, {})[split] = {}
            by = data['by_class']
            for metric in METRICS:
                for t in ('T0', 'Ta'):
                    np.testing.assert_allclose(by[t+'/'+metric], old['by_class'][t+'/'+metric],
                                               atol=1e-12, rtol=0)
                for a, b in PAIRS:
                    k = f'{a}-{b}/{metric}'
                    delta = np.subtract(by[a+'/'+metric], by[b+'/'+metric])
                    np.testing.assert_allclose(delta, by[k], rtol=0, atol=1e-12)
                    draw = np.random.default_rng(0).choice(delta, (10000, len(delta)), replace=True)
                    np.testing.assert_allclose(np.percentile(draw.mean(1), [2.5, 97.5]),
                        [data['paired'][k][p] for p in ('lo', 'hi')], rtol=0, atol=1e-12)
                    entry[k] = dict(**data['paired'][k], up=int((delta > 0).sum()),
                                    down=int((delta < 0).sum()), same=int((delta == 0).sum()),
                                    pilot_mean=old['paired'][k]['mean'])
            for i, r in enumerate(records):
                row = dict(encoder=encoder, split=split, id=r['id'], key=r['key'])
                for metric in METRICS:
                    for t in TEXTS:
                        row[t+'_'+metric] = by[t+'/'+metric][i]
                    for a, b in PAIRS:
                        delta = by[f'{a}-{b}/{metric}'][i]
                        k = f'{a}-{b}_{metric}'
                        row[k] = delta
                        row[k+'_direction'] = 'up' if delta > 0 else 'down' if delta < 0 else 'same'
                table.append(row)
    with (out / 'by_class.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    save(out / 'comparison.json', summary)


if __name__ == '__main__':
    # Verification on an existing checkout does not overwrite stored reports.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        describe(Path(td))
        for p in Path(td).iterdir():
            require(p.read_text(encoding='utf8') == (HERE / p.name).read_text(encoding='utf8'), p.name)
