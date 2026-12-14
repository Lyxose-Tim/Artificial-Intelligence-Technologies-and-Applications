"""Static E3 design and read-only provenance checks, independent of earlier batch receipts."""
from copy import deepcopy

import yaml

from tapp.ablations.common import FORMAL, POST, checked, require, save
from tapp.ablations.design import difference, history, manifest
from tapp.config import resolve_config
from tapp.fileio import read_yaml, sha256_file
from tapp.registry import formal_config
from .corpus import HOME, TEXTS, KEYS, frozen

BASE = 'f4622c1e87ba9049019a018886b49e7753eb431d5aebc3354b70bd0303e60efd'
FORMAL_COMMIT = '53df1b725925b86fa957b4b753921c8f312522f54b7e35f3d2f869a41241bc6d'
P1_COMMIT = '8921e9632242597a281f620c58671ad6628477c53a94c7732ce57d215f9630cf'
SEEDS = (916, 2026)
RUNS = {f'E3-{t}_ssv2_s{s}': (s, t) for s in SEEDS for t in ('Ta', 'Td')}
ORIGINALS = {k: v for k, v in FORMAL.items() if k.startswith(
    ('weights/', 'episodes/ssv2/', 'runs/B2_ssv2_', 'params/', 'inits/ssv2_'))}
P1 = {f'posthoc/swap/B2_ssv2_s{s}_swap_val.npz': POST[f'posthoc/swap/B2_ssv2_s{s}_swap_val.npz']
      for s in SEEDS}
VARIANTS = ('own', 'constref', 'fixed', 'uniform')


def input_record():
    return dict(base=BASE, formal_commit=FORMAL_COMMIT, formal=ORIGINALS, p1_commit=P1_COMMIT,
                p1=P1, freeze=sha256_file(HOME / 'freeze.json'),
                texts={k: c.sha256 for k, c in frozen().items()})


def verify_history(root, archive):
    for folder, files in [(root, ORIGINALS), (archive, P1)]:
        for k in files:
            checked(folder, k, files)
    for seed in SEEDS:
        history(root / f'runs/B2_ssv2_s{seed}')


def checked_manifest(root, name):
    require(name in ('val', 'train_s916', 'train_s2026'), 'train or val only')
    m = manifest(root, name)
    pool = set(range(64, 76) if name == 'val' else range(64))
    require(set(m['class_pool']) == pool and all(set(e['classes']) <= pool
            and not e.get('unknown') for e in m['episodes']), 'Unexpected class')
    return m


def derive(base, text):
    require(base['seed'] in SEEDS and text in ('Ta', 'Td') and base['method'] == 'B2'
            and base['train_episodes'] == 10000 and base['corpus'] == 'T0', 'B2 required')
    cfg = deepcopy(base)
    cfg.update(run_id=f"E3-{text}_ssv2_s{base['seed']}", corpus=text,
               tier='exploratory', train_episodes_max=10000)
    return cfg


def designs(root):
    for k in ORIGINALS:
        if k.startswith('params/'):
            checked(root, k)
    for seed in SEEDS:
        name = f'runs/B2_ssv2_s{seed}/config.resolved.yaml'
        base = read_yaml(checked(root, name))
        require(base == resolve_config(formal_config('B2', 'ssv2', seed, 'standard')), name)
        for text in ('Ta', 'Td'):
            cfg = derive(base, text)
            diff = difference(base, cfg)
            require(set(diff) == {'run_id', 'corpus', 'tier', 'train_episodes_max'}, diff)
            yield cfg['run_id'], cfg, dict(source=name, sha256=FORMAL[name], changes=diff)


def prepare(root, out):
    audit = {}
    for rid, cfg, info in designs(root):
        with (out / (rid + '.yaml')).open('x', encoding='utf8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        audit[rid] = info
    save(out / 'diff.json', audit)
    save(out / 'design.json', dict(seeds=SEEDS, runs=RUNS, class_keys=KEYS,
         evaluation='SSv2 val only', frozen_best=list(TEXTS), variants=VARIANTS,
         cross_last=[[a, b] for a in TEXTS for b in TEXTS], diagonal_best=list(TEXTS),
         bootstrap=dict(seed=0, repeats=10000, percentile=[2.5, 97.5]), inputs=input_record()))
