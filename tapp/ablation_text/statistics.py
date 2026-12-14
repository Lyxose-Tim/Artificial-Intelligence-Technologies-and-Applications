"""Summarize the whole design with paired, episode-level contrasts."""
import numpy as np

from tapp.ablations.common import arrays, check_order, load_arrays, require, save
from tapp.ablations.sensitivity import entropy, tv
from tapp.ablations.statistics import accuracy, paired, transitions
from .corpus import TEXTS
from .design import VARIANTS
from .text import PAIRS

BRANCHES = ('sem', 'fused')


def distance(c):
    a = c.astype(np.float64)
    def rms(axis):
        return np.sqrt(np.square(a - a.mean(axis, keepdims=True)).mean((-2, -1)))
    return dict(D_C=rms(-1), time_rms=rms(-2))


def aligned(z):
    y, p = z['y'], z['P']
    n = len(y)
    correct = np.arange(5) == y[..., None]
    mass = p.sum(-2)
    metrics = dict(**distance(z['C']), tv=tv(p, z['constref_P']), entropy=entropy(p))
    cols, info = {}, {}
    for name, mask in [('all', np.ones_like(correct)), ('true', correct), ('wrong', ~correct)]:
        x = mass[mask].reshape(n, -1, 3)
        info[name] = dict(n=int(mask.sum()), column_quantiles=np.percentile(
            x.reshape(-1, 3), [0, 5, 50, 95, 100], axis=0).tolist())
        for i in range(3):
            cols[f'{name}/mass{i}'] = x[:, :, i].mean(1)
        for k, a in metrics.items():
            cols[name + '/' + k] = a[mask].reshape(n, -1).mean(1)
    info['own_ot'] = np.percentile(z['ot'], [0, 50, 100], axis=0).tolist()
    info['constref_ot'] = z['constref_ot'].tolist()
    info['hits'] = int(z['ot'][:, -1].sum())
    return cols, info


def per_cell(z):
    y = z['y']
    cols, info = aligned(z)
    pred = {}
    names = ['vis'] + [v + '_' + b for v in VARIANTS for b in BRANCHES]
    for k in names:
        f = z[k]
        pred[k] = f.argmax(-1)
        cols[k + '_pct'] = accuracy(pred[k], y)
        top = np.take_along_axis(f, y[..., None], -1)[..., 0]
        wrong = np.where(np.arange(5) == y[..., None], -np.inf, f).max(-1)
        cols[k + '_margin'] = (top - wrong).mean(1)
    for b in BRANCHES:
        own, ref = 'own_' + b, 'constref_' + b
        cols['G_' + b + '_pp'] = cols[own + '_pct'] - cols[ref + '_pct']
        info[b] = {v: transitions(pred[v + '_' + b], pred[own], y) for v in VARIANTS[1:]}
    return cols, info, pred


def interaction(a, b, c, d):
    return (a - b) - (c - d)


def contrasts(values, preds, y):
    """Cell key = (policy, train text, inference text). Subtract before resampling."""
    effects, flips = {}, {}

    def diff(tag, lhs, rhs):
        for metric, col in values[lhs].items():
            if metric.endswith('_margin') or '/mass' in metric:
                continue
            label = metric.removesuffix('_pct') + '_pp' if metric.endswith('_pct') else metric
            effects[tag + '/' + label] = col - values[rhs][metric]
        flips[tag] = {k: transitions(p, preds[rhs][k], y) for k, p in preds[lhs].items()}

    # Acc(A)-Acc(B) uses B as the reference for B -> A transitions.
    # Count columns scale per-episode counts by n so the bootstrap mean is
    # the total in a resample of n episodes, in the same units as changes.
    for policy in ('last', 'best'):
        for a, b in PAIRS:
            tag = f'{policy}/diagonal/{a}-{b}'
            lhs, rhs = (policy, a, a), (policy, b, b)
            diff(tag, lhs, rhs)
            for k, pred in preds[lhs].items():
                ref = preds[rhs][k]
                prefix = f'{tag}/{k}/'
                effects[prefix + 'changed_fraction'] = (pred != ref).mean(1)
                effects[prefix + 'right_to_wrong_n'] = len(y) * ((ref == y) & (pred != y)).sum(1)
                effects[prefix + 'wrong_to_right_n'] = len(y) * ((ref != y) & (pred == y)).sum(1)

    for policy, train in [('best', 'T0')] + [('last', t) for t in TEXTS]:
        tag = f'{policy}/train_{train}'
        for a, b in PAIRS:
            diff(f'{tag}/infer_{a}-{b}', (policy, train, a), (policy, train, b))
        for branch in BRANCHES:
            k = 'G_' + branch + '_pp'
            effects[f'{tag}/I_text_{branch}_pp'] = (
                values[policy, train, 'Td'][k] - values[policy, train, 'Ta'][k])
    for infer in TEXTS:
        for a, b in PAIRS:
            diff(f'last/infer_{infer}/train_{a}-{b}', ('last', a, infer), ('last', b, infer))
    for branch in BRANCHES:
        for plan in VARIANTS:
            key = plan + '_' + branch
            effects['last/I_adapt_' + key + '_pp'] = interaction(*(
                values['last', a, b][key + '_pct'] for a in ('Td', 'Ta') for b in ('Td', 'Ta')))
    return effects, flips


def layout(seed):
    result = {('best', 'T0', t): f'frozen_eval/s{seed}/best_{t}.npz' for t in TEXTS}
    for train in TEXTS:
        folder = f'cross_eval/{train}_s{seed}/'
        for infer in TEXTS:
            result['last', train, infer] = folder + 'last_' + infer + '.npz'
        if train != 'T0':
            result['best', train, train] = folder + 'best_' + train + '.npz'
    return result


def analyze(batch, seed, out, repeats=10000):
    values, preds, cols, details = {}, {}, {}, {}
    order = None
    for key, rel in layout(seed).items():
        z = load_arrays(batch / rel)
        check_order(z)
        ids = [z[k] for k in ('episode', 'y', 'frames', 'classes')]
        if order is None:
            order = ids
        require(all(np.array_equal(a, b) for a, b in zip(ids, order)), rel)
        tag = '/'.join(key)
        values[key], details[tag], preds[key] = per_cell(z)
        cols.update({tag + '/' + k: v for k, v in values[key].items()})
    effects, flips = contrasts(values, preds, order[1])
    cols.update(effects)
    arrays(out / 'episodes.npz', episode=order[0], **cols)
    save(out / 'summary.json', dict(seed=seed, paired=paired(cols, repeats),
                                   cells=details, changes=flips,
                                   directions=dict(cells='own -> alternative', G='own - constref',
                                                   changes='B -> A for A - B', difference='A - B',
                                                   count_unit='queries per complete resample')))
