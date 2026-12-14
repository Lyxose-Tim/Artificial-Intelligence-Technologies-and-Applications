"""E3 train and validation only. A feature cache lives for exactly one checkpoint."""
import numpy as np
import torch

from tapp.ablations.common import (arrays, check_order, check_scores, checked, load_swap, require, save)
from tapp.ablations.design import frame_digest, history, model_inputs
from tapp.ablations.experiments import checkpoint, dataset, inputs, same_weights
from tapp.config import method_spec
from tapp.data.loader import make_loader
from tapp.engine import Trainer, setup_determinism
from tapp.fileio import read_json, read_yaml, sha256_file
from tapp.models.task_adapter import official_cosine
from tapp.scoring.ot import solve
from tapp.scoring.semantic import cosine_matrix
from tapp.scoring.windows import fixed_P
from .corpus import TEXTS, frozen
from .design import RUNS, VARIANTS, checked_manifest, designs


def train(root, batch, rid, out, device):
    model_inputs(root)
    seed, text = RUNS[rid]
    cfg = read_yaml(batch / 'configs' / (rid + '.yaml'))
    require(cfg == next(c for k, c, _ in designs(root) if k == rid), 'config drift')
    checked(root, cfg['init'])
    checked_manifest(root, f'train_s{seed}')
    checked_manifest(root, 'val')
    corpus = frozen()[text]
    with (out / 'config.resolved.yaml').open('xb') as f:
        f.write((batch / 'configs' / (rid + '.yaml')).read_bytes())
    save(out / 'text.json', dict(name=text, sha256=corpus.sha256))
    setup_determinism(seed)
    # The formal Trainer uses this very same corpus for train and D7 validation.
    trainer = Trainer(cfg, out, device, corpus=corpus)
    result = trainer.train()
    save(out / 'train_result.json', result)
    require(result['state'] == 'complete' and result['episodes_done'] == 10000
            and not result['resumed'] and not (out / 'FLAGS').exists(), 'Review training')
    h = history(out)
    require(h['best']['episode'] == trainer.state['best']['episode'], 'D7')
    for ck in h:
        require((out / (ck + '_trainable.pt')).stat().st_size > 0, ck)


def diagnostic(info):
    return [info.iters, info.max_dP, info.row_res, info.col_res, int(info.hit_max)]


def controls(cfg, device):
    q, info = solve(torch.full((1, 7, 3), .25, dtype=torch.float64, device=device), cfg)
    return dict(constref=q[0], fixed=fixed_P(7, 3, device=device),
                uniform=torch.full((7, 3), 1 / 21, device=device)), diagnostic(info)


def score(c, vis, cfg, refs):
    require(c.shape == (5, 5, 7, 3), c.shape)
    p, info = solve(c[:, list(range(5)), :, :3].reshape(25, 7, 3), cfg)
    p = p.reshape_as(c)
    result = dict(C=c, vis=vis, P=p, ot=diagnostic(info))
    for v, plan in dict(own=p, **refs).items():
        # Match P1's dense FP32 layout, including broadcast controls, before reduction.
        dense = c.new_zeros(c.shape)
        dense[:] = plan.float()
        sem = (dense * c).sum((2, 3))
        result[v + '_sem'] = sem
        result[v + '_fused'] = vis * sem * 64
    return result


@torch.no_grad()
def encode(model, loader, corpora, cfg, device, digest):
    """Task-MSA runs on a complete query set. Only per-class prompt features are cached."""
    require(not model.training, 'eval mode')
    rows = {key: [] for key in corpora}
    refs, ref_info = controls(cfg, device)
    cache = {}
    for b in loader:
        support = model.encode_videos(b['support'].to(device))
        query = model.encode_videos(b['query'].to(device))
        proto = support.reshape(5, 1, 8, -1).mean(1)
        vis = official_cosine(query.mean(1), proto.mean(1)).float()
        v = model.eq13(query)
        for key, corpus in corpora.items():
            # Full byte hash and checkpoint scope wrap the original per-class class-key cache.
            memory = cache.setdefault((digest, corpus.sha256), {})
            t, mask = model.text_features(b['class_keys'], corpus, cache=memory)
            require(mask.shape == (5, 3) and mask.all().item(), key)
            c = cosine_matrix(v, t, mask)
            row = score(c, vis, cfg, refs)
            row.update({k: b[k] for k in ('episode', 'frames', 'classes', 'y')})
            rows[key].append({k: x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
                              for k, x in row.items()})
    result = {}
    for name, items in rows.items():
        z = {k: np.stack([r[k] for r in items]) for k in items[0]}
        z.update({k + '_P': v.cpu().numpy() for k, v in refs.items()})
        z['constref_ot'] = np.array(ref_info)
        result[name] = z
    return result


def consistent(data, m):
    first = next(iter(data.values()))
    n = len(m['episodes'])
    for name, z in data.items():
        check_order(z, n)
        for k in ('frames', 'classes'):
            require(np.array_equal(z[k], [e[k] for e in m['episodes']]), (name, k))
        require(np.array_equal(z['vis'], first['vis']), 'Visual output drift')
        require(all(np.isfinite(v).all() for v in z.values()), 'Nonfinite value')
        require(not z['ot'][:, -1].any() and not z['constref_ot'][-1], 'hit_max')
        require(z['C'].shape == (n, 5, 5, 7, 3), name)
        for p in (z['P'], z['constref_P']):
            require(p.min() >= 0 and np.abs(p.sum(-1) - 1/7).max() < 1e-9
                    and np.abs(p.sum((-1, -2)) - 1).max() < 1e-9, 'plan mass')
        for k in ['vis'] + [v + '_' + b for v in VARIANTS for b in ('sem', 'fused')]:
            check_scores(z[k], n)


def reproduce(z, ref):
    for k in ('episode', 'y'):
        require(np.array_equal(z[k], ref[k]), k)
    result = {}
    for k in ['vis'] + [v + '_' + b for v in VARIANTS for b in ('sem', 'fused')]:
        a, b = z[k], ref[k]
        pred, target = a.argmax(-1), b.argmax(-1)
        result[k] = dict(max_abs=float(np.abs(a - b).max()), changed=int((pred != target).sum()),
                         error_pp=100 * abs(float((pred == z['y']).mean() - (target == z['y']).mean())))
    return result


def evaluate(root, archive, batch, out, seed, text, frozen_best, device):
    model_inputs(root)
    m = checked_manifest(root, 'val')
    frame_hash = frame_digest(root, m)
    require(frame_hash == read_json(batch / 'preflight' / 'site.json')['frames'], 'Frame drift')
    rid = f'B2_ssv2_s{seed}' if text == 'T0' else f'E3-{text}_ssv2_s{seed}'
    folder = (root if text == 'T0' else batch) / 'runs' / rid
    hist = history(folder)
    if text == 'T0':
        for ck in hist:
            inputs(root, rid, ck)
    corpora = frozen()
    available = {'best': TEXTS} if frozen_best else {'last': TEXTS}
    if text != 'T0':
        # The original B2 diagonal best is supplied by frozen_eval.
        available['best'] = (text,)
    provenance = dict(run=rid, frames=frame_hash, config=sha256_file(folder / 'config.resolved.yaml'),
                      manifest=sha256_file(root / 'episodes/ssv2/val.json'),
                      ot_columns=['iterations', 'max_step', 'row_res', 'col_deviation', 'hit_max'],
                      checkpoints={})
    diagonal = None
    for ck, names in available.items():
        digest = sha256_file(folder / (ck + '_trainable.pt'))
        if diagonal is not None and ck == 'best' and hist['best']['episode'] == 10000:
            require(same_weights(folder), 'Different weights at same step')
            data = {text: diagonal}
        else:
            model, cfg = checkpoint(folder, ck, device)
            require(cfg['corpus'] == text and cfg['seed'] == seed, 'Wrong checkpoint')
            loader = make_loader(dataset(root, m), cfg['num_workers'], cfg['prefetch_factor'])
            data = encode(model.requires_grad_(False), loader, {k: corpora[k] for k in names},
                          method_spec(cfg).ot, device, digest)
            del model
        for name, z in data.items():
            arrays(out / f'{ck}_{name}.npz', **z)
        consistent(data, m)
        diagonal = data[text]
        if frozen_best:
            rep = reproduce(diagonal, load_swap(archive, rid))
            save(out / 'replication.json', rep)
            require(all(not a['changed'] and a['error_pp'] < 1e-5 for a in rep.values()),
                    'Review P1 prediction mismatch')
        for b in ('vis', 'sem', 'fused'):
            raw = diagonal['vis' if b == 'vis' else 'own_' + b]
            acc = 100 * (raw.argmax(-1) == diagonal['y']).mean()
            require(abs(acc - hist[ck]['acc_' + b]) < 1e-5, (ck, b, acc))
        provenance['checkpoints'][ck] = dict(sha256=digest, episode=hist[ck]['episode'],
                                             texts={k: corpora[k].sha256 for k in names})
    save(out / 'provenance.json', provenance)
