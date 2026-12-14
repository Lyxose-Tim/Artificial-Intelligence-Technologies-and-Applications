"""Generated videos only. Immutable text, no real video or held-out examples."""
import sys
import os

import numpy as np
import pytest
import torch

from tapp.ablation_text import corpus as co, design, experiment as ex, runner, statistics as st, text
from tapp.ablations.common import arrays, save
from tapp.ablations.sensitivity import entropy, tv
from tapp.ablations.statistics import paired
from tapp.config import base_config, method_spec
from tapp.engine import Trainer, episode_forward, setup_determinism
from tapp.fileio import read_json, sha256_file
from tapp.models import TaskAdapterModel
from tools.posthoc import alignment_variants


def test_frozen_text_and_qc():
    cs = co.frozen()
    assert tuple(cs) == co.TEXTS
    assert cs['Td'].sha256 == '58c773972724182f68b4bd15d3efca5424d59942e6d596221aff888f924d3e0f'
    assert cs['Td'].sha256 != co.PILOT_TD
    for key, pin in co.ORIGINAL.items():
        assert cs[key].sha256 == pin
    assert all(tuple(c.stages) == co.KEYS for c in cs.values())
    assert len(co.KEYS) == 76
    report, table = co.quality(cs)
    assert report == read_json(co.HOME / 'qc.json')
    assert table.encode() == (co.HOME / 'comparison.csv').read_bytes()
    assert report['Td']['all']['duplicates'] == 0
    assert report['Td']['all']['prompt_tokens']['n'] == 228
    with pytest.raises(ValueError):
        co.load('Ta', '0'*64)
    cs['Td'].stages[co.KEYS[0]][0] = 'many ' * 80
    with pytest.raises(RuntimeError):
        co.quality(cs)


@pytest.mark.parametrize('replacement', [[], ['a', 'b'], ['x', '', 'z'],
                                         ['x', 'X.', 'z'], ['x', 'Stage 2 moves', 'z']])
def test_bad_stages(replacement):
    stages = co.frozen()['Td'].stages
    stages[co.KEYS[0]] = replacement
    with pytest.raises(ValueError):
        co.validate(stages)
    del stages[co.KEYS[0]]
    with pytest.raises(ValueError):
        co.validate(stages)


def test_measures():
    feats = np.stack([np.eye(3), np.ones((3, 3))])
    m = text.metrics(feats)
    np.testing.assert_allclose(m['D_text'], [1, 0], atol=1e-12)
    assert m['minimum'][0] == 1
    f = np.zeros((2, 3, 2))
    f[:, :, 0] = [1, -1, 1]
    np.testing.assert_allclose(text.metrics(f)['D_text'], 4/3)
    a = np.arange(3) * 2 * np.pi / 3
    triangle = np.stack([np.sin(a), np.cos(a)], axis=1)
    assert 1 - text.stage_cosines(triangle).mean() == pytest.approx(1.5)
    assert st.distance(np.tile([1., -1., -1.], (7, 1)))['D_C'] == pytest.approx(np.sqrt(8/9))
    c = np.tile([1., -1., 0.], (7, 1))
    assert st.distance(c)['D_C'] == pytest.approx(np.sqrt(2/3))
    assert st.distance(c)['time_rms'] == 0
    assert st.distance(c.T)['D_C'] == 0
    assert st.distance(c.T)['time_rms'] == pytest.approx(np.sqrt(2/3))
    p = np.full((7, 3), 1/21)
    assert tv(p, p) == 0 and entropy(p) == pytest.approx(1)
    with pytest.raises(ValueError):
        text.unit(np.zeros(3))


def config(seed=916):
    cfg = base_config(f'B2_ssv2_s{seed}', 'train', 'ssv2', 'B2', seed)
    cfg.update(tier='standard', train_episodes_max=20000)
    cfg['ot'].update({'lambda': .2, 'tau': 1., 'grad_iters': 50})
    return cfg


def batch():
    return dict(support=torch.randn(5, 8, 3, 32, 32), query=torch.randn(5, 8, 3, 32, 32),
                episode=0, y=torch.arange(5), frames=[[1]*8]*10, classes=list(range(64, 69)),
                class_keys=list(co.KEYS[64:69]))


def test_config_and_partition(tmp_path):
    assert len(design.RUNS) == 4
    for rid, (seed, name) in design.RUNS.items():
        base = config(seed)
        cfg = design.derive(base, name)
        assert cfg['run_id'] == rid and cfg['corpus'] == name
        assert set(design.difference(base, cfg)) == {'corpus', 'run_id', 'tier', 'train_episodes_max'}
        assert cfg['ot'] == base['ot'] and cfg['init'] == base['init']
        assert cfg['train_episodes'] == 10000 and cfg['val_every'] == 2000
    with pytest.raises(ValueError):
        design.checked_manifest(tmp_path, 'test')


@torch.no_grad()
def test_joint_video_and_separate_text(monkeypatch):
    setup_determinism(916)
    model = TaskAdapterModel.build_tiny().eval()
    cs, b, spec = co.frozen(), batch(), method_spec(config())
    expected = episode_forward(model, b, cs['T0'], spec, 'cpu', return_cos=True)
    v = alignment_variants(expected['cos'], expected['vis'], expected['n_stages'], spec.ot)
    calls, videos = [], []
    old_text, old_video = model.encode_class_text, model.encode_videos

    def enc(t):
        calls.append(len(t))
        return old_text(t)

    def video(x):
        videos.append(len(x))
        return old_video(x)

    monkeypatch.setattr(model, 'encode_class_text', enc)
    monkeypatch.setattr(model, 'encode_videos', video)
    data = ex.encode(model, [b, b], cs, spec.ot, 'cpu', 'one')
    assert calls == [3]*15 and videos == [5]*4
    data = ex.encode(model, [b], cs, spec.ot, 'cpu', 'two')
    assert len(calls) == 30
    ex.consistent(data, dict(episodes=[b]))
    z = data['T0']
    np.testing.assert_array_equal(z['C'][0], expected['cos'].numpy())
    assert all(not np.array_equal(z['C'], data[n]['C']) for n in ['Ta', 'Td'])
    for k, (p, sem, fused) in v.items():
        np.testing.assert_array_equal(z[k + '_sem'][0], sem.numpy())
        np.testing.assert_array_equal(z[k + '_fused'][0], fused.numpy())
    for item in data.values():
        close = (item['C'] * item['constref_P'].astype('f')).sum((-2, -1))
        np.testing.assert_allclose(close, item['constref_sem'], atol=1e-7)
    cols, info, _ = st.per_cell(z)
    assert [info[k]['n'] for k in ('all', 'true', 'wrong')] == [25, 5, 20]
    assert all(v['changed'] == 0 for v in ex.reproduce(z, z).values())
    data['Ta']['vis'] = data['Ta']['vis'] + 1
    with pytest.raises(ValueError):
        ex.consistent(data, dict(episodes=[b]))


def test_parallel_text_groups():
    model = torch.nn.Linear(4, 3).eval()
    groups = [torch.randn(3, 4) for i in range(7)]
    np.testing.assert_array_equal(text.encode_prompts(model, groups, 'cpu', 1),
                                  text.encode_prompts(model, groups, 'cpu', 3))


def test_train_d7(proj):
    setup_determinism(916)
    cfg = design.derive(config(), 'Td')
    cfg.update(train_episodes=2, val_every=1, num_workers=0)
    out = proj / 'isolated'
    out.mkdir()
    b, c = batch(), co.frozen()['Td']
    t = Trainer(cfg, out, torch.device('cpu'), model=TaskAdapterModel.build_tiny(),
                train_ds=[b, b], val_ds=[b], corpus=c)
    assert t.train()['episodes_done'] == 2 and t.corpus is c
    assert t.state['best']['episode'] == max(t.state['val_history'],
        key=lambda x: (x['acc_fused'], x['episode']))['episode']
    assert all((out / f'{ck}_trainable.pt').exists() for ck in ('best', 'last'))
    assert not (proj / 'runs').exists()


def test_design_contrasts():
    values, preds = {}, {}
    for seed in design.SEEDS:
        matrix = st.layout(seed)
        assert len(matrix) == 14
        assert sum(k[0] == 'last' for k in matrix) == 9
        assert len(set(matrix.values())) == len(matrix)
    for ck, train, infer in matrix:
        # Direct interaction (70-60) - (55-50) = +5 pp.
        a = {('Td', 'Td'): 70, ('Td', 'Ta'): 60, ('Ta', 'Td'): 55, ('Ta', 'Ta'): 50}
        v = a.get((train, infer), 50)
        rec = {f'{p}_{b}_pct': np.array([v, v]) for p in design.VARIANTS for b in st.BRANCHES}
        rec.update({'G_' + b + '_pp': np.array([v - 50, v - 50]) for b in st.BRANCHES})
        values[ck, train, infer] = rec
        preds[ck, train, infer] = {}
    effects, _ = st.contrasts(values, preds, np.array([0]))
    assert effects['last/I_adapt_own_sem_pp'].tolist() == [5, 5]
    assert effects['last/train_Td/I_text_fused_pp'].tolist() == [10, 10]
    assert effects['last/infer_Td/train_Td-Ta/own_sem_pp'].tolist() == [15, 15]
    assert paired(effects, 200) == paired(effects, 200)


def test_asymmetric_own_replacement():
    y = np.arange(5)[None]
    old = np.eye(5)[[0, 1, 2, 4, 3]][None]
    new = np.eye(5)[[1, 0, 2, 3, 3]][None]
    z = dict(y=y, vis=old, C=np.zeros((1, 5, 5, 7, 3)), P=np.ones((1, 5, 5, 7, 3))/21,
             constref_P=np.ones((7, 3))/21, ot=np.zeros((1, 5)), constref_ot=np.zeros(5))
    for v in design.VARIANTS:
        for b in st.BRANCHES:
            z[v + '_' + b] = old if v == 'own' else new
    cols, info, _ = st.per_cell(z)
    for b in st.BRANCHES:
        assert cols['G_' + b + '_pp'].tolist() == [20]
        for v in design.VARIANTS[1:]:
            assert info[b][v] == dict(changed_fraction=.6, right_to_wrong=2, wrong_to_right=1)


def test_diagonals_both_policies_and_confidence_intervals():
    y = np.tile(np.arange(5), (2, 1))
    old = np.array([[0, 1, 2, 4, 3], [0, 1, 2, 3, 4]])
    new = np.array([[1, 0, 2, 3, 3], [0, 1, 2, 3, 4]])
    names = ['vis'] + [v + '_' + b for v in design.VARIANTS for b in st.BRANCHES]
    values, preds = {}, {}
    for key in st.layout(916):
        ck, train, infer = key
        pred = new if (train == 'Td') == (ck == 'last') else old
        preds[key] = {k: pred for k in names}
        values[key] = {k + '_pct': st.accuracy(pred, y) for k in names}
        values[key].update({'G_' + b + '_pp': np.zeros(2) for b in st.BRANCHES})
    effects, flips = st.contrasts(values, preds, y)
    expected = {p + '/diagonal/' + pair for p in ('best', 'last')
                for pair in ('Ta-T0', 'Td-Ta', 'Td-T0')}
    assert expected == {k for k in flips if '/diagonal/' in k}
    cols = {k: v for k, v in effects.items() if '/diagonal/' in k}
    stats = paired(cols)
    for tag in expected:
        for k in names:
            assert tag + '/' + k + '_pp' in stats
            assert tag + '/' + k + '/changed_fraction' in stats
    for ck, sign in [('last', 1), ('best', -1)]:
        tag = ck + '/diagonal/Td-Ta'
        assert flips[tag]['vis'] == dict(changed_fraction=.3, right_to_wrong=2 if sign == 1 else 1,
                                         wrong_to_right=1 if sign == 1 else 2)
        np.testing.assert_array_equal(cols[tag + '/own_sem_pp'], [-20*sign, 0])
        for key, a in [('vis_pp', [-20*sign, 0]), ('own_fused/changed_fraction', [.6, 0]),
                       ('own_sem/right_to_wrong_n', [4 if sign == 1 else 2, 0]),
                       ('uniform_sem/wrong_to_right_n', [2 if sign == 1 else 4, 0])]:
            idx = np.random.default_rng(0).integers(0, 2, (10000, 2))
            lo, hi = np.percentile(np.array(a)[idx].mean(1), [2.5, 97.5])
            assert stats[tag + '/' + key] == dict(mean=np.mean(a), lo=lo, hi=hi)


def test_full_synthetic_matrix(tmp_path):
    n = 500
    scores = np.tile(np.eye(5, dtype=np.float32), (n, 1, 1))
    p = np.full((n, 5, 5, 7, 3), 1 / 21)
    z = dict(vis=scores, y=np.tile(np.arange(5), (n, 1)), episode=np.arange(n),
             frames=np.zeros((n, 10, 8)), classes=np.tile(np.arange(64, 69), (n, 1)),
             C=np.zeros_like(p), P=p, constref_P=p[0, 0, 0],
             ot=np.zeros((n, 5)), constref_ot=np.zeros(5))
    for v in design.VARIANTS:
        z[v + '_fused'] = scores
        z[v + '_sem'] = scores
    for path in st.layout(916).values():
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        arrays(f, **z)
    st.analyze(tmp_path, 916, tmp_path, repeats=10)
    result = read_json(tmp_path / 'summary.json')
    assert len(result['cells']) == 14
    assert result['paired']['last/I_adapt_own_fused_pp']['mean'] == 0
    assert result['cells']['last/Td/Ta']['wrong']['n'] == 10000
    assert result['cells']['best/T0/Td']['true']['n'] == 2500


def test_history_read_only(tmp_path, monkeypatch):
    f = tmp_path / 'original'
    f.write_bytes(b'old')
    pins = {'original': sha256_file(f)}
    monkeypatch.setattr(design, 'P1', pins)
    monkeypatch.setattr(design, 'ORIGINALS', {})
    monkeypatch.setattr(design, 'SEEDS', ())
    design.verify_history(tmp_path, tmp_path)
    assert f.read_bytes() == b'old' and list(tmp_path.iterdir()) == [f]
    f.write_bytes(b'changed')
    with pytest.raises(ValueError):
        design.verify_history(tmp_path, tmp_path)
    assert f.read_bytes() == b'changed'


def test_namespace_dry_run_and_failure(proj, monkeypatch):
    monkeypatch.delenv('PROJ', raising=False)
    sha = '1'*64
    monkeypatch.setattr(runner.infra, 'git', lambda *a: sha)
    monkeypatch.setattr(runner.infra, 'revision', lambda: sha)
    old = proj / 'ablations/dual_f462_01'
    old.mkdir(parents=True)
    save(old / 'keep.json', {'old': True})
    assert runner.main(['plan', '--batch', old.name]) == 0
    assert len(runner.JOBS) == 19
    assert list(old.parent.iterdir()) == [old]
    with pytest.raises(ValueError):
        runner.directory(proj, design.BASE, 'x')
    with pytest.raises(ValueError):
        runner.directory(proj, sha, '../runs')
    with pytest.raises(ValueError):
        runner.receipt(old, 'corpus', sha)
    with pytest.raises(ValueError):
        runner.complete(old, sha)
    monkeypatch.setattr(runner.infra, 'supervise', lambda *a: 4)
    args = ['corpus', '--batch', old.name, '--execute']
    assert runner.main(args) == 4
    with pytest.raises(ValueError):
        runner.main(args)
    assert read_json(old / 'keep.json') == {'old': True}
    assert len(list(old.iterdir())) == 1


def test_receipt_and_exit(tmp_path):
    sha = 'a'*64
    d = runner.directory(tmp_path, sha, 'trial')
    out, log, rcpt = runner.infra.job_paths(d, 'corpus')
    for folder in (out, log, rcpt.parent):
        folder.mkdir(parents=True)
    save(log / 'dependencies.json', {})
    save(out / 'record.json', {})
    (log / 'exit.rc').write_text('0')
    save(rcpt, dict(study='E3', job='corpus', commit=sha, rc=0,
                    outputs=runner.infra.hashes(out), logs=runner.infra.hashes(log)))
    assert runner.receipt(d, 'corpus', sha)['rc'] == 0
    save(out / 'extra.json', {})
    with pytest.raises(ValueError):
        runner.receipt(d, 'corpus', sha)
    failure = tmp_path / 'failure'
    failure.mkdir()
    assert runner.infra.supervise([sys.executable, '-c', 'raise SystemExit(5)'], failure, dict(os.environ)) == 5
    assert (failure / 'exit.rc').read_text().strip() == '5'
