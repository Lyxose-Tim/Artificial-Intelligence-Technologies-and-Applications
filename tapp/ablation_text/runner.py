"""E3-only stage driver. Never accept an arbitrary run directory or a legacy receipt."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from tapp.ablations import runner as infra
from tapp.ablations.common import require, save
from tapp.fileio import read_json, sha256_file
from .corpus import HOME, TEXTS, frozen, quality
from .design import (BASE, RUNS, SEEDS, checked_manifest, input_record, prepare, verify_history)


def graph():
    """Values are (GPU required, dependencies). CPU stages cannot inherit CUDA devices."""
    jobs = {'corpus': (False, []), 'configs': (False, ['corpus']),
            'preflight': (False, ['configs', 'corpus']), 'text_metrics': (False, ['preflight'])}
    for s in SEEDS:
        frozen_key = f'frozen_eval/s{s}'
        jobs[frozen_key] = (True, ['preflight', 'text_metrics'])
        cross = []
        for t in TEXTS:
            needed = ['preflight', frozen_key]
            if t != 'T0':
                run = f'runs/E3-{t}_ssv2_s{s}'
                jobs[run] = (True, ['preflight', 'configs', frozen_key])
                needed.append(run)
            key = f'cross_eval/{t}_s{s}'
            jobs[key] = (True, needed)
            cross.append(key)
        jobs[f'statistics/s{s}'] = (False, [frozen_key, *cross])
    jobs['summaries'] = (False, [f'statistics/s{s}' for s in SEEDS])
    return jobs


JOBS = graph()


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=[*JOBS, 'verify', 'plan'])
    parser.add_argument('--batch', required=True, help='Suffix only. E3 namespace and commit are automatic.')
    parser.add_argument('--archive', type=Path, help='Read-only original P1 root. Defaults to PROJ.')
    parser.add_argument('--gpu', choices=(0, 1), type=int)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true')
    action.add_argument('--execute', action='store_true')
    a = parser.parse_args(argv)
    require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', a.batch), 'Unsafe suffix')
    require((a.gpu is not None) == JOBS.get(a.job, (False, []))[0], 'GPU selection mismatch')
    require(not (a.job == 'plan' and a.execute), 'plan is read-only')
    return a


def directory(root, commit, suffix):
    require(re.fullmatch('[0-9a-f]{64}', commit) and commit != BASE, 'Require E3 commit')
    require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', suffix), 'Unsafe suffix')
    path = root / 'ablations' / f'e3_{commit[:12]}_{suffix}'
    return infra.safe(root, path)


def receipt(batch, job, commit):
    require(job in JOBS and batch.name.startswith('e3_' + commit[:12] + '_'), 'E3 only')
    out, log, path = infra.job_paths(batch, job)
    item = read_json(path)
    require(item['study'] == 'E3' and item['commit'] == commit and item['job'] == job
            and item['rc'] == 0 and (log / 'exit.rc').read_text().strip() == '0'
            and item['outputs'] == infra.hashes(out) and item['logs'] == infra.hashes(log), job)
    require(read_json(log / 'dependencies.json') == dependencies(batch, job), 'Changed dependency')
    return item


def dependencies(batch, job):
    return {k: sha256_file(infra.job_paths(batch, k)[2]) for k in JOBS[job][1]}


def complete(batch, commit):
    require(batch.name.startswith('e3_' + commit[:12] + '_')
            and (batch / 'logs').is_dir() and (batch / 'checksums').is_dir(), 'No E3 ledger')
    expected = {job.replace('/', '.') for job in JOBS}
    require({p.name for p in (batch / 'logs').iterdir()} == expected
            and {p.name for p in (batch / 'checksums').iterdir()} ==
            {tag + '.json' for tag in expected}, 'Incomplete E3 task set')
    for job in JOBS:
        receipt(batch, job, commit)
    print('Verified E3 jobs', len(expected))


def compute(a, root, batch, archive, out):
    from tapp.ablations.design import frame_digest, model_inputs

    job = a.job
    if job == 'corpus':
        corpora = frozen()
        qc, table = quality(corpora)
        require(table.encode() == (HOME / 'comparison.csv').read_bytes() and
                qc == read_json(HOME / 'qc.json'), 'QC drift')
        for name in ('comparison.csv', 'freeze.json', 'qc.json', 'Td_ssv2.yml'):
            with (out / name).open('xb') as f:
                f.write((HOME / name).read_bytes())
        save(out / 'prompts.json', {t: {k: c.prompts(k) for k in c.stages} for t, c in corpora.items()})
    elif job == 'configs':
        prepare(root, out)
    elif job == 'preflight':
        model_inputs(root)
        verify_history(root, archive)
        for s in SEEDS:
            checked_manifest(root, f'train_s{s}')
        save(out / 'site.json', dict(cards=infra.cards(), inputs=input_record(),
                                     frames=frame_digest(root, checked_manifest(root, 'val'))))
    elif job == 'text_metrics':
        import torch
        from .text import measure
        torch.set_num_threads(1)
        measure(root, root, out, workers=6)
    elif job == 'summaries':
        from tapp.ablations.statistics import describe_seeds
        entries = [read_json(batch / k / 'summary.json')['paired'] for k in JOBS[job][1]]
        save(out / 'seed_means.json', describe_seeds(entries))
    elif job.startswith('statistics/'):
        from .statistics import analyze
        analyze(batch, int(job.split('/s')[1]), out)
    else:
        import torch
        from .experiment import train, evaluate
        dev = torch.device('cuda')
        kind, rid = job.split('/')
        if kind == 'runs':
            require(rid in RUNS, rid)
            train(root, batch, rid, out, dev)
        else:
            best = kind == 'frozen_eval'
            train_text = 'T0' if best else rid.split('_')[0]
            evaluate(root, archive, batch, out, int(rid.split('s')[-1]), train_text, best, dev)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    a = parse(args)
    root = infra.project()
    commit = infra.revision() if a.execute else infra.git('rev-parse', 'HEAD')
    batch = directory(root, commit, a.batch)
    archive = (a.archive or root).resolve()
    require(not archive.is_relative_to(batch), 'Archive cannot be E3 outputs')
    jobs = JOBS if a.job in ('verify', 'plan') else [a.job]
    for k in jobs:
        out, log, stamp = infra.job_paths(batch, k)
        print(json.dumps(dict(job=k, gpu_required=JOBS[k][0], gpu=a.gpu, dependencies=JOBS[k][1],
                              project=str(root), archive=str(archive), commit=commit,
                              paths=list(map(str, (out, log, stamp))), dry_run=not a.execute)), flush=True)
    if not a.execute:
        return 0
    if a.job == 'verify':
        complete(batch, commit)
        verify_history(root, archive)
        frozen()
        return 0
    for dep in JOBS[a.job][1]:
        receipt(batch, dep, commit)
    env = dict(os.environ, PROJ=str(root), TAPP_PROJ=str(root), PYTHONDONTWRITEBYTECODE='1')
    if a.gpu is not None:
        ids = infra.cards()
        require(ids == read_json(batch / 'preflight/site.json')['cards'], 'GPU map changed')
        env['CUDA_VISIBLE_DEVICES'] = ids[str(a.gpu)]
    elif a.job != 'preflight':
        env['CUDA_VISIBLE_DEVICES'] = ''
    for path in (out, log, stamp):
        require(not os.path.lexists(path), f'Preserve {path}')
    log.mkdir(parents=True)
    out.mkdir(parents=True)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    save(log / 'launch.json', dict(args=args, commit=commit, batch=batch.name, python=sys.executable,
                                    archive=str(archive), start=infra.now(), inputs=input_record()))
    save(log / 'dependencies.json', dependencies(batch, a.job))
    rc = infra.supervise([sys.executable, '-B', '-u', '-m', 'tapp.ablation_text.runner', *args], log, env)
    print('Child exit', rc, log)
    if rc:
        return rc if rc > 0 else 128 - rc
    require(infra.revision() == commit, 'Code changed')
    save(stamp, dict(study='E3', job=a.job, commit=commit, finished=infra.now(), rc=0,
                     outputs=infra.hashes(out), logs=infra.hashes(log)))
    receipt(batch, a.job, commit)
    return 0


def child():
    a = parse(sys.argv[1:])
    root = infra.project()
    commit = infra.revision()
    batch = directory(root, commit, a.batch)
    require(a.execute and a.job in JOBS, 'Supervised jobs only')
    out, log, _ = infra.job_paths(batch, a.job)
    launch = read_json(log / 'launch.json')
    require(launch['args'] == sys.argv[1:] and launch['commit'] == commit
            and launch['inputs'] == input_record() and not any(out.iterdir())
            and not (log / 'exit.rc').exists(), 'Fresh E3 stage required')
    if a.gpu is not None or a.job == 'preflight':
        gpu = None if a.gpu is None else read_json(batch / 'preflight/site.json')['cards'][str(a.gpu)]
        save(log / 'device.json', infra.environment(gpu))
    compute(a, root, batch, Path(launch['archive']), out)


if __name__ == '__main__':
    child()
