"""One supervised stage per invocation. Exclusive directories are also per-job locks."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from tapp import paths
from tapp.fileio import read_json, sha256_file
from .common import FORMAL, POST, NEW, checked, require, save

CPU = ("prepare", "e4", "means", "verify")
GPU = ("numerics", "train", "export", "e2", "e1")
CODE = paths.CODE_ROOT


def now():
    return datetime.now(timezone(timedelta(hours=-5))).isoformat(timespec="seconds")


def project():
    names = [Path(os.environ[k]) for k in ("PROJ", "TAPP_PROJ") if os.getenv(k)]
    roots = {p.resolve() for p in names}
    require(len(roots) == 1 and all(p.is_absolute() for p in names),
            "Set an absolute PROJ. TAPP_PROJ must agree if present.")
    root = roots.pop()
    require(root.is_dir() and not root.is_relative_to(CODE), "Project must be outside code")
    return root


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*CPU, *GPU, "preflight"))
    p.add_argument("--batch", required=True)
    p.add_argument("--archive", type=Path, help="Root containing posthoc/ and params/ (default PROJ)")
    p.add_argument("--gpu", type=int, choices=[0, 1])
    p.add_argument("--seed", type=int, choices=[916, 2026])
    p.add_argument("--run", choices=NEW)
    p.add_argument("--closed-test", action="store_true", help="Separate user authorization required")
    p.add_argument("--experiment", choices=["e1", "e2"], help="Descriptive two-seed means")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true")
    actions.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", a.batch), "Unsafe batch ID")
    require((a.stage == "train") == bool(a.run), "--run is required only for train")
    require((a.stage == "means") == bool(a.experiment), "--experiment is required only for means")
    require((a.stage in GPU) == (a.gpu is not None), "Specify --gpu 0 or 1 only on GPU stages")
    require(a.seed is None or a.stage in ("e1", "e2", "export"), "--seed for e1/e2/export")
    require(not a.closed_test or a.stage == "e1", "Only e1 has an optional closed test")
    a.seed = a.seed or 916
    return a


def plan(a):
    s = a.stage
    split = "test" if a.closed_test else "val"
    deps = ["preflight"] if s in GPU else []
    if s == "train":
        key = "runs/" + a.run
        deps += ["configs", "numerics"]
    elif s == "e1":
        key = f"E1/{split}_s{a.seed}"
        deps += ["runs/" + rid for rid in NEW if rid.endswith(f"_s{a.seed}")]
    elif s == "export":
        key = f"cache/B2_ssv2_s{a.seed}"
    elif s == "e2":
        key = f"E2/s{a.seed}"
        deps.append(f"cache/B2_ssv2_s{a.seed}")
    elif s == "means":
        key = "summaries/" + a.experiment
        deps = [("E1/val_s" if a.experiment == "e1" else "E2/s") + str(i) for i in (916, 2026)]
    else:
        key = {"prepare": "configs", "e4": "E4"}.get(s, s)
    return key, deps


def git(*args):
    return subprocess.check_output(["git", *args], cwd=CODE, text=True).strip()


def revision():
    require(not git("status", "--porcelain"), "Commit or isolate local changes before execution")
    return git("rev-parse", "HEAD")


def safe(batch, path):
    require(path.is_relative_to(batch) and path.resolve() == path, f"Unsafe output path: {path}")
    return path


def job_paths(batch, key):
    require(re.fullmatch(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)?", key), key)
    tag = key.replace("/", ".")
    return (safe(batch, batch / key), safe(batch, batch / "logs" / tag),
            safe(batch, batch / "checksums" / (tag + ".json")))


def hashes(folder):
    require(folder.is_dir(), folder)
    result = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), path)
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = sha256_file(path)
    require(result, f"Empty output: {folder}")
    return result


def verify(batch, key, commit):
    out, log, receipt = job_paths(batch, key)
    record = read_json(receipt)
    require(record["commit"] == commit and record["key"] == key and record["rc"] == 0
            and (log / "exit.rc").read_text().strip() == "0"
            and record["outputs"] == hashes(out) and record["logs"] == hashes(log), key)
    for dep, digest in read_json(log / "input_hashes.json")["dependencies"].items():
        require(sha256_file(job_paths(batch, dep)[2]) == digest, f"Dependency changed: {dep}")
    return record


def cards():
    require(os.getenv("CUDA_VISIBLE_DEVICES") in (None, "0,1"), "Unexpected parent GPU allocation")
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                       "--format=csv,noheader,nounits"], text=True)
    ids = dict(line.split(", ") for line in listing.strip().splitlines())
    require(set(ids) == {"0", "1"} and len(set(ids.values())) == 2 and all(
        re.fullmatch(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", u)
        for u in ids.values()), "Expected precisely two full GPUs")
    return ids


def environment(expected):
    import resource
    import torch

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    require(limits[1] == hard and (limits[0] == -1 or limits[0] >= 65536), limits)
    data = project().parent
    require(Path(sys.prefix).resolve() == data / "envs/tapp" and
            os.environ.get("DATA") == str(data) and os.environ.get("TMPDIR") == str(data / "tmp"),
            "Activate tapp and export DATA and TMPDIR")
    require(torch.__version__.split("+")[0] == "2.2.2", torch.__version__)
    count = torch.cuda.device_count()
    require(torch.cuda.is_available() and count == (1 if expected else 2), count)
    result = dict(python=sys.executable, nofile=limits, torch=torch.__version__, visible_gpus=count,
                  data=str(data), tmpdir=os.environ["TMPDIR"], clip=str(paths.clip_path()),
                  CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES"), devices=[])
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        actual = str(getattr(props, "uuid", "") or "")
        if expected:
            require(os.environ["CUDA_VISIBLE_DEVICES"] == expected and torch.cuda.current_device() == 0,
                    "Unexpected binding")
            if actual:
                require(actual.lower().removeprefix("gpu-") == expected[4:].lower(), actual)
        require(torch.ones(1, device=f"cuda:{i}", dtype=torch.float64).item() == 1, i)
        result["devices"].append(dict(name=props.name, uuid=actual))
    return result


def compute(a, root, batch, source, out):
    stage, rid = a.stage, f"B2_ssv2_s{a.seed}"
    if stage == "e4":
        from .fusion import run
        run(source, out)
    elif stage == "prepare":
        from .design import prepare
        prepare(root, out)
    elif stage == "means":
        from .statistics import describe_seeds
        entries = [read_json(batch / k / "summary.json")["paired"] for k in plan(a)[1]]
        result = (describe_seeds(entries) if a.experiment == "e2" else
                  {k: describe_seeds([v[k] for v in entries]) for k in ("last", "best")})
        save(out / "descriptive.json", result)
    elif stage == "preflight":
        from .design import designs, manifest, model_inputs
        model_inputs(root)
        list(designs(root))
        for name in FORMAL:
            if not name.startswith("code/"):
                checked(root, name)
        for name in POST:
            if name.endswith(".npz") and name.startswith(("params/", "posthoc/swap/")):
                checked(source, name, POST)
            if name.startswith(("posthoc/ckpt-val/A-M_ssv2_", "posthoc/ckpt-val/B2_ssv2_")):
                if (source / name).exists():
                    checked(source, name, POST)
                else:
                    print("Missing P1 validation archive, E1 requires fresh inference:", name)
        for name in ("val", "train_s916", "train_s2026"):
            manifest(root, name)
        save(out / "devices.json", cards())
    elif stage == "numerics":
        from .numerical import run
        run(source, out, "cuda")
    else:
        from . import experiments as exp
        import torch
        dev = torch.device("cuda")
        if stage == "train":
            exp.train(root, batch, a.run, out)
        elif stage == "export":
            exp.export_cache(root, source, rid, out, dev)
        elif stage == "e2":
            exp.sweep(root, source, rid, batch / "cache" / rid, out, dev)
        elif stage == "e1":
            exp.e1(root, batch, source, a.seed, "test" if a.closed_test else "val", out, dev)
        else:
            raise ValueError(stage)


def supervise(command, log, env):
    rc = 90
    try:
        with (log / "stdout.log").open("xb") as f:
            child = subprocess.Popen(command, cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
            save(log / "process.json", dict(pid=child.pid, started=now(),
                                             gpu=env.get("CUDA_VISIBLE_DEVICES")))
            rc = child.wait()
    finally:
        with (log / "exit.rc").open("x") as f:
            print(rc, file=f)
    return rc


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    a = parse(args)
    root = project()
    batch = root / "ablations" / a.batch
    source = (a.archive or root).resolve()
    key, deps = plan(a)
    out, log, receipt = job_paths(batch, key)
    print(json.dumps(dict(stage=a.stage, gpu=a.gpu, task=key, read=[str(root), str(source),
                          *([str(batch)] if a.stage == "verify" else []),
                          *[str(batch / k) for k in deps]], write=[] if a.stage == "verify" else
                          list(map(str, (out, log, receipt))), dry_run=not a.execute)), flush=True)
    if not a.execute:
        return 0
    commit = revision()
    if a.stage == "verify":
        jobs = sorted((batch / "logs").iterdir())
        require(jobs, "No jobs")
        for entry in jobs:
            verify(batch, entry.name.replace(".", "/"), commit)
            print("Verified", entry.name)
        return 0
    for k in deps:
        verify(batch, k, commit)
    env = dict(os.environ, PROJ=str(root), TAPP_PROJ=str(root), PYTHONDONTWRITEBYTECODE="1")
    if a.gpu is not None:
        ids = cards()
        require(ids == read_json(batch / "preflight/devices.json"), "Device mapping changed")
        env["CUDA_VISIBLE_DEVICES"] = ids[str(a.gpu)]
    elif a.stage != "preflight":
        env["CUDA_VISIBLE_DEVICES"] = ""
    for path in (out, log, receipt):
        require(not os.path.lexists(path), f"Preserve existing {path}")
    log.mkdir(parents=True)
    out.mkdir(parents=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save(log / "launch.json", dict(commit=commit, key=key, argv=args, started=now(), source=str(source),
                                   project=str(root), dependencies=deps, python=sys.executable))
    rc = supervise([sys.executable, "-B", "-u", "-m", "tapp.ablations.runner", *args], log, env)
    print("Child exit", rc, log)
    if rc:
        return rc if rc > 0 else 128 - rc
    require(revision() == commit, "Code changed during execution")
    save(receipt, dict(commit=commit, key=key, rc=rc, finished=now(), outputs=hashes(out), logs=hashes(log)))
    return 0


def child():
    a = parse(sys.argv[1:])
    root = project()
    batch = root / "ablations" / a.batch
    key, deps = plan(a)
    out, log, _ = job_paths(batch, key)
    launch = read_json(log / "launch.json")
    require(a.execute and launch["argv"] == sys.argv[1:] and not any(out.iterdir())
            and not (log / "exit.rc").exists(), "Require a fresh supervised stage")
    if a.stage in GPU or a.stage == "preflight":
        uuid = None if a.gpu is None else read_json(batch / "preflight/devices.json")[str(a.gpu)]
        save(log / "device.json", environment(uuid))
    save(log / "input_hashes.json", dict(formal_pins=FORMAL, posthoc_pins=POST,
                                        statistics=dict(bootstrap=10000, unit="episode", seed=0,
                                                        ci="percentile 95%", exploratory=True),
                                        dependencies={k: sha256_file(job_paths(batch, k)[2]) for k in deps}))
    compute(a, root, batch, Path(launch["source"]), out)


if __name__ == "__main__":
    child()
