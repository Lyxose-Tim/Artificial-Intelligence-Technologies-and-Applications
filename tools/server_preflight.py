"""Server deployment preflight (env doc §3, plan §9.5 before step ①). Read-only: it never moves, copies or
deletes files; every FAIL prints the command that fixes it.

    source ~/.bashrc && conda activate $DATA/envs/tapp
    cd $PROJ/code && python tools/server_preflight.py [--expect-commit <sha>]   # -> $PROJ/reports/preflight.json

Checks: environment variables; Python and the 55 locked packages (+ CLIP d05afc4) and ``pip check``;
both GPUs (capability, FP32 / FP64 kernels against CPU); CLIP weight sha256; system tools and git >= 2.29
(the repository uses SHA-256 objects); the code checkout (clean tree, ``git archive`` snapshot works);
the signed corpus (every QC_PASS entry under $PROJ, compared with code/corpus_snapshot); CMN split lists;
raw videos of both datasets against the official lists; disk, inodes, /dev/shm, RAM, open-file limit.
Exit code 1 if any check FAILs (WARN does not block).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))

from tapp import paths  # noqa: E402

CLIP_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
CLIP_COMMIT = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
CMN_SHA256 = {"train.list": "fd15c2eff0065ef3e70a3b4f364b9d7e1c1d2581ce73d22b83d0e4c91e799fb1",
              "val.list": "aa280e1ece78dc248ae3bda9668bbc549d4837a8dc1e1699f13525d32c1ece43",
              "test.list": "4e8b9ae7446331c47ece4c342cfe4f67896b717f4dea92ffd7659e72baeeddd6"}
SNAPSHOT = CODE / "corpus_snapshot" / "2026-12-12_signed"
# measured on local trial extractions: HMDB51 630,835 frames x ~28 KB, SSv2 ~480k frames x ~24 KB
FRAMES_GB_EST = {"hmdb51": 18.0, "ssv2": 12.0}
N_FRAME_FILES_EST = 1_120_000
RUNS_GB_EST = 15.0


class Report:
    def __init__(self):
        self.items = []

    def add(self, name, status, detail="", fix=None):
        self.items.append({"check": name, "status": status, "detail": detail, "fix": fix})
        mark = {"PASS": "  ok ", "WARN": " WARN", "FAIL": " FAIL", "INFO": " info"}[status]
        print(f"[{mark}] {name}: {detail}")
        if fix and status in ("FAIL", "WARN"):
            print(f"         fix: {fix}")

    def guard(self, name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (a crashing check is a failed check)
            self.add(name, "FAIL", f"{type(e).__name__}: {e}")

    @property
    def failed(self):
        return [i for i in self.items if i["status"] == "FAIL"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ------------------------------------------------------------------ checks
def check_env(rep: Report):
    proj = os.environ.get("PROJ")
    tp = os.environ.get("TAPP_PROJ")
    if not proj or not Path(proj).is_dir():
        rep.add("PROJ", "FAIL", f"PROJ={proj!r}", "export PROJ=/root/rivermind-data/tapp  (in ~/.bashrc)")
    elif tp and Path(tp).resolve() != Path(proj).resolve():
        rep.add("PROJ", "FAIL", f"TAPP_PROJ={tp} differs from PROJ={proj}", "unset TAPP_PROJ")
    else:
        rep.add("PROJ", "PASS", str(paths.proj_root()))
    if paths.proj_root().resolve() != CODE.parent.resolve():
        rep.add("code location", "WARN", f"code at {CODE}, expected $PROJ/code", "cd $PROJ/code")
    else:
        rep.add("code location", "PASS", str(CODE))
    clip = paths.clip_path()
    rep.add("CLIP_VIT_B16_PATH", "PASS" if clip.is_file() else "FAIL", str(clip),
            "export CLIP_VIT_B16_PATH=$PROJ/weights/ViT-B-16.pt")
    tmp = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    same = _same_fs(tmp, paths.proj_root())
    rep.add("TMPDIR", "PASS" if same else "WARN", f"{tmp} ({'data disk' if same else 'not on the data disk'})",
            "export TMPDIR=$DATA/tmp && mkdir -p $TMPDIR")


def _same_fs(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def check_python(rep: Report):
    from importlib import metadata

    v = sys.version_info
    rep.add("python", "PASS" if (v.major, v.minor) == (3, 10) else "FAIL", sys.version.split()[0])
    lock = {}
    for line in (CODE / "requirements.full.lock.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;#]+)", line.strip())
        if m:
            lock[m.group(1).lower().replace("_", "-")] = m.group(2)
    bad, missing = [], []
    for name, want in lock.items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if have.split("+")[0] != want:
            bad.append(f"{name} {have} != {want}")
    detail = f"{len(lock)} locked; mismatched {len(bad)}; missing {len(missing)}"
    rep.add("locked packages", "PASS" if not bad and not missing else "FAIL",
            detail + ("" if not (bad or missing) else f" {bad[:5]} {missing[:5]}"),
            "pip install --no-deps -r requirements.full.lock.txt")
    import torch

    cu = torch.version.cuda
    rep.add("torch build", "PASS" if torch.__version__.startswith("2.2.2") and cu and cu.startswith("12.1") else "FAIL",
            f"torch {torch.__version__} cuda {cu} cudnn {torch.backends.cudnn.version()}")
    try:
        d = metadata.distribution("clip")
        du = d.read_text("direct_url.json") or ""
        ok = CLIP_COMMIT in du
        rep.add("CLIP package", "PASS" if ok else "WARN", f"clip {d.version}; commit pinned: {ok}",
                f'pip install --no-deps "git+https://github.com/openai/CLIP.git@{CLIP_COMMIT}"')
    except metadata.PackageNotFoundError:
        rep.add("CLIP package", "FAIL", "clip not installed",
                f'pip install --no-deps "git+https://github.com/openai/CLIP.git@{CLIP_COMMIT}"')
    r = run([sys.executable, "-m", "pip", "check"])
    rep.add("pip check", "PASS" if r.returncode == 0 else "FAIL", (r.stdout or r.stderr).strip()[:300])


def check_gpu(rep: Report):
    import torch

    n = torch.cuda.device_count()
    rep.add("GPU count", "PASS" if n == 2 else "FAIL", f"{n} visible (CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')})", "unset CUDA_VISIBLE_DEVICES")
    g = torch.Generator().manual_seed(0)
    a = torch.rand(512, 512, generator=g, dtype=torch.float64)
    ref = a @ a
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        dev = torch.device(f"cuda:{i}")
        d64 = float((((a.to(dev) @ a.to(dev)).cpu()) - ref).abs().max())
        d32 = float((((a.float().to(dev) @ a.float().to(dev)).cpu().double()) - ref).abs().max() / ref.abs().max())
        lse = torch.logsumexp(a.to(dev), 1).cpu()
        d_lse = float((lse - torch.logsumexp(a, 1)).abs().max())
        ok = (p.major, p.minor) == (8, 9) and d64 < 1e-9 and d32 < 1e-3 and d_lse < 1e-12
        rep.add(f"GPU {i}", "PASS" if ok else "FAIL",
                f"{p.name} cap {(p.major, p.minor)} total {total / 2**30:.1f} GiB free {free / 2**30:.1f} GiB; "
                f"FP64 matmul err {d64:.1e}, FP32 rel {d32:.1e}, FP64 logsumexp {d_lse:.1e}")
        if free / total < 0.9:
            rep.add(f"GPU {i} idle", "WARN", f"only {free / total:.0%} memory free: another process is using it",
                    "nvidia-smi  (stop stray processes before starting workers)")


def check_clip_weight(rep: Report):
    p = paths.clip_path()
    h = sha256(p)
    rep.add("CLIP weight sha256", "PASS" if h == CLIP_SHA256 else "FAIL", f"{h[:16]}... ({p.stat().st_size / 2**20:.0f} MiB)",
            "re-upload ViT-B-16.pt (expected 5806e77c...)")


def check_tools(rep: Report):
    for t in ("ffmpeg", "ffprobe", "tmux", "git", "bsdtar"):
        w = shutil.which(t)
        rep.add(f"tool {t}", "PASS" if w else ("WARN" if t == "bsdtar" else "FAIL"), str(w),
                "apt-get install -y ffmpeg tmux git libarchive-tools")
    r = run(["git", "--version"])
    m = re.search(r"(\d+)\.(\d+)", r.stdout or "")
    ok = bool(m) and (int(m.group(1)), int(m.group(2))) >= (2, 29)
    rep.add("git >= 2.29 (SHA-256 repo)", "PASS" if ok else "FAIL", (r.stdout or r.stderr).strip())


def check_code(rep: Report, expect: str | None):
    r = run(["git", "-C", str(CODE), "rev-parse", "HEAD"])
    if r.returncode != 0:
        rep.add("code is a git checkout", "FAIL", (r.stderr or "").strip()[:300],
                "the worker snapshots runs with 'git archive': deploy with git clone (git >= 2.29), or "
                "'git config --global --add safe.directory $PROJ/code' if git reports dubious ownership")
        return
    head = r.stdout.strip()
    fmt = run(["git", "-C", str(CODE), "rev-parse", "--show-object-format"]).stdout.strip()
    rep.add("code is a git checkout", "PASS", f"HEAD {head[:16]}... ({fmt or 'sha1'})")
    if expect:
        rep.add("expected commit", "PASS" if head.startswith(expect) else "FAIL", f"HEAD {head[:16]} vs {expect[:16]}",
                f"git -C $PROJ/code fetch && git -C $PROJ/code checkout {expect}")
    st = run(["git", "-C", str(CODE), "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
    rep.add("code tree clean", "PASS" if not st else "WARN",
            "no uncommitted changes" if not st else f"modified tracked files: {st.splitlines()[:5]}",
            "git -C $PROJ/code diff  (runs would record these changes as +dirty)")
    from tapp.runio import snapshot_code

    with tempfile.TemporaryDirectory() as td:
        info = snapshot_code(CODE, Path(td))
        n = sum(1 for _ in (Path(td) / "code").rglob("*") if _.is_file())
        ok = (Path(td) / "code" / "queue" / "worker.py").exists() and (Path(td) / "code" / "tapp").is_dir()
        rep.add("run snapshot (git archive)", "PASS" if ok else "FAIL", f"{n} files, commit {info['commit'][:16]}, "
                f"dirty={info['dirty']}")


def check_corpus(rep: Report):
    root = paths.proj_root()
    qc = root / "corpus_v" / "QC_PASS"
    if not qc.exists():
        rep.add("corpus QC_PASS", "FAIL", f"{qc} missing",
                f"cp -rn {SNAPSHOT}/corpus_v {SNAPSHOT}/corpus_alt {SNAPSHOT}/raw $PROJ/")
        return
    entries = re.findall(r"^  ([0-9a-f]{64})  (\S+)$", qc.read_text(encoding="utf-8"), re.M)
    snap_qc = SNAPSHOT / "corpus_v" / "QC_PASS"
    same_sig = snap_qc.exists() and sha256(snap_qc) == sha256(qc)
    rep.add("QC_PASS = repo snapshot", "PASS" if same_sig else "WARN",
            f"{len(entries)} entries; {'identical to' if same_sig else 'differs from'} {snap_qc.relative_to(CODE)}")
    bad, missing, missing_ok = [], [], []
    for h, rel in entries:
        p = root / rel
        if not p.exists():
            sp = SNAPSHOT / rel
            (missing_ok if sp.exists() and sha256(sp) == h else missing).append(rel)
        elif sha256(p) != h:
            bad.append(rel)
    if bad or missing:
        rep.add("corpus files vs QC_PASS", "FAIL", f"changed {bad[:5]}, missing {missing[:5]}",
                "re-upload the signed corpus; never edit frozen files")
    elif missing_ok:
        rep.add("corpus files vs QC_PASS", "FAIL",
                f"{len(missing_ok)} file(s) missing under $PROJ but intact in the repo snapshot (e.g. {missing_ok[0]})",
                f"mkdir -p $PROJ/raw && cp -n {SNAPSHOT}/raw/*.json $PROJ/raw/")
    else:
        rep.add("corpus files vs QC_PASS", "PASS", f"all {len(entries)} files match")


def check_cmn(rep: Report) -> Path | None:
    from prepare_data import default_cmn_dir

    try:
        d = default_cmn_dir()
    except FileNotFoundError:
        rep.add("CMN smsm-100 lists", "FAIL", "not found ($PROJ/repos/CMN/smsm-100 or $TAPP_CMN_DIR)",
                "mkdir -p $PROJ/repos/CMN/smsm-100 and upload train.list / val.list / test.list "
                "from the local repos/CMN/smsm-100 (needed by prepare_data.py for SSv2)")
        return None
    bad = [f for f, h in CMN_SHA256.items() if not (d / f).exists() or sha256(d / f) != h]
    rep.add("CMN smsm-100 lists", "PASS" if not bad else "FAIL", f"{d}; mismatched {bad}",
            "re-upload the three lists from the local repos/CMN/smsm-100")
    return d if not bad else None


def check_data(rep: Report, cmn: Path | None):
    from prepare_data import split_videos, video_index

    for ds, sub, n_expect in (("hmdb51", "videos", 6766), ("ssv2", "ssv2_cmn_10k", 10000)):
        if ds == "ssv2" and cmn is None:
            rep.add(f"videos {ds}", "FAIL", "skipped: CMN lists unavailable")
            continue
        vdir = paths.data_dir(ds) / "raw" / sub
        if not vdir.is_dir():
            rep.add(f"videos {ds}", "FAIL", f"{vdir} missing")
            continue
        vids = video_index(vdir)
        listed = [n for rows in split_videos(ds, cmn).values() for n, _ in rows]
        miss = [n for n in listed if n not in vids]
        empty = [n for n in listed if n in vids and vids[n].stat().st_size == 0]
        ok = not miss and not empty and len(listed) == n_expect
        rep.add(f"videos {ds}", "PASS" if ok else "FAIL",
                f"{len(listed)} listed, {len(vids)} files under {vdir}, missing {len(miss)} {miss[:3]}, "
                f"empty {len(empty)}")
        if ds == "ssv2":
            sr = vdir / "selection_report.json"
            if not sr.exists():
                sr = vdir.parent / "selection_report.json"
            rep.add("ssv2 selection_report.json", "PASS" if sr.exists() else "WARN", str(sr))
        fr = paths.frames_root(ds)
        if fr.exists():
            n_done = sum(1 for _ in fr.iterdir())
            rep.add(f"frames {ds}", "INFO", f"{fr} already has {n_done} video directories (extraction resumes)")


def check_resources(rep: Report):
    root = paths.proj_root()
    du = shutil.disk_usage(root)
    need = sum(FRAMES_GB_EST.values()) + RUNS_GB_EST
    for ds in FRAMES_GB_EST:
        fr = paths.frames_root(ds)
        if fr.exists() and any(fr.iterdir()):
            need -= FRAMES_GB_EST[ds] * 0.5  # partly extracted already; rough
    free = du.free / 2**30
    rep.add("disk space", "PASS" if free >= need + 10 else ("WARN" if free >= need else "FAIL"),
            f"{free:.0f} GiB free of {du.total / 2**30:.0f}; estimated need {need:.0f} GiB "
            f"(frames ~{sum(FRAMES_GB_EST.values()):.0f}, runs ~{RUNS_GB_EST:.0f}) + 10 GiB margin")
    if hasattr(os, "statvfs"):
        st = os.statvfs(root)
        ifree = st.f_favail if st.f_files else None
        if ifree is None:
            rep.add("inodes", "INFO", "filesystem reports no inode limit")
        else:
            rep.add("inodes", "PASS" if ifree > 1.5 * N_FRAME_FILES_EST else "FAIL",
                    f"{ifree:,} free; ~{N_FRAME_FILES_EST:,} frame files expected")
    shm = Path("/dev/shm")
    if shm.exists():
        s = shutil.disk_usage(shm)
        rep.add("/dev/shm", "PASS" if s.total >= 16 * 2**30 else "WARN",
                f"{s.total / 2**30:.0f} GiB total, {s.free / 2**30:.0f} GiB free")
    rep.add("CPU cores", "INFO", f"{os.cpu_count()} (frame extraction: --jobs {max(1, (os.cpu_count() or 2) - 2)})")
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        rep.add("open-file limit", "PASS" if soft >= 4096 else "WARN", f"soft {soft}, hard {hard}",
                "ulimit -n 65536  (before starting workers / extraction)")
    except ImportError:
        pass
    try:
        mem = [l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable")]
        rep.add("RAM", "INFO", mem[0] if mem else "?")
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-commit", default=None, help="commit the server checkout must be at")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--out", default="preflight.json", help="file name under $PROJ/reports (keep archived reports)")
    args = ap.parse_args()
    sys.path.insert(0, str(CODE / "tools"))
    rep = Report()
    t0 = time.time()
    print(f"preflight {time.strftime('%Y-%m-%d %H:%M:%S')} on {platform.node()} ({platform.platform()})")
    rep.guard("environment", lambda: check_env(rep))
    rep.guard("python", lambda: check_python(rep))
    if not args.skip_gpu:
        rep.guard("GPU", lambda: check_gpu(rep))
    rep.guard("CLIP weight", lambda: check_clip_weight(rep))
    rep.guard("tools", lambda: check_tools(rep))
    rep.guard("code", lambda: check_code(rep, args.expect_commit))
    rep.guard("corpus", lambda: check_corpus(rep))
    cmn = None

    def _cmn():
        nonlocal cmn
        cmn = check_cmn(rep)

    rep.guard("CMN", _cmn)
    if not args.skip_data:
        rep.guard("data", lambda: check_data(rep, cmn))
    rep.guard("resources", lambda: check_resources(rep))
    out = paths.proj("reports", Path(args.out).name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
                               "seconds": round(time.time() - t0, 1), "n_fail": len(rep.failed),
                               "items": rep.items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(rep.failed)} FAIL, {sum(i['status'] == 'WARN' for i in rep.items)} WARN -> {out}")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
