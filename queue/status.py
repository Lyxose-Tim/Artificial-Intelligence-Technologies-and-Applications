"""Queue status (plan §9.9 step 4).

    python queue/status.py --brief     # RUNNING / DONE / FAILED / FLAGS, disk + /dev/shm, ETA per GPU
    python queue/status.py             # every job with unmet requirements
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import jobqueue as Q  # noqa: E402
from tapp import paths  # noqa: E402
from tapp.fileio import read_json  # noqa: E402
from tapp.runio import read_failure, read_flags  # noqa: E402


def gb(n):
    return f"{n / 2**30:.1f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", action="store_true")
    args = ap.parse_args()
    jobs = Q.load_jobs()
    st = {j: Q.job_status(j) for j in jobs}
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "|", dict(Counter(st.values())))
    eta_gpu: dict = {}
    for jid in sorted(jobs, key=lambda j: (jobs[j].get("priority", 9), jobs[j]["_order"])):
        s = st[jid]
        rd = paths.run_dir(jid)
        flags = read_flags(rd)
        extra = ""
        if s == "RUNNING":
            w = read_json(rd / "worker.json") if (rd / "worker.json").exists() else {}
            t = read_json(rd / "timing.json") if (rd / "timing.json").exists() else {}
            eta = t.get("eta_seconds")
            extra = f"gpu={w.get('gpu')} done={t.get('episodes_done')} eta={eta and round(eta / 3600, 2)}h"
            if eta:
                eta_gpu[w.get("gpu")] = max(eta_gpu.get(w.get("gpu"), 0), eta)
        elif s == "FAILED":
            f = read_failure(rd)
            extra = f"failure={f and f['kind']}"
        elif s == "QUEUED" and not args.brief:
            um = Q.unmet(jobs[jid])
            extra = f"waiting on {um}" if um else "runnable"
        if args.brief and s in ("QUEUED", "DONE") and not flags:
            continue
        print(f"  {s:<12} p{jobs[jid].get('priority')} {jid:<42} {extra} {'FLAGS=' + str(flags) if flags else ''}")
    for path in (paths.proj_root(), Path("/dev/shm")):
        if path.exists():
            u = shutil.disk_usage(path)
            print(f"disk {path}: free {gb(u.free)} / {gb(u.total)}")
    for g, e in sorted(eta_gpu.items(), key=lambda x: str(x[0])):
        print(f"gpu {g}: current job ends in ~{e / 3600:.2f} h")


if __name__ == "__main__":
    main()
