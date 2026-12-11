"""Select the 10,000 CMN SSv2-Small videos from the official SSv2 download (plan §5.2; env doc §4).

Pure Python, runs on Windows (no cat / tar). The official package is a .tar.gz split into parts
(``20bn-something-something-v2-00``, ``-01``; each part may also be wrapped in a zip). Parts are
concatenated in name order into one stream and read with ``tarfile`` in streaming mode; only the
webm files listed in CMN ``smsm-100/{train,val,test}.list`` are written.

    python tools/select_ssv2_subset.py --parts <dir with 20bn-something-something-v2-??> \
        --cmn <CMN repo>/smsm-100 --out ssv2_cmn_10k

Output: <out>/<video_id>.webm (flat), <out>/selection_report.json (counts per split, missing ids,
sha256 of the CMN lists). Exit code 1 unless exactly 10,000 videos are present. Re-running skips
files already written with the right size.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXPECTED = {"train": 6400, "val": 1200, "test": 2400}


class ConcatStream(io.RawIOBase):
    """Sequential read over several files (zip-wrapped parts are unwrapped)."""

    def __init__(self, parts: list[Path]):
        self.parts = list(parts)
        self.cur = None
        self.zf = None
        self.total = 0
        self.t0 = time.time()

    def readable(self):
        return True

    def _next(self) -> bool:
        if self.cur is not None:
            self.cur.close()
        if self.zf is not None:
            self.zf.close()
            self.zf = None
        if not self.parts:
            self.cur = None
            return False
        p = self.parts.pop(0)
        print(f"[part] {p.name}", flush=True)
        if zipfile.is_zipfile(p):
            self.zf = zipfile.ZipFile(p)
            members = [i for i in self.zf.infolist() if not i.is_dir()]
            if len(members) != 1:
                raise ValueError(f"{p}: expected one member, got {[m.filename for m in members]}")
            self.cur = self.zf.open(members[0])
        else:
            self.cur = open(p, "rb")
        return True

    def readinto(self, b):
        while True:
            if self.cur is None and not self._next():
                return 0
            n = self.cur.readinto(b)
            if n:
                self.total += n
                return n
            if not self._next():
                return 0


def read_cmn(cmn_dir: Path) -> dict[str, list[tuple[str, str]]]:
    out = {}
    for split in ("train", "val", "test"):
        rows = []
        for line in (cmn_dir / f"{split}.list").read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls, vid = line.strip().rsplit("/", 1)
                rows.append((cls, vid))
        out[split] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", "--zips", dest="parts", required=True,
                    help="directory with the split parts, or a comma-separated list of files")
    ap.add_argument("--cmn", required=True, help="CMN smsm-100 directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pdir = Path(args.parts)
    if pdir.is_dir():
        parts = sorted(p for p in pdir.iterdir() if p.name.startswith("20bn-something-something-v2-"))
    else:
        parts = [Path(x) for x in args.parts.split(",")]
    if not parts:
        sys.exit("no parts found")
    cmn = read_cmn(Path(args.cmn))
    for s, n in EXPECTED.items():
        if len(cmn[s]) != n:
            sys.exit(f"CMN {s}.list has {len(cmn[s])} lines, expected {n}")
    wanted = {vid for rows in cmn.values() for _, vid in rows}
    assert len(wanted) == 10000, len(wanted)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    found = {p.stem for p in out.glob("*.webm")}
    todo = wanted - found
    print(f"{len(found & wanted)} already present, {len(todo)} to extract from {[p.name for p in parts]}")
    if todo:
        stream = io.BufferedReader(ConcatStream(parts), buffer_size=1 << 22)
        with tarfile.open(fileobj=stream, mode="r|gz") as tf:
            n_seen = 0
            for m in tf:
                if not m.isfile():
                    continue
                n_seen += 1
                vid = Path(m.name).stem
                if vid in todo:
                    data = tf.extractfile(m).read()
                    tmp = out / f".{vid}.webm.tmp"
                    tmp.write_bytes(data)
                    tmp.replace(out / f"{vid}.webm")
                    todo.discard(vid)
                    if len(todo) % 500 == 0:
                        print(f"  seen {n_seen}, remaining {len(todo)}", flush=True)
                    if not todo:
                        break
    present = {p.stem for p in out.glob("*.webm")} & wanted
    missing = sorted(wanted - present, key=int)
    rep = {"present": len(present), "expected": 10000, "missing": missing,
           "per_split": {s: sum(1 for _, v in rows if v in present) for s, rows in cmn.items()},
           "cmn_sha256": {s: hashlib.sha256((Path(args.cmn) / f"{s}.list").read_bytes()).hexdigest() for s in cmn},
           "parts": [p.name for p in parts]}
    (out / "selection_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "missing"}, indent=1), f"missing={len(missing)}")
    sys.exit(0 if len(present) == 10000 else 1)


if __name__ == "__main__":
    main()
