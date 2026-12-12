"""Data preparation: unpack HMDB51, extract frames, annotations, frame-count audit (plan §5.1-5.2).

Layout under $PROJ/data/<hmdb51|ssv2_small>/ : raw/, frames/<video>/img_00001.jpg, annotations/, audit/.

    # HMDB51: class rars (outer hmdb51_org.rar already opened, or pass it with --outer)
    python tools/prepare_data.py --dataset hmdb51 --unpack --rar-dir $RAW/outer
    python tools/prepare_data.py --dataset hmdb51 --check-list          # 6,766 listed videos present
    # frames: full frame rate, no resizing, jpg (OpenCV decode as Task-Adapter tools/extract_frames.py)
    python tools/prepare_data.py --dataset hmdb51 --extract --jobs 16
    python tools/prepare_data.py --dataset ssv2 --extract --videos $PROJ/data/ssv2_small/raw/ssv2_cmn_10k
    python tools/prepare_data.py --dataset hmdb51 --annotate
    python tools/prepare_data.py --dataset hmdb51 --audit              # ffprobe vs decoded vs list
    # trial run on a few videos (local frame extraction option, env doc §4)
    python tools/prepare_data.py --dataset hmdb51 --extract --limit 5 --dry-check --out <tmp dir>

The audit never rewrites the official lists. It compares, per video, the decoded jpg count (used for
training), the listed count (HMDB51 official lists) and ffprobe's decoded frame count (-count_frames);
disagreements are reported in audit/data_audit.json ("anomalies"). The user decides: --draft-decisions
writes audit/decisions.proposed.yaml (every anomaly "keep"), which the user reviews and saves as
audit/decisions.yaml; make_episodes.py refuses to run unless it covers every anomaly.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import SPLIT_LABELS, canonical_dataset, smsm_c  # noqa: E402
from tapp.fileio import read_json, write_json  # noqa: E402

OFFICIAL = paths.CODE_ROOT / "third_party" / "task_adapter_pp_official"
VIDEO_EXTS = (".avi", ".webm", ".mp4", ".mkv")


# ------------------------------------------------------------------ lists
def hmdb_official_lists() -> dict[str, list[tuple[str, int, int]]]:
    out = {}
    for split in ("train", "val", "test"):
        rows = []
        for line in (OFFICIAL / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                p, n, lab = line.strip().rsplit(" ", 2)
                rows.append((p.rsplit("/", 1)[-1], int(n), int(lab)))
        out[split] = rows
    return out


def cmn_lists(cmn_dir: Path) -> dict[str, list[tuple[str, int]]]:
    out = {}
    for split in ("train", "val", "test"):
        rows = []
        for line in (cmn_dir / f"{split}.list").read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls, vid = line.strip().rsplit("/", 1)
                rows.append((vid, smsm_c.index(cls.lower())))
        out[split] = rows
    return out


def default_cmn_dir() -> Path:
    env = os.environ.get("TAPP_CMN_DIR")
    if env:
        return Path(env)
    for c in (paths.proj("repos", "CMN", "smsm-100"), paths.CODE_ROOT.parent / "repos" / "CMN" / "smsm-100"):
        if c.exists():
            return c
    raise FileNotFoundError("CMN smsm-100 not found; pass --cmn or set TAPP_CMN_DIR")


def split_videos(ds: str, cmn_dir=None) -> dict[str, list[tuple[str, int]]]:
    if ds == "hmdb51":
        return {s: [(n, lab) for n, _, lab in rows] for s, rows in hmdb_official_lists().items()}
    return cmn_lists(Path(cmn_dir) if cmn_dir else default_cmn_dir())


# ------------------------------------------------------------------ unpack (HMDB51)
def rar_tool() -> list[str]:
    for t in ("bsdtar", "unrar"):
        if shutil.which(t):
            return [t]
    if os.name == "nt" and shutil.which("tar"):  # Windows tar.exe is bsdtar (libarchive)
        return ["tar"]
    raise SystemExit("no RAR tool (bsdtar from libarchive-tools, or unrar)")


def extract_rar(tool: str, rar: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [tool, "x", "-o+", str(rar), str(dest) + os.sep] if tool == "unrar" else [tool, "-xf", str(rar), "-C", str(dest)]
    subprocess.run(cmd, check=True)


def cmd_unpack(args, droot: Path):
    tool = rar_tool()[0]
    raw = droot / "raw"
    if args.outer:
        extract_rar(tool, Path(args.outer), raw / "outer")
        rar_dir = raw / "outer"
    else:
        rar_dir = Path(args.rar_dir)
    rars = sorted(rar_dir.glob("*.rar"))
    print(f"{len(rars)} class archives in {rar_dir} (tool: {tool})")
    for r in rars:  # only the class archives of rar_dir: the outer archive is never re-extracted
        extract_rar(tool, r, raw / "videos")
    n = sum(1 for _ in (raw / "videos").rglob("*.avi"))
    print(f"{n} .avi files under {raw / 'videos'} (official description: 6,849 clips)")


def raw_video_dir(args, droot: Path, ds: str) -> Path:
    return Path(args.videos) if args.videos else droot / "raw" / ("videos" if ds == "hmdb51" else "ssv2_cmn_10k")


def video_index(vdir: Path) -> dict[str, Path]:
    return {p.stem: p for p in vdir.rglob("*") if p.suffix.lower() in VIDEO_EXTS}


def cmd_check_list(args, droot: Path, ds: str):
    vids = video_index(raw_video_dir(args, droot, ds))
    lists = split_videos(ds, args.cmn)
    total = sum(len(v) for v in lists.values())
    missing = [n for rows in lists.values() for n, _ in rows if n not in vids]
    print(f"listed {total}, present {total - len(missing)}, missing {len(missing)}")
    for m in missing[:20]:
        print("  missing:", m)
    write_json(droot / "audit" / "check_list.json", {"listed": total, "missing": missing})
    sys.exit(0 if not missing else 1)


# ------------------------------------------------------------------ frames
def decode_video(video: str, out_dir: str, ext: str = "jpg") -> dict:
    """Decode every frame with OpenCV and write img_{:05d}.jpg (as tools/extract_frames.py)."""
    import cv2

    cv2.setNumThreads(1)  # one decoder thread per worker process (--jobs processes in parallel)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return {"video": video, "status": "open_failed", "decoded": 0}
    tmp = Path(out_dir + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n = 0
    ok = True
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        if not cv2.imwrite(str(tmp / f"img_{n:05d}.{ext}"), frame):
            ok = False
            break
    cap.release()
    if n == 0 or not ok:
        shutil.rmtree(tmp, ignore_errors=True)
        return {"video": video, "status": "decode_failed" if n == 0 else "save_failed", "decoded": n}
    final = Path(out_dir)
    if final.exists():
        shutil.rmtree(final)
    tmp.replace(final)
    return {"video": video, "status": "ok", "decoded": n}


def cmd_extract(args, droot: Path, ds: str):
    vdir = raw_video_dir(args, droot, ds)
    out = Path(args.out) if args.out else droot / "frames"
    status_dir = (Path(args.out) if args.out else droot) / ("_status" if args.out else "audit/decode")
    vids = video_index(vdir)
    wanted = [n for rows in split_videos(ds, args.cmn).values() for n, _ in rows]
    todo = [n for n in wanted if n in vids]
    if args.limit:
        todo = todo[: args.limit]
    todo = [n for n in todo if not ((status_dir / f"{n}.json").exists()
                                    and read_json(status_dir / f"{n}.json").get("status") == "ok")]
    print(f"{len(todo)} videos to decode from {vdir} -> {out}")
    status_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(decode_video, str(vids[n]), str(out / n)): n for n in todo}
        for k, f in enumerate(as_completed(futs), 1):
            n = futs[f]
            r = f.result()
            write_json(status_dir / f"{n}.json", r)
            if r["status"] != "ok":
                print("  FAIL", n, r["status"])
            if k % 500 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    if args.dry_check:
        for n in todo[:5]:
            files = sorted((out / n).glob("*.jpg"))
            print(f"{n}: {len(files)} frames, first={files[0].name if files else None}, "
                  f"ffprobe={ffprobe_count(vids[n])}")


# ------------------------------------------------------------------ annotations and audit
def decoded_count(frames_dir: Path) -> int:
    return sum(1 for _ in frames_dir.glob("img_*.jpg")) if frames_dir.exists() else 0


def ffprobe_count(video: Path):
    """Decoded frame count (``-count_frames`` / ``nb_read_frames``), not the packet count: AVI files carry
    one more packet than frames, so packet counts flag every HMDB51 video."""
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        return None


def cmd_annotate(args, droot: Path, ds: str):
    frames = droot / "frames"
    lists = split_videos(ds, args.cmn)
    ann = droot / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    for split, rows in lists.items():
        lo, hi = SPLIT_LABELS[ds][split]
        lines, absent = [], []
        for name, lab in rows:
            assert lo <= lab <= hi, (split, name, lab)
            n = decoded_count(frames / name)
            if n == 0:
                absent.append(name)
                continue
            lines.append(f"{name} {n} {lab}")
        (ann / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{split}: {len(lines)} videos written, {len(absent)} without frames")
        if absent:
            write_json(droot / "audit" / f"no_frames_{split}.json", absent)


def classify(decoded: int, listed, ffprobe_frames) -> list[str]:
    """Anomaly kinds of one video (empty = consistent). Training uses the decoded count."""
    if decoded == 0:
        return ["no_frames"]
    kinds = []
    if listed is not None and listed != decoded:
        kinds.append("listed_zero" if listed == 0 else "listed_mismatch")
    if ffprobe_frames is not None and ffprobe_frames != decoded:
        kinds.append("ffprobe_frames_mismatch")
    return kinds


def cmd_draft_decisions(args, droot: Path, ds: str):
    """Write audit/decisions.proposed.yaml (every anomaly: keep, decoded count) for the user to review."""
    import yaml

    rep = read_json(droot / "audit" / "data_audit.json")
    vids = {a["video"]: {"decision": "keep", "anomaly": a["anomaly"], "split": a["split"], "listed": a["listed"],
                         "decoded": a["decoded"], "ffprobe_frames": a["ffprobe_frames"]} for a in rep["anomalies"]}
    doc = {"dataset": ds, "decided_by": "<name>", "date": "<YYYY-MM-DD>",
           "policy": "keep every listed video; sample from the decoded (OpenCV) frame count in annotations/*.txt; "
                     "official lists unchanged",
           "audit_anomalies": rep["n_anomalies"], "videos": vids}
    out = droot / "audit" / "decisions.proposed.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8")
    print(f"{len(vids)} anomalies -> {out}  (review, fill decided_by / date, save as decisions.yaml)")


def cmd_audit(args, droot: Path, ds: str):
    from concurrent.futures import ThreadPoolExecutor

    vdir = raw_video_dir(args, droot, ds)
    vids = video_index(vdir) if vdir.exists() else {}
    listed = {}
    if ds == "hmdb51":
        listed = {n: c for rows in hmdb_official_lists().values() for n, c, _ in rows}
    rows_all = [(split, name) for split, rows in split_videos(ds, args.cmn).items() for name, _ in rows]
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:  # ffprobe subprocesses run in parallel
        ffs = list(ex.map(lambda r: ffprobe_count(vids[r[1]]) if r[1] in vids else None, rows_all))
    items, anomalies = [], []
    for (split, name), ff in zip(rows_all, ffs):
        dec = decoded_count(droot / "frames" / name)
        lst = listed.get(name)
        rec = {"video": name, "split": split, "ffprobe_frames": ff, "decoded": dec, "listed": lst}
        kinds = classify(dec, lst, ff)
        if kinds:
            rec["anomaly"] = kinds
            anomalies.append(rec)
        items.append(rec)
    by_kind: dict = {}
    for a in anomalies:
        for k in a["anomaly"]:
            by_kind[k] = by_kind.get(k, 0) + 1
    rep = {"dataset": ds, "n_videos": len(items), "n_anomalies": len(anomalies), "anomalies_by_kind": by_kind,
           "ffprobe_available": bool(shutil.which("ffprobe")), "ffprobe_method": "count_frames (nb_read_frames)",
           "frame_counts_used": "decoded (OpenCV jpg files; annotations/*.txt)",
           "anomalies": anomalies, "items": items,
           "note": "lists are never rewritten automatically; the user records decisions in audit/decisions.yaml"}
    write_json(droot / "audit" / "data_audit.json", rep)
    print(f"audit: {len(items)} videos, {len(anomalies)} anomalies {by_kind} -> {droot / 'audit' / 'data_audit.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default=None, help="default $PROJ/data/<hmdb51|ssv2_small>")
    ap.add_argument("--unpack", action="store_true")
    ap.add_argument("--outer", default=None, help="hmdb51_org.rar (outer archive)")
    ap.add_argument("--rar-dir", default=None, help="directory of the 51 class rars")
    ap.add_argument("--check-list", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--annotate", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--draft-decisions", action="store_true", help="audit/decisions.proposed.yaml from the audit")
    ap.add_argument("--videos", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cmn", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-check", action="store_true")
    args = ap.parse_args()
    ds = canonical_dataset(args.dataset)
    droot = Path(args.data_root) if args.data_root else paths.data_dir(ds)
    if args.unpack:
        cmd_unpack(args, droot)
    if args.check_list:
        cmd_check_list(args, droot, ds)
    if args.extract:
        cmd_extract(args, droot, ds)
    if args.annotate:
        cmd_annotate(args, droot, ds)
    if args.audit:
        cmd_audit(args, droot, ds)
    if args.draft_decisions:
        cmd_draft_decisions(args, droot, ds)


if __name__ == "__main__":
    main()
