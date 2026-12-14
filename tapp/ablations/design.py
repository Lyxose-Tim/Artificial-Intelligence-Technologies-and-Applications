"""The four new configs are derived from actual resolved training runs, outside the registry."""
from copy import deepcopy
import hashlib

import yaml

from tapp import paths
from tapp.data.episodes import manifest_video_order, read_annotation
from tapp.fileio import read_json, read_yaml, sha256_file
from .common import FORMAL, NEW, checked, require, save


def difference(base, other, prefix=""):
    require(base.keys() == other.keys(), f"Different keys at {prefix}")
    out = {}
    for key, value in base.items():
        name = prefix + key
        if isinstance(value, dict):
            out.update(difference(value, other[key], name + "."))
        elif value != other[key]:
            out[name] = [value, other[key]]
    return out


def derive(template, method):
    cfg = deepcopy(template)
    rid = f"{method}_ssv2_s{cfg['seed']}"
    require(rid in NEW and template["train_episodes"] == 10000, rid)
    cfg.update(run_id=rid, method=method, train_episodes_max=10000, tier="exploratory")
    cfg["ot"].update({"lambda": 0. if method in ("A-O", "A-OM") else template["ot"]["lambda"],
                      "strict_col": method in ("A-M", "A-OM")})
    return cfg


def designs(root):
    from tapp.config import method_spec, resolve_config
    from tapp.registry import formal_config
    require(read_yaml(checked(root, "params/ot_grad.yaml"))["k_grad"] == 50, "K")
    for name in ("params/budget_lock.yaml", "params/ssv2_C.yaml"):
        checked(root, name)
    originals = {}
    for method, seed in (("B2", 916), ("A-M", 916), ("A-O", 916), ("B2", 2026)):
        rid = f"{method}_ssv2_s{seed}"
        cfg = read_yaml(checked(root, f"runs/{rid}/config.resolved.yaml"))
        require(cfg == resolve_config(formal_config(method, "ssv2", seed, "standard")), rid)
        originals[rid] = cfg
    for rid in NEW:
        method, suffix = rid.split("_", 1)
        source = ("A-M_" if rid.endswith("916") else "B2_") + suffix
        template = originals[source]
        cfg = derive(template, method)
        spec = method_spec(cfg)
        yield rid, cfg, dict(source=source, rho=spec.ot.rho, differences={
            key: difference(ref, cfg) for key, ref in originals.items()
            if ref["seed"] == cfg["seed"]})


def prepare(root, out):
    audit = {}
    for rid, cfg, delta in designs(root):
        with (out / (rid + ".yaml")).open("x", encoding="utf8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        audit[rid] = delta
    save(out / "diff.json", audit)


def manifest(root, split):
    name = f"episodes/ssv2/{split}.json"
    if split == "test":  # Only the explicitly enabled closed protocol reaches this branch.
        p = root / name
        require(sha256_file(p) == p.with_suffix(".json.sha256").read_text().split()[0], name)
    else:
        p = checked(root, name)
    m = read_json(p)
    part = "train" if split.startswith("train_s") else split
    size = {"train": 20000, "val": 500, "test": 10000}[part]
    require(m["dataset"] == "ssv2" and m["name"] == split and m["split"] == part
            and m["n_episodes"] == len(m["episodes"]) == size
            and all(ep["i"] == i for i, ep in enumerate(m["episodes"]))
            and [m[k] for k in ("n_way", "n_shot", "n_query", "T")] == [5, 1, 1, 8], name)
    require(m["annotation"] == f"data/ssv2_small/annotations/{part}.txt"
            and sha256_file(root / m["annotation"]) == m["annotation_sha256"], "Annotation mismatch")
    return m


def frame_digest(root, m):
    """Fingerprint every unique sampled validation JPEG, not only its manifest index."""
    rows = read_annotation(root / m["annotation"])
    keys = {(rows[v][0], i) for ep in m["episodes"]
            for v, frames in zip(manifest_video_order(ep), ep["frames"]) for i in frames}
    h = hashlib.sha256()
    for video, fid in sorted(keys):
        rel = f"{video}/img_{fid:05d}.jpg"
        h.update((rel + " " + sha256_file(paths.frames_root("ssv2") / rel) + "\n").encode())
    return h.hexdigest()


def model_inputs(root):
    require(paths.clip_path().resolve() == (root / "weights/ViT-B-16.pt").resolve(), "CLIP path")
    require(paths.frames_root("ssv2").resolve() == (root / "data/ssv2_small/frames").resolve(), "Frame root")
    checked(root, "weights/ViT-B-16.pt")
    text = "corpus/classes_somethingcmn.yml"
    checked(paths.CODE_ROOT, text, {text: FORMAL["code/" + text]})


def history(folder):
    h = read_json(folder / "val_history.json")
    require([x["episode"] for x in h] == [2000, 4000, 6000, 8000, 10000]
            and all(x["n_episodes"] == 500 for x in h), folder)
    return {"best": max(h, key=lambda x: (x["acc_fused"], x["episode"])), "last": h[-1]}
