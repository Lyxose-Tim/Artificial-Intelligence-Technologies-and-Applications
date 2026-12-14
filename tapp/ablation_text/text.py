"""Text-only checks. One observation per class, no episode or video inputs."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import torch

from tapp.ablations.common import arrays, checked, require, save
from tapp.ablations.statistics import paired
from tapp.fileio import sha256_file
from tapp.models.text_adapter import clip_encode_text_adapter
from .corpus import KEYS, SPLITS, TEXTS, frozen

PAIRS = [('Ta', 'T0'), ('Td', 'Ta'), ('Td', 'T0')]


def unit(x):
    v = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    require(np.all(np.isfinite(norm) & (norm > 0)), 'Invalid text embedding')
    return v / norm


def stage_cosines(features):
    f = unit(features)
    require(f.shape[-2] == 3, f.shape)
    c = np.clip(f @ f.swapaxes(-1, -2), -1, 1)
    return c[..., [0, 0, 1], [1, 2, 2]]


def metrics(features):
    """Compute centres within one split only. Each row represents a class."""
    f = unit(features)
    require(f.ndim == 3 and f.shape[1] == 3 and len(f) > 1, f.shape)
    cos = stage_cosines(features)
    centres = unit(f.mean(1))
    distances = np.clip(1 - centres @ centres.T, 0, 2)
    np.fill_diagonal(distances, 0)
    return dict(D_text=1 - cos.mean(1), adjacent=1 - cos[:, [0, 2]].mean(1),
                minimum=1 - cos.max(1), cos12=cos[:, 0], cos13=cos[:, 1], cos23=cos[:, 2],
                between_centres=distances.sum(1) / (len(f) - 1))


def class_stats(embeddings):
    out = {}
    for split, sl in SPLITS.items():
        cols = {}
        for name in TEXTS:
            for metric, values in metrics(embeddings[name][sl]).items():
                cols[name + '/' + metric] = values
        for right, left in PAIRS:
            for key in list(cols):
                if key.startswith(left + '/'):
                    metric = key.split('/')[1]
                    cols[f'{right}-{left}/{metric}'] = cols[right + '/' + metric] - cols[key]
        out[split] = dict(n=len(KEYS[sl]), keys=KEYS[sl], paired=paired(cols),
                          by_class={k: a.tolist() for k, a in cols.items()})
    return out


@torch.no_grad()
def encode_group(model, prompts, device):
    return np.stack([model(tokens.to(device)).cpu().numpy() for tokens in prompts])


def encode_prompts(model, prompts, device, workers):
    """Preserve the three-sentence O-MSA group, never batch across class boundaries."""
    require(1 <= workers <= len(prompts) and (workers == 1 or str(device) == 'cpu'), workers)
    if workers == 1:
        return encode_group(model, prompts, device)
    # Each encoder owns its attention masks. Reassemble contiguous blocks in key order.
    parts = np.array_split(np.arange(len(prompts)), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(encode_group, deepcopy(model), [prompts[i] for i in block], device)
                 for block in parts]
        return np.concatenate([task.result() for task in tasks])


@torch.no_grad()
def measure(weights, runs, out, device='cpu', workers=1):
    """Both encoders use the official CLIP stack and FP16 path. Depth zero skips every adapter."""
    import clip

    corpora = frozen()
    path = checked(weights, 'weights/ViT-B-16.pt')
    sources = {'CLIP': None}
    for seed in (916, 2026):
        rid = f'B2_ssv2_s{seed}'
        sources[rid] = checked(runs, f'runs/{rid}/best_trainable.pt')
    report = dict(encoder_dtype='float16', metric_dtype='float64', device=str(device), workers=workers,
                  clip=sha256_file(path), torch=torch.__version__, unit='class',
                  hashes={k: c.sha256 for k, c in corpora.items()}, results={})
    for name, pt in sources.items():
        model = clip_encode_text_adapter(path, 2 if pt else 0)
        if pt:
            sd = torch.load(pt, map_location='cpu')
            params = {k[5:]: v for k, v in sd.items() if k.startswith('text.')}
            require(set(params) == {k for k, v in model.named_parameters() if v.requires_grad},
                    'Unexpected text checkpoint')
            model.load_state_dict(params, strict=False)
        model.to(device).eval().requires_grad_(False)
        prompts = [clip.tokenize(c.prompts(k), truncate=False) for c in corpora.values() for k in KEYS]
        features = encode_prompts(model, prompts, device, workers)
        feats = dict(zip(TEXTS, np.split(features, len(TEXTS))))
        arrays(out / (name + '.npz'), **feats)
        result = class_stats(feats)
        result['checkpoint'] = sha256_file(pt) if pt else None
        report['results'][name] = result
        for split in SPLITS:
            print(name, split, result[split]['paired']['Td-Ta/D_text'], flush=True)
        del model
    save(out / 'text.json', report)
