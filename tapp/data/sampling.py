"""Frame sampling rules (official dataset.py L78-87; R6.1 / R6.2) and per-episode RNG.

All frame ids are 1-based (``img_{:05d}.jpg`` starts at 1).
"""
from __future__ import annotations

import math

import numpy as np

# stream ids for the per-episode generator (plan §4.8: derived from (seed, episode_idx) only)
STREAM_EPISODE = 0   # episode composition (classes / videos) - used by make_episodes
STREAM_FRAMES = 1    # random segment offsets
STREAM_CROPS = 2     # random crops


def episode_rng(seed: int, episode_idx: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(episode_idx), int(stream)]))


def test_frame_ids(num_frames: int, T: int) -> list[int]:
    """Official test rule: middle of each of T equal segments."""
    tick = num_frames / float(T)
    return [int(tick / 2.0 + tick * x) + 1 for x in range(T)]


def train_frame_ids(num_frames: int, T: int, rng: np.random.Generator) -> list[int]:
    """Official training rule: random offset inside each of T segments (if num_frames > T)."""
    if num_frames > T:
        avg = num_frames // T
        base = np.multiply(list(range(T)), avg)
        ids = base + rng.integers(0, avg, size=T)
        return [int(i) + 1 for i in ids]
    return test_frame_ids(num_frames, T)


def speed_frame_ids(num_frames: int, T: int, p: float) -> list[int]:
    """R6.1 local speed change: u_x = (x+0.5)/T, g(u) = u^p, frame = floor(g(u_x) N) + 1, clamped.

    For p = 1 the official expression is used verbatim so the ids equal the test rule bit for bit.
    """
    if p == 1:
        return test_frame_ids(num_frames, T)
    out = []
    for x in range(T):
        u = (x + 0.5) / T
        f = math.floor((u ** p) * num_frames) + 1
        out.append(min(max(f, 1), num_frames))
    return out


TRUNC_MODES = {"first75": ("first", 0.75), "first50": ("first", 0.5),
               "last75": ("last", 0.75), "last50": ("last", 0.5)}


def trunc_frame_ids(num_frames: int, T: int, mode: str) -> list[int]:
    """R6.2 truncation: keep the first / last r of the video and re-sample T frames with the
    official test rule inside the kept interval. N' = max(1, floor(r N))."""
    side, r = TRUNC_MODES[mode]
    keep = max(1, int(math.floor(r * num_frames)))
    offset = 0 if side == "first" else num_frames - keep
    return [offset + f for f in test_frame_ids(keep, T)]


def crop_offsets(rng: np.random.Generator, n: int, resized: int, crop: int) -> list[tuple[int, int]]:
    """RandomCrop parameters (top, left) for n frames; same distribution as torchvision.RandomCrop."""
    hi = resized - crop + 1
    tl = rng.integers(0, hi, size=(n, 2))
    return [(int(a), int(b)) for a, b in tl]
