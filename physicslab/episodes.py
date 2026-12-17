"""Reproducible synthetic episodes (no external dataset).

Test split: 2 systems x 3 noise levels x 5 parameter/seed settings = 30 episodes.
Dev split:  2 systems x 2 noise levels x 2 settings = 8 pilot episodes with
            parameter values that never occur in the test split.

True parameters are spread over the prior range by stratified sampling in log
space. Every random number comes from a recorded seed.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .systems import NOISE_LEVELS, SYSTEMS, noise_sigma

BASE_SEED = 2026804012          # master seed (fixed before any run; changing it changes every episode)
DEV_SEED = BASE_SEED
TEST_SEED = BASE_SEED + 1

TEST_QUANTILES = (0.10, 0.30, 0.50, 0.70, 0.90)
DEV_QUANTILES = (0.20, 0.80)
DEV_NOISE = ("low", "high")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    split: str
    system: str            # key into SYSTEMS
    noise_level: str       # key into NOISE_LEVELS
    sigma: float           # measurement noise standard deviation
    theta_true: float      # hidden from every method; simulator/evaluator only
    noise_seed: int

    def to_dict(self) -> dict:
        return asdict(self)


def _sample_theta(bounds, quantile, rng, jitter=0.04):
    lo, hi = bounds
    q = float(np.clip(quantile + rng.uniform(-jitter, jitter), 0.02, 0.98))
    return float(math.exp(math.log(lo) + q * (math.log(hi) - math.log(lo))))


def make_episodes(split: str) -> list[Episode]:
    if split == "test":
        rng, quantiles, levels, seed0 = np.random.default_rng(TEST_SEED), TEST_QUANTILES, tuple(NOISE_LEVELS), TEST_SEED
    elif split == "dev":
        rng, quantiles, levels, seed0 = np.random.default_rng(DEV_SEED), DEV_QUANTILES, DEV_NOISE, DEV_SEED
    else:
        raise ValueError(f"unknown split {split!r}")

    episodes = []
    for sys_key, system in SYSTEMS.items():
        for level in levels:
            for j, q in enumerate(quantiles):
                idx = len(episodes)
                episodes.append(Episode(
                    episode_id=f"{split}-{sys_key}-{level}-{j}",
                    split=split,
                    system=sys_key,
                    noise_level=level,
                    sigma=noise_sigma(system, level),
                    theta_true=round(_sample_theta(system.param_bounds, q, rng), 6),
                    noise_seed=seed0 * 100 + idx,
                ))
    return episodes


def save_episodes(episodes: list[Episode], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([e.to_dict() for e in episodes], indent=2))


def load_episodes(path: str | Path) -> list[Episode]:
    return [Episode(**d) for d in json.loads(Path(path).read_text())]


def episode_file(split: str, data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / f"episodes_{split}.json"


def get_episodes(split: str, data_dir: str | Path = "data") -> list[Episode]:
    """Load the frozen episode file; create it on first use."""
    path = episode_file(split, data_dir)
    if path.exists():
        return load_episodes(path)
    episodes = make_episodes(split)
    save_episodes(episodes, path)
    return episodes


def all_episodes(data_dir: str | Path = "data") -> dict[str, Episode]:
    return {e.episode_id: e for split in ("dev", "test") for e in get_episodes(split, data_dir)}
