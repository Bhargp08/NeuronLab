"""Spike-train measures used to classify firing patterns."""

from __future__ import annotations

from typing import List

import numpy as np


def isis(spike_times) -> np.ndarray:
    """Interspike intervals (empty for fewer than two spikes)."""
    return np.diff(np.asarray(spike_times, dtype=np.float64))


def isi_clusters(intervals, gap_ratio: float = 5.0) -> List[np.ndarray]:
    """Group interspike intervals into clusters of similar length.

    The intervals are sorted and a new cluster starts wherever an interval is more than
    ``gap_ratio`` times its predecessor. Tonic firing gives one cluster; a burst pattern gives
    one cluster of short within-burst intervals and one of long between-burst intervals.
    """
    if not gap_ratio > 1.0:
        raise ValueError("gap_ratio must be > 1")
    x = np.sort(np.asarray(intervals, dtype=np.float64))
    if x.size == 0:
        return []
    if np.any(x <= 0.0):
        raise ValueError("intervals must be positive")
    cuts = np.nonzero(x[1:] > gap_ratio * x[:-1])[0] + 1
    return [c for c in np.split(x, cuts)]


def amplitude(trace, tail_fraction: float = 0.5) -> float:
    """Peak-to-peak range of the last ``tail_fraction`` of ``trace`` (0 for a settled trace)."""
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")
    x = np.asarray(trace, dtype=np.float64)
    tail = x[int(np.floor(x.size * (1.0 - tail_fraction))):]
    return float(tail.max() - tail.min())
