"""Other answers to "what is usual here?", to measure the Kalman filter against. A peak is the signal minus
its baseline: it is the baseline that gets smoothed, never the signal, or the short events would vanish.

Fixed-gain observers look only at the past. The median looks both ways, because a video on disk has a future.
"""

from __future__ import annotations

import numpy as np

from .attention import LEARN, MEAN_FLOOR, RELOCK

SPREAD_FLOOR = 0.05  # log units; a channel flatter than this is not allowed to shout


def _observer(change: np.ndarray, alpha: float, beta: float, floor: float) -> np.ndarray:
    """Fixed gains, which makes this a Luenberger observer (an alpha-beta filter); with beta = 0 it is an
    exponential moving average. The spread is a moving average of squared misses, as in the Kalman filter."""
    y = np.log(np.asarray(change, dtype=float) + floor)
    level, slope, spread = float(y[0]), 0.0, 0.01
    z = np.zeros_like(y)
    for i in range(1, len(y)):
        predicted = level + slope
        miss = float(y[i]) - predicted
        z[i] = miss / np.sqrt(spread)
        if abs(z[i]) > RELOCK:
            level, slope = float(y[i]), 0.0
        else:
            level = predicted + alpha * miss
            slope = slope + beta * miss
        spread = max(spread + LEARN * (min(miss * miss, 9 * spread) - spread), 1e-3)
    z[:10] = 0.0
    return z


def alpha_beta(change: np.ndarray, floor: float = MEAN_FLOOR) -> np.ndarray:
    return _observer(change, 0.1, 0.005, floor)


def ema(change: np.ndarray, floor: float = MEAN_FLOOR) -> np.ndarray:
    return _observer(change, 0.05, 0.0, floor)


def _median_at(y: np.ndarray, width: int, start: int) -> np.ndarray:
    """Median of y[i + start .. i + start + width - 1] for every i, repeating the ends."""
    pad = width + abs(start)
    padded = np.pad(y, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows[pad + start:pad + start + len(y)], axis=1)


def median_score(change: np.ndarray, fps: float, floor: float = MEAN_FLOOR) -> np.ndarray:
    """How strange a step is against both what came before and what comes after.

    A centred median ignores a short burst but keeps an edge, so it sees bursts and is blind to steps. A step is
    therefore measured apart: the median after against the median before, and it must also happen on this very
    frame, or a whole half-second around it would claim to be the moment.
    """
    y = np.log(np.asarray(change, dtype=np.float32) + floor)
    half = max(2, int(round(0.5 * fps)))
    around = _median_at(y, 2 * half + 1, -half)
    burst = y - around
    wide = max(half + 1, int(round(2 * fps)))
    scale = np.maximum(1.4826 * _median_at(np.abs(burst), 2 * wide + 1, -wide), SPREAD_FLOOR)
    level_change = np.abs(_median_at(y, half, 0) - _median_at(y, half, -half))
    jump = np.abs(np.r_[0.0, np.diff(y)])
    return np.maximum(np.abs(burst), np.minimum(level_change, jump)) / scale


def median_map(blocks: np.ndarray, fps: float, floor: float) -> np.ndarray:
    return np.stack([median_score(blocks[:, c], fps, floor) for c in range(blocks.shape[1])], axis=1)


def without_common(blocks: np.ndarray) -> np.ndarray:
    """Each block minus the median over all blocks: what changes everywhere is probably the camera."""
    return np.maximum(blocks - np.median(blocks, axis=1, keepdims=True), 0.0)
