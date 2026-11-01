"""From the curve to "look here": predict the next value, score the miss, let peaks compete for a budget.

Change is not surprise: a smooth camera pan changes every frame and surprises nobody. Each block of the
frame has its own predictor, so a corner that is usually quiet stands out even while another part of the
frame is busy. The filter works on the logarithm of change, because 0.1 -> 0.5 on a still shot matters
and 5.0 -> 5.4 in motion does not.
"""

from __future__ import annotations

import numpy as np

from .signal import COLS, ROWS

MEAN_FLOOR = 0.05  # gray levels; below this a whole-frame mean is codec noise
BLOCK_FLOOR = 1.0  # a single block is noisier than the whole frame
RELOCK = 4.0  # a miss of this many sigmas means the dynamics changed: forget the old certainty
LEARN = 0.02  # how fast a filter learns its own noise, about 50 frames of memory
Q_LEVEL, Q_SLOPE = 1e-3, 1e-4
R_START, R_MIN = 0.01, 1e-3
WARMUP = 10  # the first misses say nothing: the filter has not learned the video yet
SCALE_FLOOR = 3.0  # sigmas; misses this small are noise whatever the video


class Predictor:
    """One Kalman filter (level + slope) per channel, all stepped together."""

    def __init__(self, first: np.ndarray, floor: float):
        self.floor = floor
        self.level = np.log(np.asarray(first, dtype=float) + floor)
        self.slope = np.zeros_like(self.level)
        self.p00 = np.ones_like(self.level)
        self.p01 = np.zeros_like(self.level)
        self.p11 = np.ones_like(self.level)
        self.r = np.full_like(self.level, R_START)

    def step(self, value: np.ndarray) -> np.ndarray:
        """The signed miss in sigmas. Dividing by the expected spread is what predictive coding calls
        precision: the same jump means less in a place that is always jittery."""
        y = np.log(value + self.floor)
        predicted = self.level + self.slope
        p00 = self.p00 + 2 * self.p01 + self.p11 + Q_LEVEL
        p01 = self.p01 + self.p11
        p11 = self.p11 + Q_SLOPE
        spread = p00 + self.r
        self.predicted, self.spread = predicted, spread
        miss = y - predicted
        z = miss / np.sqrt(spread)
        gain0, gain1 = p00 / spread, p01 / spread
        self.level = predicted + gain0 * miss
        self.slope = self.slope + gain1 * miss
        self.p00, self.p01, self.p11 = p00 - gain0 * p00, p01 - gain0 * p01, p11 - gain1 * p01
        self.r = np.maximum(self.r + LEARN * (np.minimum(miss * miss, 9 * spread) - self.r), R_MIN)
        jump = np.abs(z) > RELOCK
        self.p00[jump], self.p01[jump], self.p11[jump], self.slope[jump] = 1.0, 0.0, 1.0, 0.0
        return z


def surprise(change: np.ndarray, floor: float = MEAN_FLOOR) -> np.ndarray:
    """Signed misses over a series; channels are the columns of a 2-D array."""
    change = np.asarray(change, dtype=float)
    series = change.ndim == 1
    data = change[:, None] if series else change
    predictor = Predictor(data[0], floor)
    z = np.zeros_like(data)
    for i in range(1, len(data)):
        z[i] = predictor.step(data[i])
    z[:WARMUP] = 0.0
    return z[:, 0] if series else z


def _neighbours_before(y: np.ndarray) -> np.ndarray:
    """For each block, the largest log-change among its 8 neighbours on the previous step."""
    t, rows, cols = y.shape
    padded = np.pad(y, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    around = np.full(y.shape, -np.inf)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dy, dx) != (1, 1):
                around = np.maximum(around, padded[:, dy:dy + rows, dx:dx + cols])
    shifted = np.full(y.shape, -np.inf)
    shifted[1:] = around[:-1]
    return shifted


def surprise_map(blocks: np.ndarray, grid: tuple[int, int] = (ROWS, COLS)) -> np.ndarray:
    """Signed misses per block, with lateral prediction: an object moving across the frame is announced
    by the neighbouring block a step earlier, so its arrival here explains the rise and surprises nobody."""
    blocks = np.asarray(blocks, dtype=float)
    t = len(blocks)
    y = np.log(blocks + BLOCK_FLOOR)
    announced = _neighbours_before(y.reshape(t, *grid)).reshape(t, -1)
    predictor = Predictor(blocks[0], BLOCK_FLOOR)
    z = np.zeros_like(blocks)
    for i in range(1, t):
        raw = predictor.step(blocks[i])
        rise_left = y[i] - np.maximum(predictor.predicted, announced[i])
        z[i] = np.where(raw > 0, np.maximum(rise_left, 0.0) / np.sqrt(predictor.spread), raw)
    z[:WARMUP] = 0.0
    return z


def combine(whole: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Two scales on one axis: each in units of its own 99th percentile. Without this the many strong
    local misses drown a weak change of the whole frame. The floor keeps a still video's noise from
    being inflated into an event."""
    return np.maximum(whole / max(float(np.percentile(whole, 99)), SCALE_FLOOR),
                      local / max(float(np.percentile(local, 99)), SCALE_FLOOR))


def score(mean: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    return combine(np.abs(surprise(mean)), np.abs(surprise_map(blocks)).max(axis=1))


def pick(values: np.ndarray, fps: float, k: int, gap: float = 0.5) -> list[int]:
    """Winner takes all, then its neighbourhood is inhibited, k times. Returns indices in time order."""
    distance = max(1, int(round(gap * fps)))
    blocked = np.zeros(len(values), dtype=bool)
    picks: list[int] = []
    for i in np.argsort(values)[::-1]:
        if values[i] <= 0:
            break
        if blocked[i]:
            continue
        picks.append(int(i))
        blocked[max(0, i - distance):i + distance + 1] = True
        if len(picks) == k:
            break
    return sorted(picks)


def kind(change: np.ndarray, i: int) -> str:
    """A glitch goes out and comes back within a few frames; a step stays at the new level."""
    y = np.log(np.asarray(change, dtype=float) + MEAN_FLOOR)
    before, after = y[max(0, i - 5):i], y[i + 1:i + 6]
    if not before.size or not after.size:
        return "step"
    level = float(np.median(before))
    return "spike" if abs(float(np.median(after)) - level) < 0.5 * abs(float(y[i]) - level) else "step"
