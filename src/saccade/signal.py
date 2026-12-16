"""The cheap pass: one walk over all frames, with arithmetic only. No model, no meaning.

Each frame shrinks to 64x36 gray. Each pair of neighbours gives how much changed on average and how
much changed in each of 16 x 9 blocks, so that a small change is not averaged away.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np

W, H = 64, 36
BLOCK = 4  # block side in small-frame pixels
ROWS, COLS = H // BLOCK, W // BLOCK


@dataclass
class Pass:
    """Row i of every array compares frame i with frame i + 1."""

    fps: float
    frames: int
    mean: np.ndarray
    blocks: np.ndarray  # shape (pairs, ROWS * COLS)
    histogram: np.ndarray  # L1 distance of brightness histograms: moved content barely shifts it, replaced does
    histograms: np.ndarray  # shape (frames, 32): each frame's own, to compare across a gap
    thumbs: np.ndarray  # shape (frames, ROWS * COLS): mean brightness per block, the picture itself, coarsely


def block_centre(index: int) -> tuple[float, float]:
    """(x, y) of a block's centre, as fractions of the frame."""
    y, x = divmod(int(index), COLS)
    return (x + 0.5) / COLS, (y + 0.5) / ROWS


Region = tuple[float, float, float, float]


def crop(roi: Region | None) -> str:
    """Fractions in display coordinates, after FFmpeg's automatic rotation."""
    if roi is None:
        return ""
    x, y, w, h = roi
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
            and x + w <= 1 and y + h <= 1):
        raise ValueError("Область должна помещаться в кадр. Используй доли ширины и высоты от 0 до 1.")
    return f"crop=iw*{w:.10f}:ih*{h:.10f}:iw*{x:.10f}:ih*{y:.10f}:exact=1,"


def probe_fps(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
         "-of", "json", path], capture_output=True, text=True, check=True).stdout
    num, _, den = json.loads(out)["streams"][0]["avg_frame_rate"].partition("/")
    if float(num) <= 0 or float(den or 1) <= 0:
        raise ValueError("Не удалось определить частоту кадров.")
    return float(num) / float(den or 1)


def walk(path: str, roi: Region | None = None) -> Pass:
    # phone videos have variable frame rate and make ffmpeg complain about timestamps on every few frames;
    # the frames are all there, so the complaints go to a file and are shown only if ffmpeg fails
    region = crop(roi)
    log = tempfile.TemporaryFile()
    process = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
         "-vf", f"{region}scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=log)
    mean, blocks, histogram, histograms, thumbs = [], [], [], [], []
    previous = previous_counts = None
    size = W * H
    frames = 0
    while True:
        raw = process.stdout.read(size)
        if len(raw) < size:
            break
        pixels = np.frombuffer(raw, dtype=np.uint8)
        frame = pixels.reshape(H, W).astype(np.int16)
        counts = np.bincount(pixels >> 3, minlength=32) / size
        histograms.append(counts.astype(np.float32))
        thumbs.append(frame.reshape(ROWS, BLOCK, COLS, BLOCK).mean(axis=(1, 3)).ravel().astype(np.float32))
        frames += 1
        if previous is not None:
            change = np.abs(frame - previous)
            mean.append(float(change.mean()))
            blocks.append(change.reshape(ROWS, BLOCK, COLS, BLOCK).mean(axis=(1, 3)).ravel().astype(np.float32))
            histogram.append(float(np.abs(counts - previous_counts).sum()))
        previous, previous_counts = frame, counts
    process.stdout.close()
    failed = process.wait() != 0
    log.seek(0)
    tail = log.read()[-2000:].decode("utf-8", "replace")
    log.close()
    if failed:
        raise RuntimeError(f"ffmpeg could not read {path}: {tail}")
    if frames < 2:
        raise ValueError(f"{path} has fewer than two frames")
    return Pass(probe_fps(path), frames, np.array(mean), np.array(blocks), np.array(histogram), np.array(histograms),
                np.array(thumbs))
