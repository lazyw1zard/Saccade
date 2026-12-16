"""Budgeted visual review shared by clients. Detection results remain available in moments."""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import signal
from .scan import analyze, frames_at

CELL_W, CELL_H = 320, 180
LABEL = 24
# Luminance differences at 16 x 9, in grey levels, for editorial selection only.
EVENT_RMS = 4
DETAIL_RMS = 2


def selection(seen: signal.Pass, moments: list[dict], uniform: int, times: Sequence[float],
              pairs: bool) -> list[dict]:
    """Keep control frames. Use spare event slots for visually distinct states."""
    count, fps = seen.frames, seen.fps
    chosen = {}
    samples = min(count, uniform)
    for i in range(samples):
        chosen[int((i + .5) * count / samples)] = "sample"
    for t in times:
        if not 0 <= t < count / fps:
            raise ValueError(f"Метка {t} с вне ролика длиной {count / fps:.3f} с.")
        chosen[min(count - 1, round(t * fps))] = "cue"
    if pairs:
        for m in moments:
            n = m["frame"]
            chosen.setdefault(n - 1, "before")
            chosen[n] = m["kind"]
    elif moments:
        # RMS distance in the existing 16 x 9 luminance grid. Keep all raw hits in JSON.
        distance = np.full(count, np.inf)

        def cover(n):
            rms = np.sqrt(np.mean((seen.thumbs - seen.thumbs[n]) ** 2, axis=1))
            np.minimum(distance, rms, out=distance)

        for n in chosen:
            cover(n)
        budget = len(chosen) + len(moments)
        for m in sorted(moments, key=lambda x: -x["surprise"]):
            n = m["frame"]
            if distance[n] >= EVENT_RMS:
                chosen[n] = m["kind"]
                cover(n)
        # Prefer legible instants over the middle of fast transitions.
        motion = np.maximum(np.r_[0, seen.mean], np.r_[seen.mean, 0])
        while len(chosen) < budget and distance.max() >= DETAIL_RMS:
            n = int(np.argmax(np.where(distance >= DETAIL_RMS, distance / (1 + motion), 0)))
            chosen[n] = "detail"
            cover(n)
    return [{"frame": n, "t": round(n / fps, 3), "kind": chosen[n]} for n in sorted(chosen)]


def sheet(path: str, selected: list[dict], out: Path, roi: signal.Region | None) -> Path:
    frames = frames_at(path, [s["frame"] for s in selected], size=(CELL_W, CELL_H), roi=roi, fit=True)
    cols = min(len(selected), 4)
    rows = (len(selected) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (CELL_W + 4) - 4, rows * (CELL_H + LABEL)), "#10191f")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for index, item in enumerate(selected):
        x, y = index % cols * (CELL_W + 4), index // cols * (CELL_H + LABEL)
        n, kind = item["frame"], item["kind"]
        color = {"sample": "#c0cad1", "cue": "#f8c491", "before": "#999da9"}.get(kind, "#94e2c7")
        draw.text((x + 6, y + 4), f"{item['t']:.3f} s     #{n}     {kind}", fill=color, font=font)
        canvas.paste(Image.fromarray(frames[n]), (x, y + LABEL))
    canvas.save(out)
    return out


def review(path: str, *, k: int, uniform: int, times: Sequence[float] = (),
           roi: signal.Region | None = None, pairs: bool = False,
           out_dir: str | Path | None = None) -> dict:
    """Scan once and optionally render a compact chronological contact sheet."""
    if uniform < 0:
        raise ValueError("uniform must be nonnegative")
    seen, result = analyze(path, k, roi)
    result["roi"] = roi
    result["selected"] = selection(seen, result["moments"], uniform, times, pairs)
    if out_dir:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        if result["selected"]:
            result["sheet"] = str(sheet(path, result["selected"], folder / "sheet.png", roi))
        (folder / "scan.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return result
