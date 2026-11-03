"""Video in, a short list of moments and one sheet of frames out."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import attention, signal, summary

CELL_W, CELL_H = 240, 135
LABEL = 16
PAIRS_PER_ROW = 3


def _frames_at(path: str, wanted: list[int]) -> dict[int, np.ndarray]:
    """Decode only the wanted frames. The expensive look happens here, not in the walk."""
    wanted = sorted(set(wanted))
    expression = "+".join(f"eq(n\\,{n})" for n in wanted)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-an", "-fps_mode", "passthrough",
         "-vf", f"select={expression},scale={CELL_W}:{CELL_H},format=rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, CELL_H, CELL_W, 3)
    return dict(zip(wanted, data))


def sheet(path: str, moments: list[dict], out: Path) -> Path:
    """Each moment is a pair: the frame before and the frame after the change."""
    frames = _frames_at(path, [m["frame"] - 1 for m in moments] + [m["frame"] for m in moments])
    rows = (len(moments) + PAIRS_PER_ROW - 1) // PAIRS_PER_ROW
    canvas = Image.new("RGB", (PAIRS_PER_ROW * (2 * CELL_W + 8), rows * (CELL_H + LABEL)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, moment in enumerate(moments):
        x = (index % PAIRS_PER_ROW) * (2 * CELL_W + 8)
        y = (index // PAIRS_PER_ROW) * (CELL_H + LABEL)
        draw.text((x + 2, y + 2), f"{moment['t']:.2f}s  {moment['kind']}  s={moment['surprise']:.1f}  area={moment['area']}", fill="black")
        for offset, n in enumerate((moment["frame"] - 1, moment["frame"])):
            if n in frames:
                canvas.paste(Image.fromarray(frames[n]), (x + offset * CELL_W, y + LABEL))
    canvas.save(out)
    return out


def scan(path: str, k: int = 18, out_dir: str | None = None) -> dict:
    seen = signal.walk(path)
    z_map = np.abs(attention.surprise_map(seen.blocks))
    scores = attention.combine(np.abs(attention.surprise(seen.mean)), z_map.max(axis=1))
    # Cuts are reported in the summary already; spending looks on them would leave none for the unexpected.
    for cut in summary.cuts(seen):
        scores[max(0, cut - 4):cut + 3] = 0.0
    moments = []
    for i in attention.pick(scores, seen.fps, k):
        moments.append({
            "t": round((i + 1) / seen.fps, 3),
            "frame": i + 1,
            "surprise": round(float(scores[i]), 1),
            "kind": attention.kind(seen.mean, i),
            "where": [round(v, 2) for v in signal.block_centre(int(z_map[i].argmax()))],
            "area": round(float((z_map[i] > attention.RELOCK).mean()), 2),
        })
    result = {
        "video": str(path),
        "frames": seen.frames,
        "fps": round(seen.fps, 3),
        "seconds": round(seen.frames / seen.fps, 2),
        "moments": moments,
        "summary": summary.summarize(seen, moments),
    }
    if out_dir:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        result["sheet"] = str(sheet(path, moments, folder / "sheet.png"))
        (folder / "scan.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return result
