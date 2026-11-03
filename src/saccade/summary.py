"""A sense of time in a few lines: cuts and rhythm, where the video is still and where it moves, where it may
have frozen. Everything here is measured, nothing is understood; the agent reads it before any frame.

Thresholds are rough and set by hand. The text says so, and says what it cannot see.
"""

from __future__ import annotations

import numpy as np

from .signal import Pass

CUT_ABS = 0.3  # share of the histogram that must move for a cut
CUT_REL = 4.0  # and that many times more than usual around it
TRANSITION = 0.5  # seconds; jumps closer than this are one transition
SHORTEST_SPAN = 2  # seconds; a shorter stretch joins its neighbour (3 already swallowed 2-second camera moves)
STILL, BUSY = 0.5, 6.0  # gray levels of mean change per frame
FREEZE_MIN = 0.3  # seconds of no change at all, with motion on both sides
NO_CHANGE = 0.05


def _rolling_median(y: np.ndarray, half: int) -> np.ndarray:
    padded = np.pad(y, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)


def cuts(seen: Pass) -> list[int]:
    """Frames where the content was replaced rather than moved: the brightness histogram jumps."""
    h = seen.histogram
    usual = _rolling_median(h, max(2, int(round(seen.fps))))
    found: list[int] = []
    merge = int(round(TRANSITION * seen.fps))
    for i in np.flatnonzero((h >= CUT_ABS) & (h >= CUT_REL * np.maximum(usual, 0.02))):
        # a fade through black fires at both ends: one transition, not two cuts
        if h[i] == h[max(0, i - 3):i + 4].max() and (not found or i + 1 - found[-1] > merge):
            found.append(int(i) + 1)
    return found


def activity(seen: Pass) -> list[tuple[float, float, str]]:
    """Stretches of still, moving and busy, by the median change in each second; stretches under a second merge."""
    step = max(1, int(round(seen.fps)))
    seconds = [float(np.median(seen.mean[i:i + step])) for i in range(0, len(seen.mean), step)]
    labels = ["статика" if s < STILL else "сильное движение" if s >= BUSY else "движение" for s in seconds]
    spans: list[list] = []
    for second, label in enumerate(labels):
        if spans and spans[-1][2] == label:
            spans[-1][1] = second + 1
        else:
            spans.append([second, second + 1, label])
    merged: list[list] = []
    for span in spans:
        if merged and (span[1] - span[0] < SHORTEST_SPAN or span[2] == merged[-1][2]):
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    end = seen.frames / seen.fps
    return [(float(a), float(min(b, end)), label) for a, b, label in merged]


def freezes(seen: Pass, cut_frames: list[int]) -> list[tuple[float, float]]:
    """Runs of no change at all inside motion: a frozen picture, or a still moment the video meant to have.
    A still shot that starts or ends with a cut is a new shot, not a freeze: a freeze keeps the picture it had."""
    still = seen.mean < NO_CHANGE
    shortest = int(round(FREEZE_MIN * seen.fps))
    near = int(round(0.5 * seen.fps))
    runs, start = [], None
    for i, quiet in enumerate(np.r_[still, False]):
        if quiet and start is None:
            start = i
        elif not quiet and start is not None:
            if i - start >= shortest:
                before = seen.mean[max(0, start - near):start]
                after = seen.mean[i:i + near]
                at_cut = any(abs(c - (start + 1)) <= 2 or abs(c - (i + 1)) <= 2 for c in cut_frames)
                if before.size and after.size and np.median(before) > STILL and np.median(after) > STILL and not at_cut:
                    runs.append(((start + 1) / seen.fps, (i + 1) / seen.fps))
            start = None
    return runs


def place(where: list[float]) -> str:
    x, y = where
    row = "вверху" if y < 1 / 3 else "внизу" if y > 2 / 3 else "посередине"
    column = "слева" if x < 1 / 3 else "справа" if x > 2 / 3 else "в центре"
    return f"{column} {row}" if not (column == "в центре" and row == "посередине") else "в центре"


def describe(moment: dict, cut_times: list[float]) -> str:
    if any(abs(moment["t"] - c) <= 0.1 for c in cut_times):
        what = "склейка"
    elif moment["area"] >= 0.5:
        what = "всплеск по всему кадру" if moment["kind"] == "spike" else "смена по всему кадру"
    else:
        what = ("короткий всплеск " if moment["kind"] == "spike" else "изменение ") + place(moment["where"])
    return f"{moment['t']:.1f} с: {what}"


def summarize(seen: Pass, moments: list[dict]) -> dict:
    cut_frames = cuts(seen)
    cut_times = [round(c / seen.fps, 2) for c in cut_frames]
    seconds = seen.frames / seen.fps
    shots = np.diff([0.0, *cut_times, seconds])
    spans = activity(seen)
    frozen = freezes(seen, cut_frames)
    lines = [f"Видео {seconds:.0f} с, {seen.fps:.0f} к/с, {seen.frames} кадров."]
    if cut_times:
        lines.append(f"Склеек и переходов: {len(cut_times)}, план в среднем {float(np.median(shots)):.1f} с (от {shots.min():.1f} до {shots.max():.1f}).")
    else:
        lines.append("Склеек не видно: похоже, один непрерывный план.")
    lines.append("Движение: " + "; ".join(f"{a:.0f}–{b:.0f} с {label}" for a, b, label in spans) + ".")
    if cut_times:
        shown = ", ".join(f"{c:.1f}" for c in cut_times[:30]) + (" …" if len(cut_times) > 30 else "")
        lines.append(f"Склейки, с: {shown}.")
    if frozen:
        lines.append("Картинка замирает посреди движения (сбой или задуманная пауза): "
                     + ", ".join(f"{a:.1f}–{b:.1f} с" for a, b in frozen) + ".")
    if moments:
        lines.append(f"Выбилось из обычного, кроме склеек ({len(moments)}): " + "; ".join(describe(m, cut_times) for m in moments) + ".")
    lines.append("Это измерения без понимания: что именно произошло, видно только на кадрах. "
                 "Ошибки без движения (наложенные подписи, неверный текст) здесь не видны.")
    return {"cuts": cut_times, "activity": spans, "freezes": frozen, "text": "\n".join(lines)}
