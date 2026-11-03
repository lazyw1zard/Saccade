"""A sense of time in a few lines: cuts and rhythm, where the video is still and where it moves, where it may
have frozen. Everything here is measured, nothing is understood; the agent reads it before any frame.

Thresholds are rough and set by hand. The text says so, and says what it cannot see.
"""

from __future__ import annotations

import numpy as np

from .signal import Pass

CUT_ABS = 0.3  # share of the histogram that must move for a cut
CUT_REL = 4.0  # and that many times more than usual around it
TRANSITION = 0.5  # seconds; jumps closer than this are one transition, and a flash must come back within it
RETURN_SHARE = 0.3  # back to the old picture: closer to it than this share of the jump
MOTION_ALLOWANCE = 1.5  # how far a moving picture may drift per frame and still count as come back
SHORTEST_SPAN = 2  # seconds; a shorter stretch joins its neighbour (3 already swallowed 2-second camera moves)
STILL, BUSY = 0.5, 6.0  # gray levels of mean change per frame
FREEZE_MIN = 0.3  # seconds of no change at all, with motion on both sides
NO_CHANGE = 0.05


def _rolling_median(y: np.ndarray, half: int) -> np.ndarray:
    padded = np.pad(y, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)


def transitions(seen: Pass) -> tuple[list[int], list[tuple[int, int]]]:
    """Frames where the content was replaced rather than moved: the brightness histogram jumps.

    A cut stays replaced. A flash comes back: within half a second the histogram returns close to the one
    before the jump. So each jump is compared not with its neighbour but with the frame before it, across the
    gap. Returns (cut frames, flashes as (first, last) frames).
    """
    h = seen.histogram
    usual = _rolling_median(h, max(2, int(round(seen.fps))))
    window = int(round(TRANSITION * seen.fps))
    jumps = [int(i) + 1 for i in np.flatnonzero((h >= CUT_ABS) & (h >= CUT_REL * np.maximum(usual, 0.02)))]
    cut_frames: list[int] = []
    flashes: list[tuple[int, int]] = []
    resume, last_jump = 0, -window - 1
    for jump in jumps:  # one at a time: a flash next to a real cut must not merge with it
        if jump < resume:
            continue  # the way back out of a flash already counted
        before, picture = seen.histograms[jump - 1], seen.thumbs[jump - 1]
        size = float(np.abs(seen.histograms[jump] - before).sum())
        moved = max(float(np.abs(seen.thumbs[jump] - picture).mean()), 1.0)
        usual = float(np.median(seen.mean[max(0, jump - 1 - window):jump - 1])) if jump > 1 else 0.0
        ahead = range(jump + 1, min(jump + 1 + window, len(seen.histograms)))

        def came_back(r: int) -> bool:
            # the picture itself, not only its brightness: a cut between two shots alike in brightness would
            # otherwise pass for a flash. While the camera moves it can only come back roughly: the allowance
            # grows with the usual change per frame here and with the frames that passed
            allowed = max(RETURN_SHARE * moved, MOTION_ALLOWANCE * usual * (r - jump + 1))
            return (float(np.abs(seen.histograms[r] - before).sum()) < RETURN_SHARE * size
                    and float(np.abs(seen.thumbs[r] - picture).mean()) < allowed)

        back = next((r for r in ahead if came_back(r)), None)
        if back is not None:
            flashes.append((jump, back - 1))
            resume = back + 1
            continue
        # a fade fires on many frames in a row: counted from the last of them, it stays one transition however long
        if jump - last_jump > window:
            cut_frames.append(jump)
        last_jump = jump
    return cut_frames, flashes


def cuts(seen: Pass) -> list[int]:
    return transitions(seen)[0]


def activity(seen: Pass) -> list[tuple[float, float, str]]:
    """Stretches of still, moving and busy, by the median change in each second; stretches under a second merge."""
    step = max(1, int(round(seen.fps)))
    # the strongest steady fifth of a second in each second: a median over the whole second hid a crash of
    # 0.6 s inside "still" (04.11), while a single noisy frame still cannot make a second move
    steady = _rolling_median(seen.mean, max(1, int(round(0.1 * seen.fps))))
    seconds = [float(np.max(steady[i:i + step])) for i in range(0, len(seen.mean), step)]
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
    cut_frames, flash_frames = transitions(seen)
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
    if flash_frames:
        lines.append("Картинка на миг сменяется и возвращается (вспышка, мелькание или сбой): "
                     + ", ".join(f"{a / seen.fps:.1f} с ({b - a + 1} кадр.)" for a, b in flash_frames) + ".")
    if frozen:
        lines.append("Картинка замирает посреди движения (сбой или задуманная пауза): "
                     + ", ".join(f"{a:.1f}–{b:.1f} с" for a, b in frozen) + ".")
    if moments:
        lines.append(f"Выбилось из обычного, кроме склеек ({len(moments)}): " + "; ".join(describe(m, cut_times) for m in moments) + ".")
    lines.append("Это измерения без понимания: что именно произошло, видно только на кадрах. "
                 "Ошибки без движения (наложенные подписи, неверный текст) здесь не видны.")
    return {"cuts": cut_times, "flashes": [(round(a / seen.fps, 2), round((b + 1) / seen.fps, 2)) for a, b in flash_frames],
            "activity": spans, "freezes": frozen, "text": "\n".join(lines)}
