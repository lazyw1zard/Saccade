"""Clips with a known answer: what happens where is decided here, by the test, through real ffmpeg and H.264."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from saccade import attention, baseline, signal

FPS = 30
FLASH, BOX, FREEZE = 150, 300, 450


def make(path: Path, *filters: str, freeze: tuple[int, int] | None = None) -> None:
    graph = "[0:v]" + ",".join(("format=yuv420p", *filters))
    if freeze:
        first, last = freeze
        # freezeframes takes the replacement frame from a second input
        graph += f",split[a][b];[a][b]freezeframes=first={first}:last={last}:replace={first}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=20",
         "-filter_complex", graph, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(path)], check=True)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.clean = root / "clean.mp4"
        cls.faults = root / "faults.mp4"
        make(cls.clean)
        make(cls.faults,
             f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(n,{FLASH},{FLASH + 1})'",
             f"drawbox=x=20:y=20:w=24:h=24:color=red:t=fill:enable='between(n,{BOX},{BOX + 2})'",
             freeze=(FREEZE, FREEZE + 14))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def scores(self, path):
        seen = signal.walk(str(path))
        return seen, attention.score(seen.mean, seen.blocks)

    def test_walk_sees_every_frame(self):
        seen, _ = self.scores(self.clean)
        self.assertEqual(seen.frames, 20 * FPS)
        self.assertEqual(len(seen.mean), 20 * FPS - 1)

    def test_faults_win_the_budget(self):
        seen, values = self.scores(self.faults)
        picks = attention.pick(values, seen.fps, k=6)
        for name, onset in (("flash", FLASH), ("box", BOX), ("freeze", FREEZE)):
            self.assertTrue(any(abs(p + 1 - onset) <= 2 for p in picks), f"{name} at frame {onset} not in {picks}")

    def test_faults_stand_above_steady_motion(self):
        def misses(path):
            seen = signal.walk(str(path))
            return np.maximum(np.abs(attention.surprise(seen.mean)), np.abs(attention.surprise_map(seen.blocks)).max(axis=1))
        calm = np.percentile(misses(self.clean)[30:], 99)
        faulted = misses(self.faults)
        for onset in (FLASH, BOX, FREEZE):
            self.assertGreater(faulted[onset - 3:onset + 3].max(), calm)

    def test_a_still_video_gets_no_inflated_events(self):
        rng = np.random.default_rng(2)
        whole = np.abs(rng.standard_normal(500)) * 0.5
        local = np.abs(rng.standard_normal(500)) * 0.5
        self.assertLess(attention.combine(whole, local).max(), 1.0)

    def test_pick_respects_budget_and_gap(self):
        values = np.zeros(300)
        values[[10, 12, 100, 200]] = [5, 9, 7, 3]
        self.assertEqual(attention.pick(values, 30.0, k=2, gap=0.5), [12, 100])
        self.assertEqual(attention.pick(values, 30.0, k=10, gap=0.5)[:3], [12, 100, 200])

    def test_smooth_change_is_not_surprising(self):
        ramp = np.linspace(1.0, 8.0, 500)
        z = attention.surprise(ramp)
        self.assertLess(np.abs(z[50:]).max(), 3.0)

    def test_step_surprises_once_and_kinds_differ(self):
        step = np.r_[np.full(200, 0.1), np.full(200, 4.0)]
        z = attention.surprise(step)
        self.assertGreater(abs(z[200]), attention.RELOCK)
        self.assertLess(np.abs(z[202:]).max(), attention.RELOCK)
        self.assertEqual(attention.kind(step, 200), "step")
        spike = np.full(400, 0.1)
        spike[200] = 6.0
        self.assertEqual(attention.kind(spike, 200), "spike")

    def test_median_sees_a_burst_a_step_and_a_drop_exactly_where_they_are(self):
        rng = np.random.default_rng(4)
        calm = 2.0 + 0.1 * rng.standard_normal(300)
        burst = calm.copy()
        burst[150] = 20.0
        self.assertEqual(int(baseline.median_score(burst, 30.0).argmax()), 150)
        step = calm.copy()
        step[150:] += 10.0
        self.assertLessEqual(abs(int(baseline.median_score(step, 30.0).argmax()) - 150), 1)
        drop = calm.copy()
        drop[150:165] = 0.0
        self.assertTrue(150 <= int(baseline.median_score(drop, 30.0).argmax()) < 165)

    def test_median_is_calm_on_a_smooth_ramp(self):
        ramp = np.linspace(1.0, 8.0, 500)
        self.assertLess(baseline.median_score(ramp, 30.0)[40:-40].max(), 3.0)

    def test_observers_track_a_ramp_better_with_a_slope(self):
        ramp = np.exp(np.linspace(0.0, 3.0, 600))
        self.assertLess(np.abs(baseline.alpha_beta(ramp)[200:]).mean(), np.abs(baseline.ema(ramp)[200:]).mean())

    def test_walk_measures_the_histogram_for_every_pair(self):
        seen = signal.walk(str(self.clean))
        self.assertEqual(len(seen.histogram), len(seen.mean))
        self.assertGreater(float(seen.histogram.max()), 0.0)

    def test_removing_the_common_part_keeps_only_the_odd_block(self):
        blocks = np.full((3, 10), 5.0)
        blocks[1, 4] = 9.0
        rest = baseline.without_common(blocks)
        self.assertEqual(float(rest[1, 4]), 4.0)
        self.assertEqual(float(rest.sum()), 4.0)

    def test_quiet_corner_stands_out_beside_a_busy_one(self):
        rng = np.random.default_rng(1)
        blocks = np.zeros((400, signal.ROWS * signal.COLS))
        blocks[:, 0] = 20 + 3 * rng.standard_normal(400)
        far = signal.ROWS * signal.COLS - 1
        blocks[200, far] = 15.0
        z = np.abs(attention.surprise_map(blocks))
        self.assertGreater(z[200, far], 2 * z[50:190, 0].max())

    def test_motion_announced_by_a_neighbour_does_not_surprise(self):
        blocks = np.zeros((400, signal.ROWS * signal.COLS))
        for t in range(50, 66):  # an object crosses the top row, one block per frame
            blocks[t, t - 50] = 30.0
        z = attention.surprise_map(blocks)
        self.assertGreater(z[50, 0], attention.RELOCK)  # it appeared from nowhere
        self.assertLess(max(z[t, t - 50] for t in range(52, 66)), 1.0)  # after that it was announced


if __name__ == "__main__":
    unittest.main()
