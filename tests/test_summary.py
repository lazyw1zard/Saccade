"""The summary on clips whose timeline the test decides: a cut, a still stretch, a frozen stretch."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from saccade import summary, signal

FPS = 30


def clip(path: Path) -> None:
    """10 s moving pattern, cut to 5 s of plain colour, cut back to 10 s of moving pattern frozen at 18-19 s."""
    graph = (f"[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p,split[a][b];"
             f"[a][b]freezeframes=first={18 * FPS}:last={19 * FPS - 1}:replace={18 * FPS}[out]")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=10",
         "-f", "lavfi", "-i", f"color=c=navy:size=320x180:rate={FPS}:duration=5",
         "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=10",
         "-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(path)],
        check=True)


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "timeline.mp4"
        clip(cls.path)
        cls.seen = signal.walk(str(cls.path))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_both_cuts_and_nothing_else(self):
        times = [c / FPS for c in summary.cuts(self.seen)]
        self.assertEqual(len(times), 2, times)
        self.assertAlmostEqual(times[0], 10.0, delta=0.1)
        self.assertAlmostEqual(times[1], 15.0, delta=0.1)

    def test_the_plain_stretch_is_still(self):
        spans = summary.activity(self.seen)
        still = [s for s in spans if s[2] == "статика"]
        self.assertTrue(any(a <= 11 and b >= 14 for a, b, _ in still), spans)
        self.assertTrue(any(label != "статика" and a <= 2 for a, b, label in spans), spans)

    def test_the_frozen_second_is_found_and_the_plain_one_is_not(self):
        frozen = summary.freezes(self.seen, summary.cuts(self.seen))
        self.assertEqual(len(frozen), 1, frozen)
        self.assertAlmostEqual(frozen[0][0], 18.0, delta=0.1)
        self.assertAlmostEqual(frozen[0][1], 19.0, delta=0.1)

    def test_the_text_names_the_cuts_and_its_own_limits(self):
        text = summary.summarize(self.seen, [])["text"]
        self.assertIn("Склеек и переходов: 2", text)
        self.assertIn("без понимания", text)

    def test_a_short_burst_in_a_still_shot_is_not_still(self):
        from types import SimpleNamespace
        change = np.full(150, 0.05)
        change[107:125] = 1.5  # 0.6 s of motion inside 5 s of stillness
        seen = SimpleNamespace(mean=change, fps=30.0, frames=151)
        labels = summary.activity(seen)
        self.assertTrue(any(label != "статика" and a <= 3.6 < b for a, b, label in labels), labels)
        noisy = np.full(150, 0.05)
        noisy[60] = 3.0  # one noisy frame alone does not make a second move
        self.assertEqual([label for _, _, label in summary.activity(SimpleNamespace(mean=noisy, fps=30.0, frames=151))],
                         ["статика"])

    def test_neighbouring_stretches_with_one_label_merge(self):
        labels = [label for _, _, label in summary.activity(self.seen)]
        self.assertTrue(all(a != b for a, b in zip(labels, labels[1:])), labels)

    def test_moments_skip_the_cuts(self):
        from saccade.scan import scan
        result = scan(str(self.path), k=6)
        for moment in result["moments"]:
            self.assertTrue(all(abs(moment["t"] - c) > 0.1 for c in result["summary"]["cuts"]), result["moments"])

    def test_a_flash_comes_back_and_is_not_a_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "flash.mp4"
            graph = (f"[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p,"
                     f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(n,150,151)'[out]")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y",
                 "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=10",
                 "-f", "lavfi", "-i", f"smptebars=size=320x180:rate={FPS}:duration=10",
                 "-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(path)],
                check=True)
            seen = signal.walk(str(path))
            cut_frames, flashes = summary.transitions(seen)
            self.assertEqual(len(cut_frames), 1, (cut_frames, flashes))
            self.assertAlmostEqual(cut_frames[0] / FPS, 10.0, delta=0.1)
            self.assertEqual(len(flashes), 1, (cut_frames, flashes))
            self.assertEqual(flashes[0][0], 150)
            self.assertIn("на миг сменяется", summary.summarize(seen, [])["text"])

    def test_a_mirrored_shot_after_black_is_a_cut_not_a_flash(self):
        """Same brightness after the black frames, different picture: the histogram alone would call it a flash."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mirror.mp4"
            graph = (f"[0:v]split[a][b];[b]hflip[m];[a]trim=end_frame=152[first];[m]trim=start_frame=152,setpts=PTS-STARTPTS[second];"
                     f"[first][second]concat=n=2:v=1:a=0,format=yuv420p,"
                     f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(n,150,151)'[out]")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=10",
                 "-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(path)],
                check=True)
            cut_frames, flashes = summary.transitions(signal.walk(str(path)))
            self.assertEqual(flashes, [], (cut_frames, flashes))
            self.assertEqual(len(cut_frames), 1, (cut_frames, flashes))
            self.assertAlmostEqual(cut_frames[0], 150, delta=2)

    def test_place_words(self):
        self.assertEqual(summary.place([0.1, 0.1]), "слева вверху")
        self.assertEqual(summary.place([0.5, 0.5]), "в центре")
        self.assertEqual(summary.place([0.9, 0.5]), "справа посередине")


if __name__ == "__main__":
    unittest.main()
