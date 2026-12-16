"""Offline tests using generated frames only. No dataset or network required."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from saccade import review, signal
from saccade.scan import scan


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.video = SimpleNamespace(frames=100, fps=10, thumbs=np.zeros((100, 144)), mean=np.zeros(99))
        self.video.thumbs[50:60] = 100
        self.events = [{"frame": i, "kind": "step", "surprise": 2} for i in (10, 30)]

    def test_duplicates_leave_space_for_a_quiet_distinct_frame(self):
        selected = review.selection(self.video, self.events, 2, [9.5], False)
        self.assertLessEqual(len(selected), 5)
        self.assertTrue(any(50 <= s["frame"] < 60 and s["kind"] == "detail" for s in selected))
        self.assertEqual([s["frame"] for s in selected if s["kind"] == "sample"], [25, 75])
        self.assertEqual(selected[-1], {"frame": 95, "t": 9.5, "kind": "cue"})

    def test_pairs_preserve_raw_events(self):
        frames = review.selection(self.video, self.events, 0, [], True)
        self.assertEqual([s["frame"] for s in frames], [9, 10, 29, 30])

    def test_bad_regions_and_times(self):
        for region in [(0, 0, 0, 1), (.6, 0, .5, 1), (0, -.2, 1, .2)]:
            with self.assertRaises(ValueError):
                signal.crop(region)
        with self.assertRaises(ValueError):
            review.selection(self.video, [], 0, [10], False)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed")
    def test_region_applies_to_analysis_and_contact_sheet(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "белый квадрат.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=30:d=3",
                            "-vf", "drawbox=x=180:y=0:w=140:h=180:c=white:t=fill:enable='between(n,34,38)'",
                            "-c:v", "ffv1", str(path)], check=True)
            for name, x in [("left", 0), ("right", .5)]:
                out = Path(work) / name
                subprocess.run([sys.executable, "-B", "-m", "saccade.adapters.codex", str(path),
                                "--out", str(out), "--roi", str(x), "0", "0.5", "1",
                                "--at", "1.2", "--uniform", "0"], check=True, stdout=subprocess.PIPE)
                result = json.loads((out / "scan.json").read_text(encoding="utf-8"))
                self.assertEqual(result["frames"], 90)
                self.assertEqual(bool(result["moments"]), name == "right")
                index = [s["frame"] for s in result["selected"]].index(36)
                with Image.open(result["sheet"]) as sheet:
                    pixel = sheet.getpixel((index * (review.CELL_W + 4) + review.CELL_W // 2, 100))
                    self.assertEqual(pixel[0] > 220, name == "right")


    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed")
    def test_adapter_keeps_classic_detection_and_summary(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "flash.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=30:d=3",
                            "-vf", "negate=enable='eq(n,36)'", "-c:v", "ffv1", str(path)], check=True)
            classic = scan(str(path), k=4)
            self.assertTrue(classic["moments"])
            adapted = review.review(str(path), k=4, uniform=2, pairs=True)
            self.assertEqual({key: value for key, value in adapted.items()
                              if key not in {"roi", "selected"}}, classic)
            selected = {item["frame"] for item in adapted["selected"]}
            for event in classic["moments"]:
                self.assertIn(event["frame"] - 1, selected)
                self.assertIn(event["frame"], selected)

    def test_samples_on_static_video_without_triggers(self):
        picked = review.selection(self.video, [], 4, [], False)
        self.assertEqual([s["frame"] for s in picked], [12, 37, 62, 87])
        self.assertEqual(review.selection(self.video, [], 0, [], False), [])
        self.assertEqual(len(review.selection(self.video, [], 150, [], False)), self.video.frames)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed")
    def test_static_clip_writes_classic_report_and_codex_samples(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "still.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=30:d=1",
                            "-c:v", "ffv1", str(path)], check=True)
            classic = scan(str(path), out_dir=work)
            self.assertNotIn("sheet", classic)
            self.assertTrue((Path(work) / "scan.json").is_file())
            adapted = review.review(str(path), k=0, uniform=2, out_dir=Path(work) / "codex")
            self.assertEqual(adapted["moments"], [])
            self.assertEqual(len(adapted["selected"]), 2)
            self.assertTrue(Path(adapted["sheet"]).is_file())
