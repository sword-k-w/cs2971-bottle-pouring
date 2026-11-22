"""Regression checks for calibration shifts, the unnumbered 5 mL tick and GPT transport."""

import base64
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from perception.volume import read_volume
from perception.volume.calibration import load_calibration
from perception.volume.evaluate import evaluate


def cylinder(volume=None, shift=0, hide_five=False):
    # Eight pixels per mL. The print and the meniscus move together on re-entry.
    frame = np.full((480, 360, 3), 240, np.uint8)
    for ml in range(5, 51):
        if ml == 5 and hide_five:
            continue
        row = 440 - 8 * ml + shift
        long = ml % 10 == 0
        cv2.line(frame, (70, row), (115 if long else 86, row), (30, 30, 30), 1)
        if long:
            cv2.putText(frame, str(ml), (119, row+4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (30, 30, 30), 1, cv2.LINE_AA)
    if volume is not None:
        for col in range(160, 216):
            row = round(440 - 8*volume + shift - 3*((col - 188)/28)**2)
            frame[row:465, col] = (195, 95, 45)
    return frame


class ReaderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        ref = cylinder()
        cv2.imwrite(str(self.folder / "ref.png"), ref)
        data = {
            "version": 1, "reference": "ref.png", "size": [360, 480],
            "liquid_roi": [160, 12, 56, 430], "low_ticks_roi": [72, 355, 12, 51],
            "anchors": {ml: 440 - 8*ml for ml in range(5, 51, 5)},
            "templates": {ml: [69, 427 - 8*ml, 76, 23] for ml in range(10, 51, 10)},
        }
        self.config = self.folder / "calibration.json"
        self.config.write_text(json.dumps(data))
        self.calibration = load_calibration(self.config)

    def read(self, volume, method, **kwargs):
        photo = cv2.imencode(".png", cylinder(volume, **kwargs))[1].tobytes()
        return read_volume(photo, method, calibration=self.calibration)

    def test_pose_shift_and_unmarked_low_interval(self):
        for volume in (7.5, 23.5, 48.0):
            with self.subTest(volume=volume):
                self.assertAlmostEqual(self.read(volume, "fixed").volume_ml, volume, delta=0.25)
                self.assertAlmostEqual(self.read(volume, "fixed", shift=8).volume_ml, volume-1, delta=0.25)
                self.assertAlmostEqual(self.read(volume, "template", shift=8).volume_ml, volume, delta=0.25)
        result = self.read(7.5, "template", hide_five=True)
        self.assertEqual((result.status, result.volume_ml), ("unreadable", None))

    def test_bounds_and_absent_meniscus(self):
        for method in ("fixed", "template"):
            for volume, status in ((4, "below_range"), (51, "above_range"), (None, "unreadable")):
                with self.subTest(volume=volume, method=method):
                    reading = self.read(volume, method)
                    self.assertEqual((reading.status, reading.volume_ml), (status, None))
            for volume in (5.0, 50.0):
                self.assertAlmostEqual(self.read(volume, method).volume_ml, volume, delta=0.25)

    def test_evaluate_and_debug_output(self):
        path = self.folder / "sample.png"
        cv2.imwrite(str(path), cylinder(23.5))
        overlay = self.folder / "debug.png"
        reading = read_volume(path, "template", calibration=self.config, debug_image=overlay)
        self.assertEqual(reading.status, "ok")
        self.assertTrue(overlay.is_file())
        manifest = self.folder / "samples.csv"
        manifest.write_text("image,reference_ml,color,pose\nsample.png,23.5,blue,returned\n")
        report = evaluate(manifest, ["fixed", "template"], calibration=self.config)
        self.assertEqual(len(report["records"]), 2)
        for groups in report["summary"].values():
            self.assertLess(groups["pose"]["returned"]["mean_abs_error_ml"], 0.25)
            self.assertEqual(groups["color"]["blue"]["in_range_read_rate"], 1)

    def test_gpt_preserves_bytes_and_waits_for_completion(self):
        client = Mock()
        original = cv2.imencode(".jpg", cylinder(23.5))[1].tobytes()
        delta = SimpleNamespace(type="response.output_text.delta",
                                delta='{"status":"ok","volume_ml":23.5}')
        done = SimpleNamespace(type="response.completed", response=SimpleNamespace(output_text=None))
        client.responses.create.return_value = nullcontext([delta, done])
        self.assertEqual(read_volume(original, "gpt", client=client).volume_ml, 23.5)
        request = client.responses.create.call_args.kwargs
        prompt, image = request["input"][0]["content"]
        self.assertTrue(prompt["text"].isascii())
        self.assertEqual(base64.b64decode(image["image_url"].split(",", 1)[1]), original)
        self.assertTrue(request["stream"])
        self.assertFalse(request["store"])
        client.responses.create.return_value = nullcontext([delta])
        self.assertEqual(read_volume(original, "gpt", client=client).status, "api_error")
