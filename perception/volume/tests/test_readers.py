"""Regression checks for calibration shifts, the unnumbered 5 mL tick and GPT transport."""

import base64
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from perception.volume import read_volume
from perception.volume.calibration import load_calibration
from perception.volume.detect_ticks import TickDetection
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
        # These legacy fixtures put the liquid beside the printed scale.
        # Keep their checks focused on the calibrated template fallback;
        # direct-curve integration is exercised explicitly below.
        direct = patch("perception.volume.local_readers.detect_ticks",
                       return_value=TickDetection("error", "no_scale_found", []))
        direct.start()
        self.addCleanup(direct.stop)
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
        # Counting from 10 reaches 8 and 7 without relying on the 5 mL limit.
        self.assertAlmostEqual(result.volume_ml, 7.5, delta=0.25)
        self.assertEqual(self.read(4.5, "template", hide_five=True).status, "unreadable")

    def test_count_cannot_cross_an_erased_tick(self):
        from perception.volume.local_readers import read_local

        frame = cylinder(7.5)
        frame[440-8*9, 70:87] = 240
        result, debug = read_local(frame, "template", self.calibration)
        self.assertEqual(result.reason, "missing_bracketing_marks")
        self.assertNotIn("counted_ticks", debug)

    def test_count_uses_actual_adjacent_rows(self):
        from perception.volume.local_readers import read_local

        frame = cylinder(23.5)
        # Move just the two bounding ink strokes down two pixels. The printed
        # tens and the liquid surface stay put, so a coarse reading cannot pass.
        for ml in (23, 24):
            row = 440 - 8*ml
            frame[row+2, 70:87] = frame[row, 70:87]
            frame[row, 70:87] = 240
        result, debug = read_local(frame, "template", self.calibration)
        _, pair, _ = debug["counted_ticks"]
        self.assertEqual(set(pair), {23, 24})
        self.assertAlmostEqual(result.volume_ml, 23.75, delta=0.10)

    def test_direct_ticks_interpolate_curves_at_liquid_x_and_short_circuit(self):
        from perception.volume import local_readers as local

        # Sloping ink: using heights from the ROI midpoint or an endpoint
        # instead of the liquid's x would change the interpolated reading.
        xs = np.array([160., 180., 215.])
        curves = [np.column_stack((xs, 440-8*ml+0.1*(xs-160)))
                  for ml in range(50, 4, -1)]
        liquid_point = (180, 440-8*23.5+2)
        with patch.object(local, "detect_ticks", return_value=TickDetection("ok", None, curves)), \
             patch.object(local, "detect_meniscus", return_value=(liquid_point, [], [], [])), \
             patch.object(local, "_find_mark") as templates, \
             patch.object(local, "_blue_marks") as blue, \
             patch.object(local, "find_scale_run") as strips:
            reading, debug = local.read_local(cylinder(), "template", self.calibration)
        self.assertAlmostEqual(reading.volume_ml, 23.5)
        self.assertEqual(debug["strategy"], "ticks")
        self.assertEqual(debug["interpolation_interval_ml"], 1)
        column, pair, path = debug["counted_ticks"]
        self.assertEqual(column, 180)
        self.assertEqual(set(pair), {23, 24})
        self.assertEqual(len(path), 46)
        self.assertAlmostEqual(pair[24], 250)
        templates.assert_not_called()
        blue.assert_not_called()
        strips.assert_not_called()

    def test_direct_scale_with_no_liquid_does_not_retry_localization(self):
        from perception.volume import local_readers as local

        xs = np.array([160., 215.])
        curves = [np.column_stack((xs, np.full(2, 440-8*ml))) for ml in range(50, 4, -1)]
        with patch.object(local, "detect_ticks", return_value=TickDetection("ok", None, curves)), \
             patch.object(local, "detect_meniscus", return_value=(None, [], [], [])), \
             patch.object(local, "_find_mark") as templates, \
             patch.object(local, "_blue_marks") as blue, \
             patch.object(local, "find_scale_run") as strips:
            reading, debug = local.read_local(cylinder(), "template", self.calibration)
        self.assertEqual(reading.reason, "meniscus_not_visible")
        self.assertEqual(debug["strategy"], "ticks")
        templates.assert_not_called()
        blue.assert_not_called()
        strips.assert_not_called()

    def test_template_without_small_ticks_uses_labelled_volume_interval(self):
        from perception.volume import local_readers as local

        def mark(_frame, _reference, cal, ml):
            if ml in (20, 30):
                return local._Match(ml, cal.anchors[ml], local._reference_x(cal, ml), 1.0, 1)

        with patch.object(local, "_find_mark", side_effect=mark), \
             patch.object(local, "detect_meniscus", return_value=((188, 252.), [], [], [])), \
             patch.object(local, "measure_ticks", return_value=None), \
             patch.object(local, "find_scale_run") as strips:
            reading, debug = local.read_local(cylinder(), "template", self.calibration)
        self.assertAlmostEqual(reading.volume_ml, 23.5)
        self.assertEqual(debug["strategy"], "major_templates")
        self.assertEqual(debug["interpolation_interval_ml"], 10)
        self.assertEqual(set(debug["interpolation_marks"]), {20, 30})
        self.assertNotIn("counted_ticks", debug)
        strips.assert_not_called()

    def test_numberless_scale_at_frame_edge_uses_measured_pair(self):
        from perception.volume.calibration import BlueReference, CylinderReference
        from perception.volume.cylinder_scale import prepare_strips
        from perception.volume import local_readers as local
        from perception.volume.local_readers import read_local

        frame = cylinder(23.5)
        # The numbers lie outside the frame. Move the 23/24 mL ink without
        # moving the surface; a reading based on a projected ruler would be 23.5.
        for ml in (23, 24):
            row = 440 - 8*ml
            frame[row+2, 70:87] = frame[row, 70:87]
            frame[row, 70:87] = 240
        # Put the liquid on the visible side of the ruler for this view.
        self.calibration.liquid_roi = (10, 12, 56, 430)
        strips = {"center": (72, 28, 12, 385), "left": (69, 28, 10, 385),
                  "right": (84, 28, 32, 385)}
        ink, rows, col, long_marks = prepare_strips(self.calibration.reference, strips)
        self.calibration.cylinder = CylinderReference(
            self.calibration.size, strips, ink, rows, col, self.calibration.liquid_roi, tuple(long_marks))
        frame[:, 10:66] = frame[:, 160:216]
        frame = cv2.warpAffine(frame, np.float32([[1, 0, 250], [0, 1, 0]]),
                               self.calibration.size, borderValue=(240, 240, 240))
        cal = self.calibration
        for blue in (None, BlueReference(cal.reference, cal.anchors, cal.templates, 1.0)):
            cal.blue = blue
            with patch.object(local, "_blue_marks", wraps=local._blue_marks) as retry_blue:
                result, debug = read_local(frame, "template", cal)
            self.assertEqual(retry_blue.call_count, int(blue is not None))
            self.assertTrue(debug["cylinder_scale"])
            _, pair, path = debug["counted_ticks"]
            self.assertEqual(set(path), set(range(5, 51)))
            self.assertEqual(set(pair), {23, 24})
            self.assertAlmostEqual(result.volume_ml, 23.75, delta=0.1)

    def test_cylinder_calibration_saves_reviewed_full_height_strips(self):
        from perception.volume.calibration import calibrate_cylinder

        source = self.folder / "empty.png"
        cv2.imwrite(str(source), cylinder())
        combined = self.folder / "calibrations" / "combined.json"
        with patch("perception.volume.calibration_window.CalibrationWindow") as window:
            window.return_value.select.side_effect = [
                (72, 28, 12, 385), (69, 28, 10, 385), (84, 28, 32, 385), self.calibration.liquid_roi]
            calibrate_cylinder(source, self.config, combined)
            window.return_value.review.assert_called_once()
        source.unlink()  # Saved strips are independent of the added source photograph.
        cal = load_calibration(combined)
        self.assertEqual(tuple(cal.cylinder.templates), ("center", "left", "right"))
        self.assertEqual(len(cal.cylinder.rows), 46)
        for volume, dy in ((15.5, -150), (38.5, 130)):
            frame = cylinder(volume)
            frame[:, 118:155] = 240
            frame = cv2.warpAffine(frame, np.float32([[1, 0, 100], [0, 1, dy]]),
                                   cal.size, borderValue=(240, 240, 240))
            reading = read_volume(cv2.imencode(".png", frame)[1].tobytes(), "template", calibration=cal)
            self.assertEqual((reading.status, reading.volume_ml), ("unreadable", None))

    def test_uniform_stripes_and_broken_numberless_scale(self):
        from perception.volume.calibration import CylinderReference
        from perception.volume.cylinder_scale import prepare_strips
        from perception.volume.local_readers import read_local

        cal = self.calibration
        strips = {"center": (72, 28, 12, 385), "left": (69, 28, 10, 385),
                  "right": (84, 28, 32, 385)}
        ink, rows, column, long_marks = prepare_strips(cal.reference, strips)
        cal.cylinder = CylinderReference(cal.size, strips, ink, rows, column, cal.liquid_roi, tuple(long_marks))
        for uniform in (False, True):
            with self.subTest(uniform=uniform):
                frame = cylinder(23.5)
                frame[:, :157] = 240
                for ml in range(5, 51):
                    if not uniform and ml == 18:
                        continue
                    length = 17 if uniform or ml % 10 else 46
                    frame[440-ml*8, 238:238+length] = 30
                reading, debug = read_local(frame, "template", self.calibration)
                self.assertEqual(reading.status, "unreadable")
                self.assertNotIn("cylinder_scale", debug)
                self.assertNotIn("counted_ticks", debug)

    def test_template_reads_fainter_front_arc_and_flat_surface(self):
        from perception.volume.local_readers import read_local

        for elliptical in (True, False):
            with self.subTest(elliptical=elliptical):
                photo = cylinder()
                for col in range(160, 216):
                    offset = (col - 188) / 28
                    front = 360
                    if elliptical:
                        rear = round(337 + 10 * offset**2)
                        front = round(360 - 10 * offset**2)
                        photo[rear:front, col] = (210, 115, 70)
                    # Both dyed regions have identical chroma; the transition
                    # at the front arc is visible only through brightness.
                    photo[front:465, col] = (185, 90, 45)
                cv2.line(photo, (188, 315), (188, 375), (30, 30, 30), 1)
                result, debug = read_local(photo, "template", self.calibration)
                self.assertEqual(result.status, "ok")
                self.assertAlmostEqual(result.volume_ml, 10, delta=0.2)
                self.assertAlmostEqual(debug["reading_point"][1], 360, delta=1.5)
                if elliptical:
                    self.assertGreaterEqual(len(debug["candidates"]), 2)

    def test_bounds_and_absent_meniscus(self):
        for method in ("fixed", "template"):
            for volume, status in ((4, "below_range"), (51, "above_range"), (None, "unreadable")):
                with self.subTest(volume=volume, method=method):
                    reading = self.read(volume, method)
                    self.assertEqual((reading.status, reading.volume_ml), (status, None))
            for volume in (5.0, 50.0):
                self.assertAlmostEqual(self.read(volume, method).volume_ml, volume, delta=0.25)

    def test_blue_calibration_round_trip(self):
        from perception.volume.calibration import calibrate_blue

        target = self.folder / "combined.json"
        selections = []
        for ml, box in self.calibration.templates.items():
            selections.extend((self.calibration.anchors[ml], box))
        with patch("perception.volume.calibration_window.CalibrationWindow") as window:
            window.return_value.select.side_effect = selections
            calibrate_blue(self.folder / "ref.png", self.config, target)
        loaded = load_calibration(target)
        self.assertEqual(loaded.blue.templates, self.calibration.templates)
        self.assertAlmostEqual(loaded.blue.scale, 1)
        self.assertIsNone(load_calibration(self.config).blue)

    def test_blue_partial_recovery_keeps_point_and_counts(self):
        from perception.volume.calibration import BlueReference
        from perception.volume import local_readers as local

        cal = self.calibration
        ref = cylinder()
        cal.blue = BlueReference(ref, cal.anchors, cal.templates, 1.0)
        frame = cylinder(12.5)
        # An unreadable band between 20 and the surface blocks counting from 20.
        frame[440-8*17, 70:87] = 240
        # Extend the blue body around the scale so colour gating sees it.
        body = frame[350:455, 65:215]
        body[(body == 240).all(axis=2)] = (195, 95, 45)
        def mark(ml):
            return local._Match(ml, cal.anchors[ml], local._reference_x(cal, ml), 1.0, 1)
        with patch.object(local, "_find_mark", side_effect=lambda a,b,c,ml,**kw:
                          mark(20) if c is cal and ml == 20 else None), \
             patch.object(local, "_locate_print", return_value=[mark(10)]):
            result, debug = local.read_local(frame, "template", cal)
        self.assertEqual(debug["blue_labels"], [10])
        self.assertNotIn("cylinder_scale", debug)
        self.assertEqual(set(debug["counted_ticks"][1]), {12, 13})
        self.assertAlmostEqual(result.volume_ml, 12.5, delta=0.25)
        self.assertIsNone(local._blue_column(cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                                         cv2.COLOR_GRAY2BGR), cal, {}))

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
        self.assertEqual(request["reasoning"], {"effort": "medium"})
        self.assertTrue(request["stream"])
        self.assertFalse(request["store"])
        client.responses.create.return_value = nullcontext([delta])
        self.assertEqual(read_volume(original, "gpt", client=client).status, "api_error")
