"""Regression checks for cv (geometry-guided) and GPT readers."""

import base64
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from perception.volume import METHODS, read_volume
from perception.volume.evaluate import evaluate


def projective_cylinder(
    volume=None,
    *,
    horizon_ml=48.0,
    eps=0.055,
    liquid_bgr=(190, 95, 35),
    top_bgr=(215, 155, 115),
    pitch=10,
    bg_bottle=False,
    droplet=False,
):
    """Render a realistic 3D-projected cylinder with curved front ticks and elliptical liquid."""
    h, w = 720, 420
    frame = np.full((h, w, 3), 225, np.uint8)
    xc = 210.0
    radius = 5.4 * pitch
    y_50 = 120.0
    y_base = int(round(y_50 + 50.0 * pitch))
    y_top_tube = 40

    if bg_bottle:
        by0 = int(round(y_50 + 6 * pitch))
        by1 = int(round(y_50 + 13 * pitch))
        frame[by0:by1, int(xc - radius - 30):int(xc + radius + 30)] = (50, 60, 210)

    x_l = int(round(xc - radius))
    x_r = int(round(xc + radius))
    frame[y_top_tube:y_base, x_l:x_r + 1] = np.clip(
        frame[y_top_tube:y_base, x_l:x_r + 1].astype(np.int16) - 8, 0, 255
    ).astype(np.uint8)

    def y_side(ml):
        return y_50 + (50.0 - ml) * pitch

    def b_tick(ml):
        return (eps / (1.0 - eps)) * (y_side(ml) - y_side(horizon_ml))

    def b_rear(ml):
        return 0.92 * (eps / (1.0 + eps)) * (y_side(ml) - y_side(horizon_ml))

    def b_front(ml):
        return 0.92 * b_tick(ml)

    if volume is not None:
        ys = y_side(volume)
        bf = b_front(volume)
        br = b_rear(volume)
        for col in range(x_l + 1, x_r):
            u = (col - xc) / radius
            s = float(np.sqrt(max(0.0, 1.0 - u * u)))
            yf = int(round(ys + bf * s))
            yr = int(round(ys - br * s))
            top_y = min(yf, yr)
            bot_y = max(yf, yr)
            if 0 <= top_y < y_base:
                frame[max(0, top_y):min(y_base, bot_y), col] = top_bgr
            if 0 <= bot_y < y_base:
                frame[max(0, bot_y):y_base, col] = liquid_bgr

    if droplet:
        cv2.circle(frame, (int(xc + radius * 0.55), int(round(y_side(32)))), 5, liquid_bgr, -1)

    cv2.line(frame, (x_l, y_top_tube), (x_l, y_base), (120, 120, 120), 2)
    cv2.line(frame, (x_r, y_top_tube), (x_r, y_base), (120, 120, 120), 2)

    for ml in range(5, 51):
        ys = y_side(ml)
        bt = b_tick(ml)
        if ml % 10 == 0:
            u0, u1 = -0.88, 0.45
        elif ml % 5 == 0:
            u0, u1 = -0.68, 0.35
        else:
            u0, u1 = -0.42, 0.25
        us = np.linspace(u0, u1, 25)
        pts = np.column_stack(
            (xc + radius * us, ys + bt * np.sqrt(np.maximum(0.0, 1.0 - us * us)))
        )
        cv2.polylines(frame, [np.rint(pts).astype(np.int32)], False, (130, 55, 15), 1, cv2.LINE_AA)
        if ml % 10 == 0:
            tx = int(round(xc + radius * 0.50))
            ty = int(round(ys + bt * np.sqrt(1.0 - 0.50 ** 2) + 4))
            cv2.putText(frame, str(ml), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 55, 15), 1, cv2.LINE_AA)

    return frame


class ReaderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_supported_methods(self):
        self.assertEqual(METHODS, ("cv", "gpt", "api"))
        photo = cv2.imencode(".png", projective_cylinder(20.0))[1].tobytes()
        reading = read_volume(photo)
        self.assertEqual((reading.method, reading.status), ("cv", "ok"))
        self.assertAlmostEqual(reading.volume_ml, 20.0, delta=0.5)

    def test_cv_looking_down_ellipses_and_colors(self):
        cases = [
            (5.0, (190, 95, 35), (215, 155, 115)),    # Blue at 5 mL (steep ellipse)
            (15.4, (65, 85, 215), (125, 145, 225)),   # Red at 15.4 mL
            (25.0, (130, 195, 70), (175, 215, 140)),  # Green at 25 mL
            (40.2, (50, 205, 215), (125, 220, 225)),  # Pale yellow at 40.2 mL
            (49.5, (190, 95, 35), (215, 155, 115)),   # Blue near 50 mL (flat)
        ]
        for volume, body, top in cases:
            with self.subTest(volume=volume):
                frame = projective_cylinder(volume, liquid_bgr=body, top_bgr=top, bg_bottle=True, droplet=True)
                photo = cv2.imencode(".png", frame)[1].tobytes()
                reading = read_volume(photo, "cv")
                self.assertEqual(reading.status, "ok")
                self.assertAlmostEqual(reading.volume_ml, volume, delta=0.5)

    def test_cv_works_when_camera_lowered_below_liquid(self):
        for volume in (12.0, 25.0, 42.0):
            with self.subTest(volume=volume):
                frame = projective_cylinder(volume, horizon_ml=25.0, eps=0.05)
                photo = cv2.imencode(".png", frame)[1].tobytes()
                reading = read_volume(photo, "cv")
                self.assertEqual(reading.status, "ok")
                self.assertAlmostEqual(reading.volume_ml, volume, delta=0.5)

    def test_cv_endpoint_margins_and_out_of_range(self):
        frame_45 = projective_cylinder(4.5)
        r45 = read_volume(cv2.imencode(".png", frame_45)[1].tobytes(), "cv")
        self.assertEqual(r45.status, "ok")
        self.assertAlmostEqual(r45.volume_ml, 4.5, delta=0.5)

        frame_over = projective_cylinder(52.5)
        r_over = read_volume(cv2.imencode(".png", frame_over)[1].tobytes(), "cv")
        self.assertEqual((r_over.status, r_over.volume_ml), ("above_range", None))

        frame_empty = projective_cylinder(None)
        r_empty = read_volume(cv2.imencode(".png", frame_empty)[1].tobytes(), "cv")
        self.assertEqual((r_empty.status, r_empty.volume_ml), ("unreadable", None))

    def test_evaluate_and_debug_output(self):
        path = self.folder / "sample.png"
        cv2.imwrite(str(path), projective_cylinder(23.5))
        overlay = self.folder / "debug.png"
        reading = read_volume(path, "cv", debug_image=overlay)
        self.assertEqual(reading.status, "ok")
        self.assertTrue(overlay.is_file())
        manifest = self.folder / "samples.csv"
        manifest.write_text("image,reference_ml,color,pose\nsample.png,23.5,blue,free\n")
        report = evaluate(manifest, ["cv"])
        self.assertEqual(len(report["records"]), 1)
        self.assertLess(report["summary"]["cv"]["overall"]["mean_abs_error_ml"], 0.5)

    def test_gpt_preserves_bytes_and_waits_for_completion(self):
        client = Mock()
        original = cv2.imencode(".jpg", projective_cylinder(23.5))[1].tobytes()
        delta = SimpleNamespace(type="response.output_text.delta",
                                delta='{"status":"ok","volume_ml":23.5}')
        done = SimpleNamespace(type="response.completed", response=SimpleNamespace(output_text=None))
        client.responses.create.return_value = nullcontext([delta, done])
        self.assertEqual(read_volume(original, "gpt", client=client).volume_ml, 23.5)
        request = client.responses.create.call_args.kwargs
        prompt, image = request["input"][0]["content"]
        self.assertTrue(prompt["text"].isascii())
        self.assertEqual(base64.b64decode(image["image_url"].split(",", 1)[1]), original)
        self.assertEqual(request["reasoning"], {"effort": "xhigh"})
        self.assertTrue(request["stream"])
        self.assertFalse(request["store"])
        client.responses.create.return_value = nullcontext([delta])
        self.assertEqual(read_volume(original, "gpt", client=client).status, "api_error")
