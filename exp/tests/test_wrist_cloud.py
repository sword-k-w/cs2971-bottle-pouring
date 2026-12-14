"""Offline surface reconstruction and held-out validation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from diagnostics.wrist_cloud import evaluate, fuse, write_ply


def frame(points, grip=0.):
    xyz = np.asarray(points, float)
    return dict(points=xyz, grip=grip, transform=np.eye(4), overlap=xyz,
                residual=np.zeros(len(xyz), bool), rgb=np.zeros_like(xyz, dtype=np.uint8))


class WristCloudTests(unittest.TestCase):
    def test_independent_votes_and_outlier(self):
        a = frame([[.1, 0, 0]]*20 + [[0, 0, 0]])
        b = frame([[.001, 0, 0]])
        c = frame([[.002, 0, 0]])
        model = fuse([a, b, c])
        self.assertEqual(model["votes"].tolist(), [3])
        self.assertLess(model["xyz"][0, 0], .003)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"points.ply"
            write_ply(path, model)
            header, data = path.read_text().split("end_header\n")
            self.assertIn("element vertex 1\n", header)
            self.assertEqual(len(data.split()), 8)

    def test_pose_update_and_missing_overlap(self):
        a, b = frame([[0, 0, 0]]), frame([[0, 0, 0]])
        model = fuse([a, b])
        b["transform"][1, 3] = .03
        report = evaluate(model, b, a)
        self.assertEqual(report["overlap"]["within_5mm"], 1)
        self.assertEqual(report["overlap_without_pose_update"]["within_5mm"], 0)
        b["overlap"] = np.zeros((0, 3))
        self.assertEqual(evaluate(model, b, a)["overlap"], {"n": 0})

    def test_incompatible_frames(self):
        a, b = frame([[0, 0, 0]]), frame([[.2, 0, 0]])
        with self.assertRaisesRegex(ValueError, "repeatable"):
            fuse([a, b])
        b["grip"] = .5
        with self.assertRaisesRegex(ValueError, "jaw opening"):
            fuse([a, b])
        with self.assertRaisesRegex(ValueError, "jaw opening"):
            evaluate(fuse([a, a]), b, a)
