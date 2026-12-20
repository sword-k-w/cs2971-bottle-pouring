"""Offline geometry tests. No robot or archived observations required."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.x1_real_kinematics import validate_joint_path
from diagnostics.replay_self_collision import intersect
from safety.official_enclosures import LIFT_BOXES, MODEL, enclosures, frames
from safety.self_collision import CORNERS, REQUIRED, bounds, clearance, lift_parts

EXPORT = Path(__file__).resolve().parents[1]/"data/green-real-20261208/official-geometry.json"
MESH = Path(__file__).resolve().parents[1]/"data/ex001-model/geometry.json"


class SelfCollisionTests(unittest.TestCase):
    def test_rotated_boxes_and_vertical_separation(self):
        rotation = Rotation.from_euler("xyz", [.3, .6, .7]).as_matrix()
        box = CORNERS * [.1, .02, .05]
        for gap in (-.01, .019, .021, .04):
            other = box + [0, 0, .1 + gap]
            lo, hi = bounds(box @ rotation, other @ rotation)
            self.assertLessEqual(lo, max(gap, 0.) + 1e-9)
            self.assertGreaterEqual(hi, max(gap, 0.) - 1e-9)
            self.assertEqual(lo >= REQUIRED, gap >= REQUIRED)
        self.assertGreaterEqual(bounds(box, box+[0, 0, .14])[0], REQUIRED)

    def test_both_arms_clear_and_blocked(self):
        for side, sign in (("left", 1), ("right", -1)):
            safe = np.array([0., 1.5, -1.5, .5, 0., 0.])
            folded = np.array([sign*.35, .02, -.05, .06, 0., 0.])
            self.assertGreaterEqual(clearance(side, safe, .4, [0, 0])[0], REQUIRED)
            gap, link, other, upper = clearance(side, folded, .4, [0, 0])
            self.assertEqual((link, other), (side+"_arm_link3", "lift_link_column"))
            self.assertLess(upper, REQUIRED)
            ok, reason, _ = validate_joint_path(side, safe, folded, .4, 0, .756,
                                                 head_pitch_yaw_rad=[0, 0])
            self.assertFalse(ok)
            self.assertIn("3D clearance", reason)

    def test_recess_and_both_lift_parts(self):
        for height in (.332, .4, .50, .55):
            for side, sign in (("left", 1), ("right", -1)):
                near = [sign*.03, .02, -.05, .06, 0., 0.]
                body = dict(q_left=near, q_right=near, grip_left_rad=0., grip_right_rad=0.,
                            head_pitch_yaw_rad=[0., 0.], lift_m=height)
                self.assertGreaterEqual(clearance(side, near, height, [0, 0])[0], REQUIRED)
                self.assertFalse(intersect(body, side, near))
                for part, q in (("column", [sign*.35, .02, -.05, .06, 0., 0.]),
                                ("beam", [0., 3.3, -.04, 0., 0., 0.])):
                    gap, link, other, upper = clearance(side, q, height, [0, 0])
                    self.assertEqual((link, other), (side+"_arm_link3", "lift_link_"+part))
                    self.assertLess(upper, REQUIRED)
                    self.assertTrue(intersect(body, side, q))

    def test_lift_boxes_match_world_and_self_checks(self):
        body = dict(q_left=[0.]*6, q_right=[0.]*6, grip_left_rad=0., grip_right_rad=0.,
                    head_pitch_yaw_rad=[0., 0.], lift_m=.50)
        parts = dict(lift_parts(frames(body)))
        boxes = {name: (center, half, rot) for center, half, name, rot in enclosures(body)[1]
                 if name.startswith("lift_link")}
        self.assertEqual(set(boxes), {"lift_link_column", "lift_link_beam"})
        for name, (center, half, rot) in boxes.items():
            np.testing.assert_allclose(center + (CORNERS*half) @ rot.T, parts[name])
        # No single box should re-fill the two recesses.
        for y in (-.24, .24):
            p = [.17, y, .155]
            self.assertFalse(any(np.all(abs(p-c) <= h) for _, c, h in LIFT_BOXES))

    @unittest.skipUnless(EXPORT.exists(), "Local EX001 export absent")
    def test_full_lift_vertex_coverage(self):
        export = json.loads(EXPORT.read_text())
        self.assertEqual(export["joints"], MODEL["joints"])
        lift, = [o for o in export["colliders"] if o["link"] == "lift_link"]
        p = np.asarray(lift["points"])
        self.assertGreater(len(p), 0)
        inside = [np.all(abs(p-c) <= h+1e-10, axis=1) for _, c, h in LIFT_BOXES]
        self.assertTrue(np.logical_or.reduce(inside).all())

    @unittest.skipUnless(MESH.exists(), "Local EX001 mesh absent")
    def test_whole_faces_in_lift_boxes(self):
        export = json.loads(MESH.read_text())
        self.assertEqual(export["joints"], MODEL["joints"])
        lift, = [o for o in export["colliders"] if o["link"] == "lift_link"]
        points = np.asarray(lift["points"])
        counts = np.asarray(lift["faceVertexCounts"])
        ids = np.asarray(lift["faceVertexIndices"])
        self.assertGreaterEqual(counts.min(), 3)
        self.assertEqual(counts.sum(), len(ids))
        self.assertGreaterEqual(ids.min(), 0)
        self.assertLess(ids.max(), len(points))
        starts = counts.cumsum()-counts
        # All vertices of a given face must be in the SAME convex box.
        covered = np.zeros(len(counts), bool)
        for _, c, h in LIFT_BOXES:
            inside = np.all(abs(points-c) <= h+1e-10, axis=1)
            covered |= np.logical_and.reduceat(inside[ids], starts)
        self.assertTrue(covered.all())

    def test_invalid_feedback(self):
        with self.assertRaises(ValueError):
            clearance("left", [0.] * 6, np.nan, [0, 0])
