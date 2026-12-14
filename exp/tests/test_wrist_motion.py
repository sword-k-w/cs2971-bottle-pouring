"""Diagnostics never authorize motion or modify observed surfaces."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from diagnostics.wrist_motion import audit, compare, depth_evidence, predict
from tasks.run import main


class WristMotionTests(unittest.TestCase):
    def test_articulation_and_static_control(self):
        base, finger = "left_arm_gripper_base_link", "left_arm_gripper_left_link"
        old, new = ({k: np.eye(4) for k in (base, finger)} for _ in range(2))
        new[base][0, 3] = new[finger][0, 3] = .1
        new[finger][1, 3] = .05
        xyz = np.array([[0., 0., 0.], [.13, 0., 0.]])
        model = dict(old=old, base=base, xyz=xyz, owners=np.array([base, finger]),
                     ambiguous=np.array([False, False]), residual=np.array([False, True]))
        moved, rigid = predict(model, new)
        np.testing.assert_allclose(moved, [[.1, 0, 0], [.23, .05, 0]])
        np.testing.assert_allclose(rigid[1], [.23, 0, 0])
        residual, result = compare(model, new, cKDTree(moved), moved[1:])
        np.testing.assert_allclose(residual, moved[1:])
        self.assertEqual(result["separated_fingers"], dict(n=1, articulated=1, flange_only=0, chassis_fixed=0))
        self.assertEqual(result["observed_overlap"], dict(n=1, articulated=1, chassis_fixed=0))
        model["ambiguous"][1] = True
        _, result = compare(model, new, cKDTree(xyz), moved[:0])
        self.assertEqual(result["separated_fingers"]["n"], 0)
        self.assertEqual(result["observed_overlap"], dict(n=0))
        self.assertEqual(result["separated_residual"]["chassis_fixed"], 1)
        self.assertEqual(result["separated_residual"]["articulated"], 0)

    @patch("diagnostics.wrist_motion.head_optical_tfs", return_value=(None, np.eye(4), None))
    def test_ray_evidence(self, _):
        from types import SimpleNamespace
        mapper = SimpleNamespace(K_depth=np.eye(3), D_depth=np.zeros(5), calib_dir=None)
        obs = dict(depth=np.array([[0, 900, 1000, 1100]], np.uint16),
                   body=dict(lift_m=.4, head_pitch_yaw_rad=[0., 0.]))
        points = np.array([[i, 0., 1.] for i in range(5)] + [[0., 0., -1.]])
        self.assertEqual(depth_evidence(points, obs, mapper),
                         dict(n=6, outside=2, missing=1, nearer=1, consistent=1, farther=1))

    @patch("diagnostics.wrist_motion.observe", return_value=dict(depth_id="same"))
    @patch("diagnostics.wrist_motion.attach")
    @patch("diagnostics.wrist_motion.fuse")
    @patch("diagnostics.wrist_motion.training_frames",
           return_value=({}, [dict(depth_id="same", body={}, left=dict(grip=0), right=dict(grip=0))]))
    def test_training_frame_is_not_a_validation_frame(self, *_):
        with self.assertRaisesRegex(ValueError, "training depth"):
            audit(None, [None], None)

    def test_cli_is_read_only(self):
        for source in (["--live", "localhost:50051", "--execute"], ["--observation", "obs"]):
            with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                main([*source, "--wrist-audit", "manifest"])
            self.assertIn("requires read-only", errors.getvalue())
