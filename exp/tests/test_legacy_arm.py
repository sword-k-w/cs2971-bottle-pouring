"""Archived single-arm regression checks. Never connect to hardware."""
import unittest
import numpy as np

from diagnostics.legacy_arm_20261208 import check_arm_safety, validate_joint_path
from diagnostics.replay_legacy_arm import DATA, december8, december14
from grasp.x1_real_kinematics import gripper_keypoints_in_base

OLD = DATA/"green-real-20261208"
NEW = DATA/"experiments/20261214-142535-green"


class LegacyArmTest(unittest.TestCase):
    def test_archived_proxy_and_sampling(self):
        for side, sign in (("left", 1), ("right", -1)):
            q = np.array([0., 1.5, -1.5, .5, 0., 0.])
            ok, _, pts = validate_joint_path(side, q, q+[0, 0, 0, 0, 0, .011], .4, 0., .75, .006)
            self.assertTrue(ok)
            self.assertEqual(len(pts), 2)
            folded = [sign*.11, .02, -.05, .06, 0., 0.]
            self.assertIn("elbow too close", check_arm_safety(side, folded, .4, 0., .75)[1])
            self.assertIn("too low", check_arm_safety(side, q, .4, 0., 2.)[1])
            x, y, z = gripper_keypoints_in_base(side, q, .4, 0.)["flange"]
            self.assertIn("near obstacle", check_arm_safety(
                side, q, .4, 0., .75, obstacles_xyr=[[x, y, .03, z]])[1])

    @unittest.skipUnless((OLD/"execution.jsonl").exists(), "Dec 8 local recording absent")
    def test_december8(self):
        rows = list(december8(OLD))
        self.assertEqual(len(rows), 15)
        for row in rows:
            self.assertEqual(row["legacy"], row["recorded"], row["tag"])
            self.assertLess(row["ik_position_difference_mm"], .001)

    @unittest.skipUnless((NEW/"refinement.json").exists(), "Dec 14 local recording absent")
    def test_december14(self):
        rows = list(december14(NEW))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertFalse(row["legacy"])
            self.assertRegex(row["legacy_reason"], r"^Step 1/\d+: elbow too close")
