import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

from perception.target_selector import HUES, localize, partial_neighbors, proposals
from planners import rule
from planners.base import validate
from tasks.live import move_segment


POSE = dict(arm="left", xyz_m=[.6, .2, .87], zyx_deg=[0, 35, 0])


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(stage="grasp", arm="auto", regrasp_ratio=1/3,
                      frame="chassis_base_link", target="green",
                      task=dict(placement_clearance_m=.1, cylinder_gap_m=.05, mouth_height_diff_m=.03),
                      bottle=dict(center_xy_m=[.6, .2], support_z_m=.76, height_m=.12, radius_m=.03),
                      scene=dict(table_z_m=.75, obstacles_xyr_top_m=[]))

    def test_colors(self):
        for color, hue in zip(("green", "yellow", "red", "red", "blue"), (60, 25, 1, 177, 112)):
            im = np.zeros((300, 300, 3), np.uint8)
            im[150:210, 90:150] = [hue, 200, 170]
            im = cv2.cvtColor(im, cv2.COLOR_HSV2BGR)
            self.assertEqual([k for k in HUES if list(proposals(im, k))], [color])

    def test_partial_neighbor_needs_two_caps_and_coincident_color(self):
        from grasp.x1_real_kinematics import HeadRGBDMapper
        mapper = HeadRGBDMapper()
        pose = (.40, 0., 0.)
        image = np.zeros((mapper.rgb_h, mapper.rgb_w, 3), np.uint8)
        def cap(x, y):
            return np.array([[x+i, y+j, .89] for i in (-.01, 0, .01)
                             for j in (-.02, -.01, 0., .01, .02)])
        front, back = cap(.72, .08), cap(.84, .096)
        def matches(points):
            uv = mapper.project_base_to_rgb(points, *pose)
            return list(partial_neighbors(image, uv, points, mapper, pose, .763, "yellow"))
        both = np.vstack([front, back])
        self.assertFalse(matches(both))
        image[345:390, 570:586] = (0, 220, 220)
        self.assertFalse(matches(back))
        self.assertFalse(matches(np.vstack([front, cap(.84, -.096)])))
        self.assertEqual(len(matches(both)), 1)
        with patch("perception.target_selector.partial_neighbors") as fallback, \
                patch("perception.target_selector.HeadRGBDMapper", return_value=mapper):
            state = dict(lift_m=.40, head_pitch_yaw_rad=[0.,0.])
            depth = np.zeros((200,320), np.uint16)
            for color, opt in (("green", True), ("yellow", False)):
                with self.assertRaisesRegex(ValueError, "0 plausible"):
                    localize(image, depth, state, .763, color, partial_neighbor=opt)
            fallback.assert_not_called()

    def test_stages(self):
        self.c["stage"] = "regrasp"
        p = next(rule.candidates(self.c))
        self.assertAlmostEqual(p["xyz_m"][2], .8)
        self.assertEqual(p["zyx_deg"], [0, 0, 0])
        self.c["scene"].update(pinch_offset_m=[0, 0, .04], held_zyx_deg=[0, 0, 0],
                               tray_bounds_xy_m=[0, 0, .5, .5],
                               free_table_xyz_m=[[.6, .2, .75], [.7, .2, .75]],
                               cylinder_xy_rim_radius_m=[.8, .1, .9, .04],
                               tray_edge_xy_m=[0, 0, 1, 0], standoff_m=.4)
        self.c["stage"] = "place"
        self.assertEqual(next(rule.candidates(self.c))["xyz_m"], [.7, .2, .79])
        self.c["stage"] = "hover"
        np.testing.assert_allclose(next(rule.candidates(self.c))["xyz_m"], [.8, .22, .85])
        self.c["stage"] = "dock"
        self.assertEqual(next(rule.candidates(self.c))["base_xy_yaw_deg"], [.5, -.4, 90])

    def test_bad_plan(self):
        for p in [dict(POSE, arm="other"), dict(POSE, xyz_m=[1, 1, float("nan")]),
                  dict(POSE, zyx_deg=[1, 2]), dict(POSE, execute=True)]:
            with self.assertRaises(ValueError):
                validate(p, self.c)
        with self.assertRaises(ValueError):
            validate(POSE, dict(self.c, arm="right"))

    @patch.dict("sys.modules", {"x2robot.sdk": Mock()})
    @patch("tasks.live.time.sleep")
    @patch("tasks.live.validate_joint_path")
    @patch("tasks.live.check_real", return_value=dict(passed=True, q_goal=[0]*6))
    def test_empty_arm_refresh_discards_remaining_steps(self, ik, path, sleep):
        path.return_value = True, "ok", [np.zeros(6)] * 4
        for clear in (True, False):
            ctrl, guard = Mock(q_right_hold=None), Mock(payload=None)
            for arm in (ctrl.robot.left_arm, ctrl.robot.right_arm):
                arm.set_joint_positions.return_value.is_success = True
            guard.read.return_value = dict(q_left=[0]*6, q_right=[0]*6, lift_m=.4,
                                           grip_left_rad=.3, grip_right_rad=.5)
            guard.approve_path.return_value = guard.approve_step.return_value = True
            guard.empty_arm_refresh_due.side_effect = [False, True]
            if clear:
                guard.review_empty_endpoint.return_value = guard.read.return_value
                result = move_segment(ctrl, self.c, POSE, supervisor=guard)
                self.assertIn("replan_reason", result)
                self.assertIn("xyz_m", result)
            else:
                guard.review_empty_endpoint.side_effect = RuntimeError("unclear")
                with self.assertRaisesRegex(RuntimeError, "unclear"):
                    move_segment(ctrl, self.c, POSE, supervisor=guard)
            self.assertEqual(ctrl.robot.left_arm.set_joint_positions.call_count, 2)
            guard.stop.assert_called()
            guard.review_empty_endpoint.assert_called_once_with("left")
            guard.verify_result.assert_not_called()

    @patch.dict("sys.modules", {"x2robot.sdk": Mock()})
    @patch("tasks.live.time.sleep")
    @patch("tasks.live.validate_joint_path")
    @patch("tasks.live.check_real")
    def test_supervised_segment(self, ik, path, sleep):
        ik.return_value = dict(passed=True, q_goal=[0]*6)
        path.return_value = True, "ok", [np.zeros(6)]
        ctrl, guard = Mock(q_right_hold=None), Mock()
        for arm in (ctrl.robot.left_arm, ctrl.robot.right_arm):
            arm.set_joint_positions.return_value.is_success = True
        guard.read.return_value = dict(q_left=[0]*6, q_right=[0]*6, lift_m=.4,
                                       grip_left_rad=.3, grip_right_rad=.5)
        guard.approve_path.return_value = False
        with self.assertRaises(RuntimeError):
            move_segment(ctrl, self.c, POSE, supervisor=guard)
        ctrl.robot.left_arm.set_joint_positions.assert_not_called()
        guard.approve_path.return_value = guard.approve_step.return_value = guard.verify_result.return_value = True
        for side in ("left", "right"):
            move_segment(ctrl, self.c, dict(POSE, arm=side), supervisor=guard)
        guard.verify_result.return_value = False
        guard.payload = None
        guard.review_empty_endpoint.return_value = guard.read.return_value
        result = move_segment(ctrl, self.c, POSE, supervisor=guard)
        self.assertIn("replan_reason", result)
        guard.review_empty_endpoint.assert_called_once_with("left")
        guard.payload = {"arm": "left"}
        with self.assertRaisesRegex(RuntimeError, "loaded target"):
            move_segment(ctrl, self.c, POSE, supervisor=guard)
        guard.review_empty_endpoint.assert_called_once()
        guard.stop.assert_called_once()
        guard.stop.reset_mock()
        guard.approve_step.return_value = False
        with self.assertRaises(RuntimeError):
            move_segment(ctrl, self.c, POSE, supervisor=guard)
        guard.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
