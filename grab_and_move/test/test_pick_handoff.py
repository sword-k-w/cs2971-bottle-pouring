"""同侧桌面重抓的离线几何回归。"""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from grab_and_move.pick_motion import Measurement, TcpPose, move_to
from grab_and_move.pick_plan import Bottle, Scene, PlanError, plan_transfer
from grab_and_move.tools.preview_pick import mock_pose_planner, preview
from robot.errors import RobotError


class TableTransferTest(TestCase):
    def test_mirrored_transfer_and_regrasp(self):
        for side, sign in (("right", -1), ("left", 1)):
            select = Mock(side_effect=lambda data: {"choice": next(iter(data["choices"]))})
            result = preview(select, planner=mock_pose_planner, side=side)
            self.assertEqual(result["held_arm"], side)
            self.assertEqual([c.args[0]["arm"] for c in select.call_args_list], [side, side])
            transfer = result["transfer"]
            self.assertGreaterEqual(sign*transfer["option"]["landing_m"][1], .18+.03+.07)
            self.assertEqual([s["action"] for s in transfer["steps"]][-4:],
                             ["verify_support", "open", "retreat", "reobserve"])
            for phase in ("transfer", "regrasp"):
                self.assertTrue(all(s["arm"] == side for s in result[phase]["steps"]))

    def test_no_room_on_right_cannot_use_left_table(self):
        scene = Scene(1, Bottle("red", (0., -.07, .01), .03, .18), (),
                      .18, .16, .05, (-.4, .4, -.28, .5))
        select = Mock()
        with self.assertRaises(PlanError):
            plan_transfer(scene, select, side="right")
        select.assert_not_called()

    def test_right_lift_rejects_unverified_or_wrong_feedback(self):
        pose = TcpPose((0., 0., 0.), (0., 0., 0.))
        goal = replace(pose, tcp_m=(0., 0., .1))
        start = Measurement(1, pose, {}, "right", grip_verified=True)
        for sample in (replace(start, arm="left"), replace(start, grip_verified=False)):
            with self.assertRaises(RobotError):
                move_to(start, goal, lambda target: replace(sample, pose=target, capture_seq=2),
                        planner=mock_pose_planner, stage="transfer", action="lift",
                        tolerance_m=.001, tolerance_deg=.2)
