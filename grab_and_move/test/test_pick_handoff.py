"""右侧抓瓶和空中交接。使用非标准瓶高和偏离托盘中线的交接点。"""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from grab_and_move.pick_motion import Measurement, TcpPose, move_to, pose_error
from grab_and_move.pick_plan import (
    Bottle, HandoffObservation, PlanError, Scene, Step, plan_receive, plan_transfer, right_release,
)
from grab_and_move.tools.preview_pick import mock_pose_planner, preview
from robot.errors import RobotError


def first(data):
    return {"choice": next(iter(data["choices"]))}


class HandoffTest(TestCase):
    def setUp(self):
        bottle = Bottle("yellow", (.05, -.08, .015), .03, .21)
        self.scene = Scene(1, bottle, (), .16, .18, .045, (-.4, .4, -.5, .5), (-.20, .04))
        self.plan = plan_transfer(self.scene, first, side="right")
        self.hold = self.plan.target(next(s for s in self.plan.steps if s.action == "translate"))
        fresh = replace(self.scene, capture_seq=11, target=replace(bottle, bottom_m=(-.198, .04, .165)))
        self.left = TcpPose((-.25, .2, .30), (0., 0., 0.))
        self.obs = HandoffObservation(fresh, self.left, self.hold, True, False, True, True)

    def test_right_lift_and_receive(self):
        self.assertEqual(self.plan.stage, "right_transfer")
        self.assertTrue(all(s.arm == "right" for s in self.plan.steps))
        self.assertGreater(self.plan.option.pitch_down_deg, 0)
        points = {s.action: s.tcp_m for s in self.plan.steps}
        self.assertNotIn("lower", points)
        self.assertAlmostEqual(points["trial"][2]-points["approach"][2], .02)
        self.assertAlmostEqual(points["lift"][2]-points["approach"][2], .15)
        self.assertEqual(points["translate"][:2], self.scene.front_xy_m)
        self.assertEqual(points["translate"][2], points["lift"][2])
        receive = plan_receive(self.plan, self.obs, first)
        self.assertEqual([s.action for s in receive.steps],
                         ["open", "pregrasp", "approach", "close", "verify_grip"])
        self.assertTrue(all(s.arm == "left" for s in receive.steps))
        tcp = receive.target(receive.steps[2])
        self.assertEqual(tcp.rpy_deg[:2], (0., 0.))
        self.assertEqual(tcp.tcp_m[:2], (-.198, .04))
        self.assertAlmostEqual(tcp.tcp_m[2], .165+.21/3)
        self.assertEqual(receive.steps[1].tcp_m[2], tcp.tcp_m[2])

    def test_no_receive_on_unverified_hold(self):
        select = Mock()
        with self.assertRaises(PlanError):
            plan_transfer(replace(self.scene, front_xy_m=None), select, side="right")
        for obs in (replace(self.obs, right_grip_verified=False), replace(self.obs, upright=False),
                    replace(self.obs, scene=self.scene), replace(self.obs, stationary=False),
                    replace(self.obs, right_pose=self.left)):
            with self.assertRaises(PlanError):
                plan_receive(self.plan, obs, select)
        select.assert_not_called()

    def test_blocked_transfer_and_detour_stop_before_selection(self):
        obstacle = Bottle("blue", (-.12, .04, .015), .03, .21)
        select = Mock()
        with self.assertRaisesRegex(PlanError, "邻瓶"):
            plan_transfer(replace(self.scene, others=(obstacle,)), select, side="right")
        select.assert_not_called()

    def test_release_requires_fresh_independent_feedback(self):
        receive = plan_receive(self.plan, self.obs, first)
        left = receive.target(receive.steps[2])
        fresh = replace(self.obs, left_pose=left, left_grip_verified=True,
                        scene=replace(self.obs.scene, capture_seq=17))
        self.assertEqual(right_release(receive, 16, fresh), Step("open", arm="right"))
        shifted = replace(fresh, right_pose=replace(self.hold, rpy_deg=(2., 35., 30.)))
        self.assertEqual(right_release(receive, 16, shifted), Step("open", arm="right"))
        for obs in (replace(fresh, left_grip_verified=False), replace(fresh, right_grip_verified=False),
                    replace(fresh, upright=False), replace(fresh, stationary=False),
                    replace(fresh, scene=replace(fresh.scene, capture_seq=16)),
                    replace(fresh, left_pose=self.left),
                    replace(fresh, left_pose=replace(left, rpy_deg=(0., 15., -30.)))):
            with self.assertRaises(PlanError):
                right_release(receive, 16, obs)

    def test_receive_requires_right_feedback_without_pose_drift_limit(self):
        now = Measurement(14, self.left, {}, "left", self.hold, True)
        goal = TcpPose((-.20, .20, .30), (0., 0., 0.))
        after = replace(now, capture_seq=15, pose=goal)
        shifted = replace(after, other_pose=replace(self.hold, rpy_deg=(2., 35., 30.)))
        self.assertEqual(move_to(now, goal, Mock(return_value=shifted), planner=mock_pose_planner,
                                 stage="receive", action="pregrasp", tolerance_m=.001, tolerance_deg=.2,
                                 right_hold_pose=self.hold), shifted)
        for bad in (replace(after, right_grip_verified=False), replace(after, other_pose=None),
                    replace(after, arm="right")):
            send = Mock(return_value=bad)
            with self.assertRaises(RobotError):
                move_to(now, goal, send, planner=mock_pose_planner, stage="receive", action="pregrasp",
                        tolerance_m=.001, tolerance_deg=.2, right_hold_pose=self.hold)
            send.assert_called_once()

    def test_each_arm_uses_own_feedback_and_replans(self):
        choose = Mock(side_effect=first)
        planner = Mock(side_effect=mock_pose_planner)
        result = preview(choose, planner=planner, side="right")
        self.assertEqual(result["held_arm"], "left")
        moves = [s["tcp_m"] for s in result["right_transfer"]["steps"] if s["action"] == "translate"]
        self.assertEqual([p[:2] for p in moves], [(.02, 0.), (-.20, 0.)])
        for point in moves:
            self.assertAlmostEqual(point[2], .015+.12+.15)
        self.assertEqual([call.args[0]["arm"] for call in choose.call_args_list], ["right", "left"])
        self.assertEqual([(s["arm"], s["action"]) for s in result["receive"]["steps"][-3:]],
                         [("left", "close"), ("left", "verify_grip"), ("right", "open")])
        calls = iter(planner.call_args_list)
        self.assertEqual([(s["arm"], s["action"]) for s in result["right_retreat"]["steps"]],
                         [("right", "retreat"), ("right", "close_empty")])
        for stage, arm in (("right_transfer", "right"), ("receive", "left"), ("right_retreat", "right")):
            current = TcpPose(**result[stage]["start"])
            for step in result[stage]["steps"]:
                for pose in step.get("targets", []):
                    request = next(calls).args[0]
                    self.assertEqual((request["stage"], request["arm"]), (stage, arm))
                    obs = request["observation"]
                    self.assertEqual(current, TcpPose(**obs["pose"]))
                    if arm == "left":
                        self.assertTrue(obs["right_grip_verified"])
                        self.assertEqual(obs["other_pose"], result["receive"]["right_hold_pose"])
                    if stage == "right_retreat":
                        self.assertFalse(obs["right_grip_verified"])
                        self.assertEqual(obs["other_pose"]["tcp_m"], result["receive"]["steps"][2]["tcp_m"])
                    target = TcpPose(**pose)
                    distance, angle = pose_error(current, target)
                    self.assertLessEqual(distance, .15)
                    self.assertLessEqual(angle, 20.)
                    current = target
        self.assertIsNone(next(calls, None))
