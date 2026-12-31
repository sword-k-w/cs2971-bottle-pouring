"""验证每次运动前基于新观测单独规划。所有 API 和设备反馈均为本地替身。"""

from dataclasses import asdict
from unittest import TestCase
from unittest.mock import Mock

from grab_and_move.pick_motion import Measurement, TcpPose, move_to, pose_error
from grab_and_move.tools.preview_pick import mock_pose_planner, preview
from robot.errors import RobotError


ZERO = (0., 0., 0.)
START = Measurement(4, TcpPose(ZERO, ZERO), {})
GOAL = TcpPose((.24, 0., 0.), (0., 35., 0.))


def run(planner, send, goal=GOAL, action="pregrasp", max_rounds=12):
    return move_to(START, goal, send, planner=planner, stage="transfer", action=action,
                   tolerance_m=.002, tolerance_deg=.5, max_rounds=max_rounds)


class PickMotionTest(TestCase):
    def test_next_request_uses_actual_measurement(self):
        calls = []
        first = TcpPose((.12, .018, 0.), (0., 18., 0.))
        measured = Measurement(7, TcpPose((.119, .018, 0.), (0., 17.8, 0.)), {"frame": "new"})

        def plan(request):
            calls.append("plan")
            if len(calls) == 1:
                self.assertEqual(request["observation"], asdict(START))
                return dict(capture_seq=4, **asdict(first))
            self.assertEqual(request["observation"], asdict(measured))
            self.assertEqual(request["previous_target"], asdict(first))
            self.assertEqual(request["goal"], asdict(GOAL))
            return dict(capture_seq=7, **asdict(GOAL))

        def send(target):
            calls.append("execute")
            if len(calls) == 2:
                self.assertEqual(target, first)
                return measured
            self.assertEqual(target, GOAL)
            return Measurement(8, target, {})

        self.assertEqual(run(plan, send, max_rounds=2).pose, GOAL)
        self.assertEqual(calls, ["plan", "execute", "plan", "execute"])

    def test_even_one_step_calls_model(self):
        goal = TcpPose((.12, .09, 0.), (0., 20., 0.))
        plan = Mock(return_value=dict(capture_seq=4, **asdict(goal)))
        send = Mock(return_value=Measurement(5, goal, {}))
        run(plan, send, goal)
        plan.assert_called_once()
        send.assert_called_once_with(goal)

    def test_invalid_proposal_never_sent(self):
        for reply in (
            dict(capture_seq=3, tcp_m=(.10, 0., 0.), rpy_deg=ZERO),
            dict(capture_seq=4, tcp_m=(.12, .12, 0.), rpy_deg=ZERO),
            dict(capture_seq=4, tcp_m=ZERO, rpy_deg=(16., 16., 0.)),
            dict(capture_seq=4, tcp_m=(.1, 0., 0.), rpy_deg=ZERO, speed=1),
            dict(capture_seq=4, tcp_m=(.1, 0., 0.), rpy_deg=(0., 360., 0.)),
            dict(capture_seq=4, tcp_m=(True, 0., 0.), rpy_deg=ZERO),
            dict(capture_seq=4, tcp_m=(float("nan"), 0., 0.), rpy_deg=ZERO),
            dict(capture_seq=4, tcp_m=ZERO, rpy_deg=ZERO),
            dict(capture_seq=4, tcp_m=(-.1, 0., 0.), rpy_deg=ZERO),
            {"targets": []}, None,
        ):
            send = Mock()
            with self.subTest(reply=reply), self.assertRaises(RobotError):
                run(Mock(return_value=reply), send)
            send.assert_not_called()

    def test_sideways_lift_rejected(self):
        send = Mock()
        reply = dict(capture_seq=4, tcp_m=(.02, 0., .05), rpy_deg=ZERO)
        start = Measurement(4, START.pose, {}, arm="right", grip_verified=True)
        with self.assertRaisesRegex(RobotError, "偏离当前动作路径"):
            move_to(start, TcpPose((0., 0., .1), ZERO), send, planner=Mock(return_value=reply),
                    stage="transfer", action="lift", tolerance_m=.002, tolerance_deg=.5)
        send.assert_not_called()

    def test_no_retry_after_unconfirmed_or_stale_feedback(self):
        target = TcpPose((.1, 0., 0.), ZERO)
        for result in (None, Measurement(4, target, {}), Measurement(5, START.pose, {}), TimeoutError()):
            plan = Mock(return_value=dict(capture_seq=4, **asdict(target)))
            send = Mock(side_effect=[result])
            with self.assertRaises((RobotError, TimeoutError)):
                run(plan, send)
            plan.assert_called_once()
            send.assert_called_once_with(target)

    def test_no_extra_call_or_local_fallback(self):
        plan, send = Mock(side_effect=TimeoutError()), Mock()
        self.assertEqual(run(plan, send, START.pose), START)
        plan.assert_not_called()
        with self.assertRaises(TimeoutError):
            run(plan, send)
        send.assert_not_called()

    def test_round_budget(self):
        pose = TcpPose((.01, 0., 0.), ZERO)
        plan = Mock(return_value=dict(capture_seq=4, **asdict(pose)))
        with self.assertRaisesRegex(RobotError, "轮次"):
            run(plan, Mock(return_value=Measurement(5, pose, {})), max_rounds=1)
        plan.assert_called_once()

    def test_shortest_rotation(self):
        self.assertAlmostEqual(pose_error(TcpPose(ZERO, (0., 0., 179.)),
                                          TcpPose(ZERO, (0., 0., -179.)))[1], 2.)
        self.assertAlmostEqual(pose_error(TcpPose(ZERO, (10., 90., 0.)),
                                          TcpPose(ZERO, (10., 90., 40.)))[1], 40.)

    def test_offline_preview_one_request_per_move(self):
        requests = []
        def respond(data):
            requests.append(data)
            return mock_pose_planner(data)

        demo = preview(lambda data: {"choice": next(iter(data["choices"]))}, planner=respond)
        moves = [(stage, step["action"], pose) for stage in ("transfer", "regrasp")
                 for step in demo[stage]["steps"] for pose in step.get("targets", [])]
        self.assertGreater(len(moves), 11)
        self.assertEqual(len(requests), len(moves))
        seq = 0
        pose = TcpPose(**demo["transfer"]["start"])
        for (stage, action, target), req in zip(moves, requests, strict=True):
            self.assertEqual((req["stage"], req["action"]), (stage, action))
            before = req["observation"]
            self.assertGreater(before["capture_seq"], seq)
            seq = before["capture_seq"]
            self.assertEqual(before["scene"]["capture_seq"], seq)
            self.assertEqual(before["pose"], asdict(pose))
            self.assertEqual(set(target), {"tcp_m", "rpy_deg"})
            delta, angle = pose_error(pose, TcpPose(**target))
            self.assertLessEqual(delta, .15)
            self.assertLessEqual(angle, 20.)
            pose = TcpPose(**target)
