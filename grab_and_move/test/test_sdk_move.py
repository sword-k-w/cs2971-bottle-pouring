"""通过受监督的 X1 会话调用公开移动接口。全部使用内存中的设备。"""

from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move import HeldBottle, load_standard_route, move_base
from grab_and_move.console_feedback import CarryMonitor
from grab_and_move.test.test_live_compare import Rig
from grab_and_move.tracking import pose_error
from robot.errors import RobotError, StopUnconfirmed
from robot.tests.test_x1_runtime import FakeX1, build, make_round
from robot.x1_sdk import X1SdkConnection


class SdkMoveTests(TestCase):
    def setUp(self):
        self.rig = r = Rig()
        r.now = 101.
        r.p = load_standard_route("to_tray_2").start
        r._token = "fake"
        self.enterContext(patch("grab_and_move.route_execution.monotonic", lambda: r.now))
        self.enterContext(patch("grab_and_move.route_execution.sleep", r.sleep))
        self.conn = FakeX1(make_round())
        self.status = self.conn.round_data["start"]["msg"]
        self.status["energy"] = dict(has_power_fault=False, is_charging=False)
        sdk = NS(ChassisVelocity=NS, ChassisControlModeParam=NS, ChassisControlMode=NS(VELOCITY=2))

        def console(path, method, token, body):
            self.assertEqual((path, method, token), ("status", "GET", "fake"))
            return r._call(path, body)

        client = X1SdkConnection("offline", sdk=sdk, grpc=Mock(), x2robot=Mock(), console=console,
                                 clock=lambda: r.now)
        client._token = r._token
        client._stubs["chassis"] = r
        self.conn.velocity_base = Mock(wraps=client.velocity_base)
        self.conn.start_route = Mock(side_effect=AssertionError("unexpected odometry fallback"))

    def test_sdk_round_trip_on_one_lease(self):
        completed = []
        # The X1 fixture cannot confirm whole-robot stop on runtime teardown.
        with self.assertRaises(StopUnconfirmed), build(self.conn) as runtime:
            robot = runtime.grasp()
            for name in ("to_tray_2", "return_home"):
                move_base(robot, name)
                d, a = pose_error(self.rig.p, load_standard_route(name).goal)
                self.assertLessEqual(d, .02)
                self.assertLess(abs(a), .018)
                self.assertEqual(self.rig.commands[-1], (0., 0.))
                self.assertEqual(self.rig.mode, 1)
                completed.append(name)
        self.assertEqual(len(completed), 2)
        self.assertEqual([c.args[0] for c in self.conn.velocity_base.call_args_list], ["sdk", "sdk"])
        self.conn.start_route.assert_not_called()
        self.assertTrue(any(v > 0 for v,w in self.rig.commands))

    def test_wrong_start_and_blocked_path_prevent_mode_change(self):
        self.rig.p = load_standard_route("return_home").start
        with self.assertRaisesRegex(RobotError, "起点不符"), build(self.conn) as runtime:
            move_base(runtime.grasp(), "to_tray_2")
        self.status["motion"]["is_path_blocked"] = True
        with self.assertRaisesRegex(RobotError, "unverified_velocity_feedback"), build(self.conn) as runtime:
            move_base(runtime.grasp(), "return_home")
        self.assertNotIn("sdk_mode", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_route_requires_both_motion_flags_before_entering_mode(self):
        self.status["motion"].pop("is_navigating")
        with self.assertRaisesRegex(RobotError, "unverified_base"), build(self.conn) as runtime:
            move_base(runtime.grasp(), "to_tray_2")
        self.conn.velocity_base.assert_not_called()
        self.assertFalse(self.rig.commands)

    def test_stale_pose_stops_without_switching_transport(self):
        def interrupt(state):
            if any(v or w for v,w in self.rig.commands):
                self.rig.stale = True

        with self.assertRaisesRegex(RobotError, "stale_map_pose"), build(self.conn) as runtime:
            move_base(runtime.grasp(), "to_tray_2", on_sample=interrupt)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertEqual(self.rig.mode, 1)
        self.conn.start_route.assert_not_called()
        self.conn.velocity_base.assert_called_once()

    def test_carry_with_unknown_contact_drives_both_ways(self):
        completed, warnings = [], []
        carry = CarryMonitor("left", warnings.append)
        with self.assertRaises(StopUnconfirmed), build(self.conn) as runtime:
            robot = runtime.grasp()
            held = HeldBottle(robot.session_id, "red", "left", None, .543)
            for route in ("to_tray_2", "return_home"):
                move_base(robot, route, held=held, carry=carry)
                completed.append(route)
        self.assertEqual(len(completed), 2)
        self.assertEqual(len(warnings), 1)

    def test_disappearing_contact_stops_velocity(self):
        def drop(state):
            if any(v or w for v, w in self.rig.commands):
                self.status["execution"]["is_holding_object"] = None

        with self.assertRaisesRegex(RobotError, "持物反馈丢失"), build(self.conn) as runtime:
            robot = runtime.grasp()
            self.status["execution"]["is_holding_object"] = True
            held = HeldBottle(robot.session_id, "red", "left", None, .543)
            move_base(robot, "to_tray_2", held=held, on_sample=drop)
        self.assertEqual(self.rig.commands[-1], (0., 0.))

    def test_lost_bottle_aborts_velocity_loop(self):
        def release(state):
            if any(v or w for v,w in self.rig.commands):
                self.status["execution"]["is_holding_object"] = False

        with self.assertRaisesRegex(RobotError, "grip_changed"), build(self.conn) as runtime:
            robot = runtime.grasp()
            self.status["execution"]["is_holding_object"] = True
            opening = robot.get_state(timeout_s=1).grippers["left"].opening_rad
            held = HeldBottle(robot.session_id, "blue", "left", (0, 0, 0), opening)
            move_base(robot, "to_tray_2", held=held, on_sample=release)
        self.assertTrue(any(v or w for v,w in self.rig.commands))
        self.assertEqual(self.rig.commands[-1], (0., 0.))
