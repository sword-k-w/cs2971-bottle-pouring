"""Fake chassis and console responses only. Never create a channel or HTTP connection."""

from math import cos, sin
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from robot.errors import RobotError, StateReadError, StopUnconfirmed
from robot.x1_sdk import X1SdkConnection


class VelocityTransportTests(TestCase):
    def setUp(self):
        self.now = 100.
        self.status = dict(time=100., mine=True, connected=True, estopped=False,
                           drive=dict(enabled=False, active=False))
        self.pose = dict(header=dict(frame_id="map", stamp=dict(sec=100, nanosec=0)),
                         pose=dict(position=dict(x=1., y=2.),
                                   orientation=dict(x=0., y=0., z=sin(.3), w=cos(.3))))
        self.calls = []
        self.rejected = set()
        self.mode = 1
        self.chassis = Mock()
        self.chassis.get_pose_stream.side_effect = self.stream
        self.chassis.get_control_mode.side_effect = lambda timeout: NS(mode=self.mode)
        self.chassis.set_control_mode.side_effect = self.set_mode
        self.chassis.set_velocity.return_value = NS(is_success=True)
        sdk = NS(ChassisControlModeParam=NS, ChassisControlMode=NS(VELOCITY=2), ChassisVelocity=NS)
        self.conn = X1SdkConnection("offline", console=self.console, sdk=sdk, grpc=Mock(),
                                    x2robot=Mock(), clock=lambda: self.now)
        self.conn._stubs["chassis"] = self.chassis
        self.conn._token = "test"
        self.check = Mock(return_value=None)

    def console(self, path, method, token, body):
        self.assertEqual(token, "test")
        self.calls.append((path, body))
        if path in self.rejected:
            return {"ok": False}
        if path == "status":
            return self.status
        if path == "rpc":
            self.assertEqual(body, {"key": "ChassisController/GetPoseStream", "data": {}})
            return self.pose
        if path in ("drive/enable", "drive/disable"):
            self.status["drive"]["enabled"] = path == "drive/enable"
        return {"ok": True}

    def set_mode(self, request, timeout):
        self.mode = request.mode
        return NS(is_success=True)

    def stream(self, timeout):
        raw = self.pose
        yield NS(header=NS(frame_id=raw["header"]["frame_id"], stamp=NS(**raw["header"]["stamp"])),
                 pose=NS(position=NS(**raw["pose"]["position"]), orientation=NS(**raw["pose"]["orientation"])))

    def backend(self, kind):
        return self.conn.velocity_base(kind, check=self.check)

    def test_identical_pose_and_commands(self):
        for kind in ("sdk", "console"):
            base = self.backend(kind)
            with self.assertRaises(RobotError):
                base.set_base_velocity(.05, .1)
            with base.velocity_mode():
                p = base.get_map_pose()
                self.assertAlmostEqual(p.yaw_rad, .6)
                self.assertEqual((p.x_m, p.y_m, p.stamp_ns), (1., 2., 100000000000))
                base.set_base_velocity(.05, -.12)
                base.stop_base()
            self.assertFalse(self.status["drive"]["enabled"])
            self.assertEqual(self.mode, 1)
        self.assertEqual([(c.args[0].vel_x, c.args[0].vel_y, c.args[0].vel_yaw)
                          for c in self.chassis.set_velocity.call_args_list],
                         [(0., 0., 0.), (.05, 0., -.12), (0., 0., 0.), (0., 0., 0.)])
        self.assertEqual([b for k,b in self.calls if k == "drive"],
                         [{"x": x, "yaw": w} for x, w in [(0.,0.), (.05,-.12), (0.,0.), (0.,0.)]])

    def test_stale_or_wrong_map_feedback(self):
        for kind in ("sdk", "console"):
            self.pose["header"].update(frame_id="map", stamp=dict(sec=100, nanosec=0))
            with self.backend(kind).velocity_mode() as base:
                base.get_map_pose()
                for frame, sec in (("map",100), ("odom",100), ("map",97), ("map",102)):
                    self.pose["header"].update(frame_id=frame, stamp=dict(sec=sec, nanosec=0))
                    with self.assertRaises(StateReadError):
                        base.get_map_pose()
                    with self.assertRaises(StateReadError):
                        base.set_base_velocity(.05, .01)

    def test_fresh_pose_used_once_and_expires(self):
        for kind in ("sdk", "console"):
            self.pose["header"]["stamp"]["nanosec"] = 0
            with self.backend(kind).velocity_mode() as base:
                base.get_map_pose()
                base.set_base_velocity(.05, 0)
                with self.assertRaises(StateReadError):
                    base.set_base_velocity(.05, 0)
                self.pose["header"]["stamp"]["nanosec"] = 1
                base.get_map_pose()
                self.now += .21
                with self.assertRaises(StateReadError):
                    base.set_base_velocity(.05, 0)

    def test_command_refusal_and_stop_on_error(self):
        with self.assertRaises(RuntimeError):
            with self.backend("console").velocity_mode() as base:
                for v,w in [(.2,0.),(-.1,0.),(.05,.3),(float("nan"),0.)]:
                    with self.assertRaises(RobotError):
                        base.set_base_velocity(v,w)
                base.get_map_pose()
                base.set_base_velocity(.05, 0.)
                raise RuntimeError("controller failed")
        self.assertEqual(self.calls[-2:], [("drive", {"x":0., "yaw":0.}), ("drive/disable", {})])

    def test_authority_required_and_no_fallback(self):
        with self.assertRaises(ValueError):
            self.backend("automatic")
        with self.backend("sdk").velocity_mode() as base:
            base.get_map_pose()
            self.conn._stop_sent = True
            with self.assertRaises(RobotError):
                base.set_base_velocity(.05, 0.)
        self.assertFalse(any(k.startswith("drive") for k, _ in self.calls))
        self.conn._token = None
        for kind in ("sdk", "console"):
            with self.assertRaises(RobotError):
                self.backend(kind)

    def test_rejected_stop_uses_independent_stop(self):
        with self.assertRaises(StopUnconfirmed):
            with self.backend("console").velocity_mode():
                self.rejected.add("drive")
        self.assertIn(("stop", {}), self.calls)
        self.chassis.set_velocity.assert_not_called()

    def test_failed_setup_never_drives(self):
        self.rejected.add("drive/enable")
        with self.assertRaises(RobotError):
            with self.backend("console").velocity_mode():
                self.fail("enable failed")
        self.assertNotIn("drive", [path for path, _ in self.calls])
        self.assertIn(("stop", {}), self.calls)
        self.chassis.set_control_mode.return_value = NS(is_success=False)
        self.chassis.set_control_mode.side_effect = None
        with self.assertRaises(RobotError):
            with self.backend("sdk").velocity_mode():
                self.fail("mode rejected")
        self.chassis.set_velocity.assert_not_called()

    def test_rejected_sdk_write_exits_with_zero(self):
        self.chassis.set_velocity.side_effect = [
            NS(is_success=True), NS(is_success=False), NS(is_success=True)
        ]
        with self.assertRaisesRegex(RobotError, "velocity_rejected"):
            with self.backend("sdk").velocity_mode() as base:
                base.get_map_pose()
                base.set_base_velocity(.08, .12)
        last = self.chassis.set_velocity.call_args.args[0]
        self.assertEqual((last.vel_x, last.vel_yaw), (0., 0.))
        self.assertFalse(any(k.startswith("drive") for k, _ in self.calls))

    def test_invalid_console_pose_aborts_and_requests_zero(self):
        with self.assertRaises(StateReadError):
            with self.backend("console").velocity_mode() as base:
                base.get_map_pose()
                base.set_base_velocity(.05, .1)
                self.pose["pose"]["position"]["x"] = float("nan")
                self.pose["header"]["stamp"]["nanosec"] = 1
                base.get_map_pose()
        self.assertEqual(self.calls[-2:], [("drive", {"x": 0., "yaw": 0.}), ("drive/disable", {})])
