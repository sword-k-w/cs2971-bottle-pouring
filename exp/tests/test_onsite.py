"""Hardware-free regression tests for the reusable onsite host."""
from contextlib import nullcontext
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from execution.console_lease import ConsoleLease
from execution.live import launch, site_config
from execution.supervisor import Supervisor, check_status
from navigation import navigation as nav
from navigation.plan_exit import plan_exit, swept
from navigation.station_motion import Blocked, Scene, upright
from planners.codex import action
from safety.official_enclosures import enclosures
from tasks.run import settings

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = [-3, -3, -.2, 3, 3, 3]
STATUS = dict(motion=dict(is_moving=False, is_navigating=False), health=dict(active_error_count=0),
              execution=dict(control_owner=None), safety=dict(emergency_stop_active=False, fault_alerts=[]))


def body():
    return dict(q_left=[0, 1, -1, 0, 0, 0], q_right=[0, 1, -1, 0, 0, 0],
                grip_left_rad=.4, grip_right_rad=.4, lift_m=.5, head_pitch_yaw_rad=[0, 0])


class Onsite(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.site = dict(max_age_s=10, margin_m=.02, verified_bounds_m=BOUNDS, support_z_m=.76,
                         views_rad=[[0., 0.]], table_z_m=.75)
        self.c = Mock()
        self.c.check_health.return_value = STATUS
        self.c.read_live_joints_and_body.side_effect = body
        self.g = Supervisor(self.c, Mock(), self.site, Mock())

    def test_pose_feedback_returns_builtin_bool_and_checks_both_limits(self):
        plan = dict(xyz_m=[0., 0., 1.], zyx_deg=[0., 0., 0.])
        for distance, angle, expected in ((.009, 2.9, True), (.01, 0., False),
                                          (0., 3.1, False), (float("nan"), 0., False)):
            with self.subTest(distance=distance, angle=angle):
                result = dict(xyz_m=[distance, 0., 1.], zyx_deg=[0., angle, 0.])
                self.assertIs(self.g.verify_result(plan, result), expected)

    def test_lease_conflict_and_cleanup(self):
        lease = ConsoleLease("localhost", 8088, Mock())
        lease.call = Mock(return_value={"owned": True})
        with self.assertRaises(RuntimeError):
            with lease:
                self.fail()
        lease.call.assert_called_once_with("status")
        lease.call = Mock(side_effect=[dict(owned=False, connected=True, estopped=False),
                                       dict(token="test", recovery_only=True), {}])
        with self.assertRaises(RuntimeError):
            with lease:
                self.fail()
        lease.call.assert_called_with("control/release", True)
        self.assertIsNone(lease.token)

    def test_preflight_only(self):
        args = SimpleNamespace(live="test:123", console_port=8088, execute=False, calibration=None, bbox=None)
        self.c.capture_step_observation.return_value = dict(body=body(), step_dir="preflight")
        with patch("execution.live.new_run", return_value=self.out), patch("execution.live.exclusive",
                return_value=nullcontext()), patch("execution.live.X1RealGraspController", return_value=self.c), \
                patch("execution.live.ConsoleLease") as lease, patch("execution.live.nav.odom", return_value=np.zeros(3)), \
                patch("sys.stdout", io.StringIO()):
            self.assertEqual(launch(args, *settings()), 0)
            lease.return_value.available.assert_called_once()
            lease.return_value.__enter__.assert_not_called()
        self.c.enable_joint_sdk.assert_not_called()
        self.c.robot.chassis.set_velocity.assert_not_called()
        self.assertTrue((self.out/"preflight.json").exists())

    def test_bad_site(self):
        with self.assertRaises(ValueError):
            site_config(ROOT/"configs/site.example.yaml", "test:123")
        local = self.out/"site.yaml"
        local.write_text(yaml.safe_dump(dict(self.site, server="test:123")))
        with self.assertRaises(ValueError):
            site_config(local, "test:123")

    def test_faults(self):
        historical = dict(STATUS["safety"], component_health={"left_gripper": "error"})
        self.assertEqual(check_status(dict(STATUS, safety=historical)), {"left_gripper"})
        for extra in [dict(emergency_stop_active=True), dict(fault_alerts=["contact"]),
                      dict(component_health={"right_arm": "error"})]:
            with self.assertRaises(RuntimeError):
                check_status(dict(STATUS, safety=dict(historical, **extra)))

    def test_right_payload(self):
        b = body()
        payload = dict(arm="right", grip=.4, height=.13, radius=.03, offset=.04, axis_local=[0, 0, 1])
        balls, boxes = enclosures(b, payload)
        self.assertEqual(len(boxes), 48)
        self.assertTrue(all(p[1] < 0 for p, _, name in balls if name == "bottle"))
        upright(b, payload)
        with self.assertRaises(Blocked):
            upright(dict(b, q_right=[0, 1, -1, .15, 0, 0]), payload)
        with self.assertRaises(RuntimeError):
            upright(dict(b, grip_right_rad=.8), payload)

    def prepare_release(self):
        self.g.payload = dict(arm="right", grip=.4, offset=.04, axis_local=[0, 0, 1],
                              trial_verified=True, start_z=.76)
        self.g.current = Mock(side_effect=self.g.read)
        self.g._check_stationary = Mock()
        self.measured = body()
        self.c.read_live_joints_and_body.side_effect = lambda: self.measured.copy()
        def move(target, **kwargs):
            self.measured["grip_right_rad"] = target.position
            return SimpleNamespace(is_success=True)
        self.c.robot.right_gripper.set_position.side_effect = move
        return dict(cmd="open", arm="right", rad=1., supported=True)

    @patch("execution.supervisor.pinch_pose", return_value=([.6, 0., .79], None))
    @patch("execution.supervisor.time.sleep")
    def test_unknown_release_keeps_load_and_locks_motion(self, sleep, pinch):
        for failure in ("timeout", "partial", "stuck", "final_read"):
            with self.subTest(failure=failure):
                self.g = Supervisor(self.c, Mock(), self.site, Mock())
                action = self.prepare_release()
                load = self.g.payload
                motor = self.c.robot.right_gripper.set_position
                motor.reset_mock()
                move = motor.side_effect
                def send(target, **kwargs):
                    if failure == "timeout" or (failure == "partial" and motor.call_count == 2):
                        raise TimeoutError("unknown release")
                    if failure == "stuck":
                        return SimpleNamespace(is_success=True)
                    return move(target)
                motor.side_effect = send
                with self.assertRaises((RuntimeError, TimeoutError)):
                    result = self.g.gripper(action)
                    if failure == "final_read":
                        self.measured["grip_right_rad"] = .5
                    self.g.verify_action({}, action, result)
                self.assertIs(self.g.payload, load)
                self.assertEqual(self.g.support, self.site["support_z_m"])
                self.g.read()
                with self.assertRaisesRegex(RuntimeError, "release"):
                    self.g.approve_action({}, dict(cmd="drive"))
                if failure in ("timeout", "partial"):
                    self.assertEqual(motor.call_count, 1 if failure == "timeout" else 2)

    @patch("execution.supervisor.pinch_pose", return_value=([.6, 0., .79], None))
    @patch("execution.supervisor.time.sleep")
    def test_release_requires_final_feedback(self, sleep, pinch):
        action = self.prepare_release()
        result = self.g.gripper(action)
        self.assertIsNotNone(self.g.payload)
        self.assertTrue(self.g.verify_action({}, action, result))
        self.assertIsNone(self.g.payload)
        self.assertEqual(self.g.support, self.site["table_z_m"])

    @patch("execution.supervisor.pinch_pose", return_value=([.6, 0., .79], None))
    def test_only_one_confirmation_per_contact(self, pinch):
        self.prepare_release()
        self.g.payload["trial_verified"] = False
        action = dict(cmd="confirm_grip", stable=True)
        self.g.execute_auxiliary({}, action)
        with self.assertRaises(Blocked):
            self.g.execute_auxiliary({}, action)

    def test_swept_turn_and_observation_bounds(self):
        # Endpoints clear, elevated obstacle halfway through rotation.
        shape = ([(np.array([.7, 0., .95]), .04, "wrist")], [])
        at = np.zeros(3)
        scene = Scene([[.495, .495, .95]], BOUNDS)
        with self.assertRaisesRegex(Blocked, "wrist"):
            swept(scene, shape, at, "turn", np.pi/2, .04)
        free = Scene([[.495, .495, .12]], BOUNDS)
        swept(free, shape, at, "turn", np.pi/2, .04)
        with self.assertRaisesRegex(Blocked, "Outside"):
            swept(free, shape, at, "move", 2.4, .04)
        route = plan_exit(free, shape, at, np.array([.12, 0., 0.]), .04)
        self.assertTrue(route["found"])
        self.assertEqual(len(route["route"]), 2)

    def test_stale_map_and_transport(self):
        with self.assertRaises(Blocked):
            self.g.require_survey()
        self.g.survey = np.ones((1, 3))
        self.g.survey_time = -100
        with self.assertRaises(Blocked):
            self.g.require_survey()
        with self.assertRaises(Blocked):
            self.g.transport_check(body())
        self.g.transport = body()
        with self.assertRaises(Blocked):
            self.g.transport_check(dict(body(), lift_m=.4))

    @patch("navigation.navigation.time.sleep")
    @patch("navigation.navigation.odom", return_value=np.zeros(3))
    @patch("navigation.navigation.lidar", return_value=np.array([[2., 2., .24]]))
    @patch("navigation.navigation.velocity")
    def test_stop_on_failure(self, send, lidar, odom, sleep):
        self.g.transport = body()
        self.g.current = Mock()
        self.g.require_survey = Mock()
        self.g.require_map_age = Mock()
        send.side_effect = [RuntimeError("lost feedback"), None]
        with self.assertRaisesRegex(RuntimeError, "lost feedback"):
            nav.drive(self.g, Scene([[2., 2., .24]], BOUNDS), dict(kind="move", amount=.06))
        send.assert_called_with(self.c, 0., 0.)
        self.assertEqual(send.call_count, 2)

    def test_dynamic_auxiliary(self):
        req = {"request_id": "new", "context": {"arm": "auto"}}
        for name, fields in (("confirm_grip", {"stable": True}), ("transport", {"clear": True}),
                             ("plan_exit", {"goal": [.1, .2, 1.]})):
            self.assertEqual(action(dict(cmd=name, tag=name, request_id="new", **fields), req, set())["cmd"], name)
        with self.assertRaises(ValueError):
            action(dict(cmd="confirm_grip", stable=False, request_id="new", tag="bad"), req, set())

    @patch("navigation.navigation.odom", return_value=np.zeros(3))
    @patch("navigation.navigation.velocity")
    @patch("execution.supervisor.time.sleep")
    def test_hold_inhibits_motion(self, sleep, send, odom):
        self.g.payload = dict(arm="right", grip=.4, axis_local=[0, 0, 1], trial_verified=True)
        result = self.g.execute_auxiliary({}, dict(cmd="hold"))
        self.assertTrue(result["holding"])
        send.assert_called_once_with(self.c, 0., 0.)
        for cmd in ("drive", "pose", "open", "lift"):
            with self.assertRaisesRegex(Blocked, "Holding"):
                self.g.approve_action({}, dict(cmd=cmd))
        self.c.robot.right_gripper.set_position.assert_not_called()

    @patch("tasks.session.secrets.token_hex", return_value="test")
    def test_finish_while_carrying(self, token):
        from tasks.session import serve
        backend = Mock(mode="live")
        backend.supervisor.payload = dict(arm="right")
        backend.capture.return_value = (dict(arm="auto"), None)
        backend.apply.return_value = dict(status="stop_requested")
        stream = io.StringIO("\n".join(json.dumps(dict(request_id="test", tag=cmd, cmd=cmd))
                                      for cmd in ("finish", "stop")))
        output = io.StringIO()
        serve(backend, self.out, "test", stream, output)
        self.assertIn("Still holding bottle", output.getvalue())
        self.assertEqual(backend.apply.call_args.args[1]["cmd"], "stop")
        backend.supervisor.stop.assert_called_once()

    @patch("execution.live.nav.velocity")
    @patch("execution.live.nav.odom", return_value=np.zeros(3))
    @patch("execution.live.ConsoleLease")
    @patch("execution.live.X1RealGraspController")
    @patch("tasks.session.secrets.token_hex", side_effect=["first", "second"])
    def test_host_with_recorded_camera(self, token, ctrl, lease, odom, send):
        import shutil
        from grasp.x1_real_kinematics import HeadRGBDMapper, CALIB_DIR
        source = ROOT/"data/green-real-20261208/00_enabled"
        if not source.exists() or not CALIB_DIR.exists():
            self.skipTest("Local replay data or calibration missing")
        def capture(tag, output_root):
            dest = output_root/tag
            shutil.copytree(source, dest)
            return dict(step_dir=str(dest), body=json.loads((dest/"body_state.json").read_text()))
        ctrl.return_value = self.c
        self.c.mapper = HeadRGBDMapper()
        self.c.capture_step_observation.side_effect = capture
        self.c.read_live_joints_and_body.side_effect = None
        self.c.read_live_joints_and_body.return_value = json.loads((source/"body_state.json").read_text())
        self.c.robot.chassis.set_control_mode.return_value.is_success = True
        site = self.out/"site.yaml"
        site.write_text(yaml.safe_dump(dict(self.site, server="mock:123", table_z_m=.758, support_z_m=.764,
            workspace_checked=True, operator_present=True, independent_stop_verified=True,
            calibration_verified=True, empty_grippers=True, no_contact=True, exclusive_control_checked=True,
            margin_basis="mock only")))
        args = SimpleNamespace(live="mock:123", site=site, console_port=8088, execute=True,
                               calibration=None, bbox=None)
        lines = [dict(cmd="observe", tag="refresh", request_id="first"),
                 dict(cmd="finish", tag="end", request_id="second")]
        with patch("execution.live.new_run", return_value=self.out), patch("execution.live.exclusive",
                return_value=nullcontext()), patch("sys.stdout", io.StringIO()), \
                patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, lines)))):
            self.assertEqual(launch(args, *settings(target="green")), 0)
        req = json.loads((self.out/"turn-0001/request.json").read_text())
        self.assertIn("bottle", req["context"])
        self.assertEqual(req["previous"]["result"]["status"], "refresh")
        self.c.enable_joint_sdk.assert_called_once()
        lease.return_value.__exit__.assert_called_once()
        send.assert_called_once_with(self.c, 0., 0.)

    def test_new_diagnostic_warning_stops_session(self):
        self.g.read()
        self.c.check_health.return_value = dict(STATUS, safety=dict(
            STATUS["safety"], component_health={"body": "error"}))
        with self.assertRaisesRegex(RuntimeError, "New component"):
            self.g.read()

    def test_refresh_manual_target(self):
        req = dict(request_id="id", context=dict(target="manual"))
        cmd = dict(cmd="observe", tag="again", request_id="id", bbox=[3, 5, 50, 100])
        self.assertEqual(action(cmd, req, set()), cmd)
        req["context"]["target"] = "blue"
        with self.assertRaises(ValueError):
            action(cmd, req, set())
