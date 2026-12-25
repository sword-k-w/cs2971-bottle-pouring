"""All I/O is fake. Kinematics, image serialization and control use the actual implementations."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from robot.errors import RobotError
from grab_and_move.pivot import ArmModel, Bottle, Pivot, plan_tilt, rotation, validate_motion
from grab_and_move.pivot_control import TiltController, align
from grab_and_move.pivot_gpt import PivotPlanner, Reference
from grab_and_move.test.live_pivot import capture_reference, main, monitored, open_pour
from grab_and_move.test.test_live_pick import CAL, Console
from grab_and_move.test.test_pick_vision import answer, unpack


ARM = ArmModel(np.array([.3105, .266, .941]), np.array([.15, 0, -.01]), .4, (0., 0.))
BOTTLE = Bottle((0., 0., 0.), .100, .010, .16, .015, .016)
Q = np.deg2rad([0, 125, -73, -52, 0, 0])
POSE = ARM.fk(Q)
MOUTH, _ = BOTTLE.geometry(POSE, ARM.tcp)
LIP = MOUTH+[0, -.01, 0]
RIM = LIP+[0, -.035, -.06]
PLAN = dict(direction_xy=[0, -1], pivot_m=LIP.tolist(), rim_m=RIM.tolist(), mouth_m=MOUTH.tolist())


def establish(**updates):
    return Pivot.establish(BOTTLE, ARM.tcp.tolist(), POSE, **(PLAN | updates))


class PivotTests(TestCase):
    def test_fixed_lowest_lip_and_absolute_angles(self):
        pivot = establish()
        for angle in (0, 1.2, 29.56, 60, 89.99, 90):
            pose = pivot.pose_at(angle)
            mouth, n = BOTTLE.geometry(pose, ARM.tcp)
            self.assertAlmostEqual(BOTTLE.angle(pose), angle)
            lip = pose.position_m+rotation(pose).apply(pivot.lip_local)
            np.testing.assert_allclose(lip, LIP, atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(lip-mouth), BOTTLE.lip_radius_m)
            self.assertAlmostEqual((lip-mouth)@n, 0.)
            self.assertAlmostEqual(mouth[2]-lip[2], .01*np.sin(np.deg2rad(angle)))

    def test_already_tilted_not_zero_and_oblique_grip(self):
        bottle = replace(BOTTLE, upright_rpy_deg=(-12., 0., 0.))
        mouth, n = bottle.geometry(POSE, ARM.tcp)
        v = n*n[2]-[0, 0, 1]
        lip = mouth+.01*v/np.linalg.norm(v)
        pivot = Pivot.establish(bottle, ARM.tcp.tolist(), POSE, direction_xy=[0, -1],
                                pivot_m=lip.tolist(), rim_m=(lip+[0, -.035, -.06]).tolist(),
                                mouth_m=mouth.tolist())
        self.assertAlmostEqual(pivot.verify(POSE, 12), 12)
        self.assertAlmostEqual(bottle.angle(pivot.pose_at(0)), 0)
        self.assertAlmostEqual(bottle.angle(pivot.pose_at(90)), 90)
        self.assertAlmostEqual(plan_tilt(pivot, ARM, Q.tolist(), 17., 12.5).times_s[-1], .4)

    def test_full_ik_round_trip(self):
        pivot = establish()
        path = plan_tilt(pivot, ARM, Q.tolist(), 90, 20)
        self.assertAlmostEqual(path.times_s[-1], 4.5)
        for t in np.arange(0, 4.5, .04):
            self.assertAlmostEqual(pivot.verify(ARM.fk(path.at(t)), float(t*20)), t*20, delta=.01)
        back = plan_tilt(pivot, ARM, path.joints[-1].tolist(), 0, 5)
        self.assertAlmostEqual(back.times_s[-1], 18., places=3)
        self.assertAlmostEqual(pivot.verify(ARM.fk(back.joints[-1]), 0), 0, places=3)

    def test_reject_bad_geometry_and_speed(self):
        for angle, speed in [(-1, 6), (91, 5), (1, 4.9), (1, 20.01), (True, 7),
                             (0, float("nan")), (float("inf"), 8)]:
            with self.assertRaises(ValueError):
                validate_motion(angle, speed)
        for change in [dict(direction_xy=[0, 1]), dict(rim_m=(LIP+[0, 0, -.01]).tolist()),
                       dict(pivot_m=(LIP+[.01, 0, 0]).tolist()), dict(mouth_m=[0, 0, 0]),
                       dict(direction_xy=[False, -1]), dict(direction_xy=[0, float("nan")])]:
            with self.assertRaises(RobotError):
                establish(**change)

    def test_no_writes_for_unreachable_path(self):
        driver = Mock()
        driver.measure.return_value = (POSE, tuple(Q.tolist()))
        ctrl = TiltController(driver, ARM, establish())
        with patch("grab_and_move.pivot.solve_arm_ik", return_value=(None, {})):
            with self.assertRaisesRegex(RobotError, "不可达"):
                ctrl.tilt_to(75, 10)
        driver.send.assert_not_called()
        driver.stop.assert_called_once()
        with self.assertRaisesRegex(RobotError, "中止"):
            ctrl.tilt_to(0, 5)


class Sim(Console):
    def __init__(self):
        super().__init__()
        self.grips["left"] = .48
        self.q = Q
        self.positions["left"] = POSE
        self.commands = []

    def readings(self):
        status = super().readings()
        status["readings"]["left_joints"]["position"] = self.q.tolist()
        return status

    def get_joint_states(self, timeout):
        return SimpleNamespace(name=[], position=self.q.tolist())

    def set_joint_positions(self, command, timeout):
        self.commands.append(command.positions)
        self.q = np.array(command.positions)
        self.positions["left"] = ARM.fk(self.q)
        return SimpleNamespace(is_success=True)

    def _call(self, path, body=None, **kw):
        result = super()._call(path, body, **kw)
        if path == "pose" and not self.pose_failures:
            self.q = ARM.solve(self.positions["left"], self.q)
        return result


class SessionTests(TestCase):
    def setUp(self):
        self.http = Sim()
        self.cal = CAL | dict(tcp_offset_m=dict(left=ARM.tcp.tolist(), right=[.08, 0, 0]))
        self.root = Path(self.enterContext(TemporaryDirectory()))/"reference"
        capture_reference(self.http, self.cal, self.root)
        self.assertFalse(self.http.calls)
        path = self.root/"reference.json"
        data = json.loads(path.read_text())
        data["bottle"] = asdict(BOTTLE)
        path.write_text(json.dumps(data))
        self.ref = Reference.load(self.root, self.cal)
        self.api = Mock()
        self.api.chat.completions.create.side_effect = self.respond
        self.planner = PivotPlanner(self.api, "offline", self.ref, self.cal)
        self.session = monitored(self.http, self.cal, self.http, SimpleNamespace)

    def respond(self, **request):
        data = unpack(request)
        content = request["messages"][1]["content"]
        self.assertEqual(sum(c["type"] == "image_url" for c in content), 8)
        self.assertIn("current", data)
        self.assertEqual(data["reference"]["left"]["position_m"], list(POSE.position_m))
        common = dict(capture_seq=data["capture_seq"], frame="left_zero")
        if request["response_format"]["json_schema"]["name"] == "pour_pivot":
            return answer(dict(**common, action="ready", **PLAN))
        return answer(dict(**common, action="move" if data["capture_seq"] == 1 else "aligned",
                           position_m=POSE.position_m, rpy_deg=POSE.rpy_deg, rim_m=RIM.tolist()))

    def offset(self):
        pose = replace(POSE, position_m=tuple(float(x) for x in np.array(POSE.position_m)+[.004, 0, 0]))
        self.http.q = ARM.solve(pose, Q)
        self.http.positions["left"] = pose

    def test_capture_alignment_and_timed_commands(self):
        self.offset()
        clock = [0.]
        with self.session as driver:
            pivot = align(driver, self.planner, ARM)
            self.assertEqual(self.http.pose_count, 1)
            self.assertEqual(self.api.chat.completions.create.call_count, 3)
            ctrl = TiltController(driver, ARM, pivot)
            times = ctrl.preflight([(12.345, 15.5), (20, 20), (0, 5)])
            self.assertAlmostEqual(times[-1], 4., delta=.001)
            self.assertFalse(self.http.commands)
            with patch("grab_and_move.pivot_control.monotonic", side_effect=lambda: clock[0]), \
                 patch("grab_and_move.pivot_control.sleep", side_effect=lambda d: clock.__setitem__(0, clock[0]+d)):
                for angle, speed in [(12.345, 15.5), (20, 20), (0, 5)]:
                    result = ctrl.tilt_to(angle, speed)
                    self.assertAlmostEqual(result.angle_deg, angle, delta=.01)
                    self.assertAlmostEqual(result.planned_s, result.command_s)
            self.assertEqual(self.api.chat.completions.create.call_count, 3)
        self.assertIsNone(self.http._token)
        self.assertNotIn("stop", [p for p, _ in self.http.calls])

    def test_stale_or_oversized_plan_rejected(self):
        for seq, delta in ((3, 0), (1, .03)):
            self.api.chat.completions.create.side_effect = None
            self.api.chat.completions.create.return_value = answer(dict(
                capture_seq=seq, frame="left_zero", action="move", rim_m=RIM.tolist(),
                position_m=(np.array(POSE.position_m)+[delta, 0, 0]).tolist(), rpy_deg=POSE.rpy_deg))
            with self.assertRaises(RobotError), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_failed_job_no_retry(self):
        self.offset()
        self.http.pose_failures[1] = dict(state="failed", error="reject")
        with self.assertRaisesRegex(RobotError, "reject"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_slip_while_planning(self):
        self.offset()
        def slip(**request):
            self.http.grips["left"] -= .08
            return self.respond(**request)
        self.api.chat.completions.create.side_effect = slip
        with self.assertRaisesRegex(RobotError, "开度"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)

    def test_lease_loss_interrupts_sequence(self):
        with self.assertRaisesRegex(RobotError, "控制权丢失"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            original = driver.send

            def lose_lease(target):
                original(target)
                driver._held(self.http.readings() | {"mine": False})

            with patch.object(driver, "send", side_effect=lose_lease):
                ctrl.tilt_to(15, 10)
        self.assertEqual(len(self.http.commands), 1)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_stale_pivot_after_disturbance(self):
        with self.assertRaisesRegex(RobotError, "支点"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            self.http.q = Q+np.deg2rad([1, 0, 0, 0, 0, 0])
            self.http.positions["left"] = ARM.fk(self.http.q)
            ctrl.tilt_to(35, 12)
        self.assertFalse(self.http.commands)

    def test_missed_deadline_and_closed_session(self):
        with self.assertRaisesRegex(RobotError, "轨迹发送超时"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            with patch("grab_and_move.pivot_control.monotonic", side_effect=[0, 0, .5]):
                ctrl.tilt_to(15, 10)
        self.assertFalse(self.http.commands)
        with self.assertRaises(RobotError):
            driver.send(Q)

    def test_rejected_command_stops(self):
        with self.assertRaises(RobotError), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            with patch.object(self.http, "set_joint_positions", return_value=SimpleNamespace(is_success=False)) as send:
                with self.assertRaisesRegex(RobotError, "SDK 拒绝"):
                    ctrl.tilt_to(1, 10)
                send.assert_called_once()
        self.assertFalse(self.http.commands)
        self.assertEqual([p for p, _ in self.http.calls].count("stop"), 1)

    def test_preview_is_offline(self):
        with patch("grab_and_move.test.live_pivot.calibration", return_value=self.cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP") as http:
            main(["--reference", str(self.root), "--tilt", "45.1", "20"])
            http.assert_not_called()

    def test_external_session_uses_same_robot_and_releases(self):
        self.offset()
        cal = self.cal | {"neutral_origin_m": dict(left=ARM.origin.tolist(), right=[.3, -.2, .5])}
        with patch("grab_and_move.test.live_pivot.calibration", return_value=cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP", return_value=self.http), \
             patch("grpc.insecure_channel") as connect, \
             patch("x2robot.sdk.SystemStub") as system, \
             patch("x2robot.sdk.LeftArmControllerStub", return_value=self.http):
            system.return_value.get_model_type.return_value.model_type = 2
            with open_pour("offline.invalid", self.root, client=self.api, model="offline") as ctrl:
                self.assertAlmostEqual(ctrl.tilt_to(1.25, 20.).angle_deg, 1.25, delta=.01)
                self.assertTrue(self.http._token)
            self.assertIsNone(self.http._token)
            self.assertEqual(connect.call_args.args[0], "offline.invalid:50051")
            count = len(self.http.commands)
            with self.assertRaises(RobotError):
                ctrl.tilt_to(0, 5)
            self.assertEqual(len(self.http.commands), count)
