"""在同一模拟设备上跑完整的两段 SDK 闭环和所有升降、关节任务。"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from grab_and_move import load_standard_route
from grab_and_move.test import live_round_trip as trip
from grab_and_move.test.test_live_compare import Rig
from robot.errors import RobotError, RobotTimeout


class RoundTripRig(Rig):
    def __init__(self):
        super().__init__()
        self.p = load_standard_route("to_tray_2").start
        self.height = .40
        self.angles = {"left": [0.] * 6, "right": [0.] * 6}
        self.jobs = []
        self.job = {}
        self.components = dict.fromkeys(("body", "left_gripper", "right_gripper", "head",
                                         "chassis", "left_arm", "right_arm"), "ok")
        self.stuck = False

    def _call(self, path, body=None, *, timeout_s=1.):
        if path in ("lift", "joints"):
            assert self._token and self.job.get("state") != "running"
            self.jobs.append(body)
            self.job = dict(id=str(len(self.jobs)), kind=path, state="running", progress=1.)
            self.done_at = self.now + .35
            return {"job_id": self.job["id"]}
        if path == "control/release":
            assert self.job.get("state") != "running"
        if path == "status?page=lift-head":
            self.calls.append(path)
            path = "status?page=arms"
        reply = super()._call(path, body, timeout_s=timeout_s)
        if path != "status?page=arms":
            return reply
        if self.job.get("state") == "running" and self.now >= self.done_at:
            self.job.update(state="succeeded", finished=self.now)
            cmd = self.jobs[-1]
            if self.job["kind"] == "lift":
                self.height = cmd["target"]
            else:
                side = cmd.get("side") or cmd["sides"][0]
                self.angles[side] = [.3] * 6 if self.stuck else cmd["targets"][0]
        health = dict(health=dict(active_error_count=0), energy=dict(has_power_fault=False),
                      safety=dict(emergency_stop_active=False, fault_alerts=[], component_health=self.components.copy()),
                      motion=dict(is_moving=False, is_navigating=False),
                      execution=dict(is_holding_object=False))
        readings = dict(health=health, mode=dict(mode=1), lift=dict(position=self.height),
                        left_joints=dict(position=self.angles["left"]),
                        right_joints=dict(position=self.angles["right"]))
        reply.update(job=dict(self.job), readings=readings, reading_times=dict.fromkeys(readings, self.now))
        return reply


class RoundTripTests(TestCase):
    def setUp(self):
        self.rig = r = RoundTripRig()
        self.enterContext(r.simulated_stream())
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))
        self.connect = self.enterContext(patch.object(trip, "ChassisConsole", return_value=r))
        for module in ("move_pose", "prepare_pour", "pour_console", "route_execution",
                       "test.live_round_trip", "test.live_compare"):
            self.enterContext(patch(f"grab_and_move.{module}.monotonic", lambda: r.now))
            if module != "test.live_compare":
                self.enterContext(patch(f"grab_and_move.{module}.sleep", r.sleep))
        sdk = NS(ChassisControllerStub=lambda ch: r, ChassisControlMode=NS(VELOCITY=2),
                 ChassisVelocity=NS, ChassisControlModeParam=NS)
        self.enterContext(patch.dict("sys.modules", {
            "grpc": NS(insecure_channel=lambda *a, **kw: nullcontext()),
            "x2robot": NS(sdk=sdk), "x2robot.sdk": sdk}))

    def cli(self, mode="--execute-empty", answer="GO"):
        with patch("builtins.input", return_value=answer):
            return trip.main(["--server", "offline:50051", "--log-dir", str(self.directory), mode])

    def log(self):
        return json.loads(next(self.directory.glob("*.json")).read_text())

    def test_seven_steps(self):
        self.assertEqual(self.cli(), 0, self.output.getvalue())
        r, log = self.rig, self.log()
        self.assertTrue(log["ok"])
        self.assertEqual([s["trial"] for s in log["steps"]], [
            "prepare", "to_tray_2", "finish", "pour_pose", "prepare", "return_home", "finish"])
        self.assertEqual([j.get("target") or j.get("side") or j["sides"][0] for j in r.jobs],
                         [.5, "right", "left", .4, "left", "right", .5, "right", "left", .4])
        for i in (1, 5):
            self.assertEqual(len(log["steps"][i]["stages"]), 5)
        self.assertEqual(r.calls.count("control/acquire"), 7)
        self.assertEqual(r.calls.count("control/release"), 7)
        self.assertIn("status?page=lift-head", r.calls)
        self.assertNotIn("stop", r.calls)
        self.assertEqual(r.height, .4)
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)

    def test_preview_check_cancel_and_wrong_start_never_acquire(self):
        self.assertEqual(trip.main([]), 0)
        self.connect.assert_not_called()
        self.assertEqual(self.cli("--check"), 0)
        self.assertEqual(self.cli(answer="NO"), 1)
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.cli(), 1)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_unconfirmed_home_does_not_drive(self):
        self.rig.stuck = True
        self.assertEqual(self.cli(), 1)
        self.assertIn("关节偏差", self.log()["error"])
        self.assertFalse(self.rig.commands)

    def test_cancelled_pour_handover_requires_complete_progress_and_fresh_measured_pose(self):
        r = self.rig
        r.angles = {side: list(map(radians, goals)) for side, goals in trip.POUR_POSE_DEG.items()}
        r.job = dict(kind="joints", state="cancelled", progress=1., finished=r.now)
        r.components["body"] = "error"
        with patch("builtins.input", return_value="verified") as ask:
            pose = trip.check_pose(r, targets=trip.POUR_POSE_DEG, height=.40)
        ask.assert_called_once()
        self.assertEqual(pose["job_state"], "cancelled")
        self.assertLess(pose["max_error_deg"], .001)
        with patch("builtins.input", return_value="no"), self.assertRaisesRegex(RobotError, "verified"):
            trip.check_pose(r, targets=trip.POUR_POSE_DEG)
        r.components["body"] = "ok"
        for change in [dict(progress=.99), dict(error="halt"), dict(state="failed"),
                       dict(kind="lift"), dict(finished=None), dict(progress=True)]:
            with self.subTest(change=change), patch.dict(r.job, change), self.assertRaises(RobotError):
                trip.check_pose(r, targets=trip.POUR_POSE_DEG)
        with patch.dict(r.job, finished=r.now+10.), self.assertRaises(RobotTimeout):
            trip.check_pose(r, targets=trip.POUR_POSE_DEG)
        r.angles["right"][2] += radians(3.1)
        with self.assertRaises(RobotTimeout):
            trip.check_pose(r, targets=trip.POUR_POSE_DEG)
        r.angles = {side: [0.] * 6 for side in trip.HOME_DEG}
        with self.assertRaisesRegex(RobotError, "cancelled"):
            trip.check_pose(r, targets=trip.HOME_DEG)
        self.assertNotIn("control/acquire", r.calls)

    def test_interrupted_outbound_never_lowers_or_returns(self):
        self.rig.interrupt = True
        self.assertEqual(self.cli(), 130)
        self.assertEqual(len(self.rig.jobs), 3)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertIsNone(self.rig._token)
        self.assertFalse(self.log()["ok"])
