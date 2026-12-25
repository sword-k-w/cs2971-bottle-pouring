"""离线串联真实抓瓶状态机、升降/关节任务与五阶段路线跟踪。"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move import load_standard_route
from grab_and_move.test import live_trip as live
from grab_and_move.test.test_live_pick import CAL, Console
from grab_and_move.test.test_live_round_trip import RoundTripRig
from grab_and_move.test.test_pick_vision import answer, unpack


class TripRig(RoundTripRig, live.TripConsole):
    # 使用联测入口的实际负载和停稳检查，底盘和控制台命令由模拟器执行。
    motion_flags = live.TripConsole.motion_flags
    stationary = live.TripConsole.stationary

    def __init__(self, pick):
        super().__init__()
        self.pick = pick
        self.contact = None
        self.lose_grip = False

    def _call(self, path, body=None, *, timeout_s=1.):
        if path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
            health = self.pick.readings()["readings"]["health"]
            health["execution"]["is_holding_object"] = self.contact
            health["motion"]["is_moving"] = bool(self.commands and any(self.commands[-1]))
            return {"json": json.dumps(health)}
        if path == "rpc" and body["key"] == "ChassisController/GetOdometry":
            odom = self.pose()
            odom["header"]["frame_id"] = "odom"
            odom["pose"] = {"pose": odom["pose"]}
            return odom
        if path == "control/acquire":
            assert not self.pick._token
        result = super()._call(path, body, timeout_s=timeout_s)
        if "readings" in result:
            result["readings"]["health"]["execution"]["is_holding_object"] = self.contact
            result["readings"]["left_grip"] = dict(position=self.pick.grips["left"])
            result["reading_times"]["left_grip"] = self.now
        return result

    def command(self, backend, v, w):
        super().command(backend, v, w)
        if self.lose_grip and (v or w):
            self.pick.grips["left"] = .30


class TripTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(self.output))
        self.enterContext(patch("builtins.input", side_effect=AssertionError("不应等待终端输入")))
        self.pick = Console()
        self.rig = r = TripRig(self.pick)
        self.connect = self.enterContext(patch.object(live, "TripConsole", return_value=r))
        self.pick_connect = self.enterContext(patch.object(live, "PickHTTP", return_value=self.pick))
        self.enterContext(patch("grab_and_move.test.pick_console.sleep"))
        self.enterContext(patch("grab_and_move.test.console_replay.sleep", r.sleep))
        for module in ("move_pose", "prepare_pour", "pour_console", "route_execution",
                       "test.live_round_trip", "test.live_compare", "test.live_trip"):
            self.enterContext(patch(f"grab_and_move.{module}.monotonic", lambda: r.now))
            if module not in ("test.live_compare", "test.live_trip"):
                self.enterContext(patch(f"grab_and_move.{module}.sleep", r.sleep))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_MODEL=""))
        self.client = Mock()
        self.client.chat.completions.create.side_effect = self.model
        self.openai = Mock(return_value=nullcontext(self.client))
        sdk = NS(ChassisControllerStub=lambda ch: r, ChassisControlMode=NS(VELOCITY=2),
                 ChassisVelocity=NS, ChassisControlModeParam=NS)
        self.enterContext(patch.dict("sys.modules", {
            "openai": NS(OpenAI=self.openai), "grpc": NS(insecure_channel=lambda *a, **kw: nullcontext()),
            "x2robot": NS(sdk=sdk), "x2robot.sdk": sdk}))
        (self.directory/"common.json").write_text(json.dumps(CAL))
        for side in ("left", "right"):
            slot = side + "_near"
            (self.directory/(slot + ".json")).write_text(json.dumps(dict(position=slot, calibration_id="test")))

    def model(self, **request):
        data = unpack(request)
        self.assertNotIn("checkpoint", data)
        if "target_color" in data:
            color = data["target_color"]
            slot = "right_near" if color == "red" else "left_near"
            return answer(dict(capture_seq=data["capture_seq"], target_color=color, position=slot,
                               bottle_center_pixel=[1, 2], bottle_top_pixel=[1, 0], bottle_bottom_pixel=[1, 3]))
        pose = data["arms"][data["arm"]]["endpoint"]
        if data["subtask"]["action"] == "lift":
            pose["position_m"][2] += .05
        else:
            pose["position_m"][0] += -.04 if data["subtask"]["action"] == "retreat" else .03
        return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **pose))

    def cli(self, direction, *options):
        return live.main([direction, "--server", "offline:8088", "--log-dir", str(self.directory/"logs"),
                          "--calibration-dir", str(self.directory), *options])

    def log(self):
        return json.loads(next((self.directory/"logs").glob("*.json")).read_text())

    def outbound(self, color):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            return self.cli("outbound", "--color", color, "--execute")

    def test_preview_and_check_are_read_only(self):
        self.assertEqual(self.cli("outbound", "--color", "red"), 0)
        self.assertEqual(self.cli("return"), 0)
        self.connect.assert_not_called()
        self.assertEqual(self.cli("outbound", "--color", "red", "--check"), 0, self.output.getvalue())
        self.assertFalse(self.pick.calls)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.openai.assert_not_called()

    def test_right_outbound_free_then_final_pose(self):
        self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        log = self.log()
        self.assertTrue(log["ok"])
        self.assertEqual([s["trial"] for s in log["steps"]], ["pick", "prepare", "to_tray_2", "finish", "pour_pose"])
        self.assertEqual(log["steps"][0]["position"], "right_near")
        self.assertEqual(log["left_opening_rad"], .42)
        self.assertEqual(len(log["steps"][2]["stages"]), 5)
        self.assertEqual(self.pick.grips, {"left": .42, "right": 0.})
        self.assertEqual([j.get("target") or j.get("side") or j["sides"][0] for j in self.rig.jobs],
                         [.5, "right", "left", .4, "left", "right"])
        self.assertEqual(self.rig.height, .4)
        self.assertIsNone(self.rig._token)

    def test_left_outbound(self):
        self.assertEqual(self.outbound("green"), 0, self.output.getvalue())
        self.assertEqual(self.log()["steps"][0]["position"], "left_near")
        self.assertEqual(self.pick.grips, {"left": .42, "right": 1.526})

    def test_return_held_without_model_or_cameras(self):
        self.rig.p = load_standard_route("return_home").start
        self.pick.grips["left"] = .43
        self.rig.contact = True
        self.assertEqual(self.cli("return", "--execute"), 0, self.output.getvalue())
        self.assertEqual([s["trial"] for s in self.log()["steps"]], ["prepare", "return_home", "finish"])
        self.assertEqual(self.rig.height, .4)
        self.assertEqual(len(self.rig.jobs), 4)
        self.pick_connect.assert_not_called()
        self.openai.assert_not_called()

    def test_empty_return_via_sdk(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.cli("return", "--execute", "--empty", "--backend", "sdk"), 0, self.output.getvalue())
        self.assertIn("sdk", self.rig.calls)
        self.assertFalse(self.pick.calls)

    def test_wrong_start_never_picks(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.outbound("red"), 1)
        self.assertFalse(self.pick.calls)
        self.assertFalse(self.rig.jobs)
        self.openai.assert_not_called()

    def test_charging_never_claims_control(self):
        original = self.pick.readings
        def charging():
            status = original()
            status["readings"]["health"]["energy"]["is_charging"] = True
            return status
        self.pick.readings = charging
        self.assertEqual(self.outbound("red"), 1)
        self.assertIn("充电", self.output.getvalue())
        self.assertFalse(self.pick.calls)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.openai.assert_not_called()

    def test_identification_failure_never_prepares_or_drives(self):
        self.client.chat.completions.create.side_effect = RuntimeError("offline failure")
        self.assertEqual(self.outbound("red"), 1)
        self.assertFalse(self.rig.jobs)
        self.assertFalse(self.rig.commands)
        self.assertFalse(self.log()["ok"])
        self.assertIsNone(self.pick._token)

    def test_grip_loss_during_drive_stops_before_lowering(self):
        self.rig.lose_grip = True
        self.assertEqual(self.outbound("red"), 1)
        self.assertIn("左爪开度异常", self.log()["error"])
        self.assertEqual(len(self.rig.jobs), 3)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertIsNone(self.rig._token)

    def test_return_wrong_load_or_explicit_loss_never_acquires(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.rig.contact = True
        self.assertEqual(self.cli("return", "--execute", "--empty"), 1)
        self.pick.grips["left"] = .42
        self.rig.contact = False
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.assertNotIn("control/acquire", self.rig.calls)

    def test_held_return_interrupt_never_lowers_or_opens(self):
        self.rig.p = load_standard_route("return_home").start
        self.pick.grips["left"] = .42
        self.rig.interrupt = True
        self.assertEqual(self.cli("return", "--execute"), 130)
        self.assertEqual(len(self.rig.jobs), 3)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertFalse(self.pick.calls)
        self.assertFalse(self.log()["ok"])
