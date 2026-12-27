"""放瓶离线回归。使用抓瓶测试的 8088 模拟控制台和四图，不连接真机或模型。"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from math import dist, radians
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from openai import APIConnectionError

from grab_and_move import ConfirmationFree, GPTPlacePlanner, HeldBottle, PlaceTarget
from grab_and_move.pick_gpt import POSITION_SIDES, BottleDetection, EndPose
from grab_and_move.pick_plan import PlanError
from grab_and_move.place import original_target
from grab_and_move.place_gpt import references
from grab_and_move.test.live_pick import DEFAULT_CALIBRATION_DIR, load_calibration, position_calibration
from grab_and_move.test.live_place import main, read_target, run_place
from grab_and_move.test.test_live_pick import Console
from grab_and_move.test.test_pick_vision import answer, unpack
from robot.errors import RobotError, RobotTimeout


def calibration(slot):
    common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")
    return position_calibration(DEFAULT_CALIBRATION_DIR, common, slot)


class PlaceHTTP(Console):
    left_empty_rad = 0.
    right_empty_rad = 0.
    left_regrasped = False

    def _call(self, path, body=None, *, timeout_s=1.):
        result = super()._call(path, body, timeout_s=timeout_s)
        if path == "gripper" and body["target"] == 0.:
            if body["side"] == "left":
                if self.left_regrasped or .1 <= self.grips["right"] < 1.:
                    self.grips["left"] = self.left_empty_rad
                else:
                    self.left_regrasped = True
            elif self.grips["left"] <= .04:
                self.grips["right"] = self.right_empty_rad
        if path == "joints":
            self.job = dict(id=len(self.calls), kind="joints", state="succeeded", progress=1., finished=self.t)
            arm, = body["sides"]
            self.positions[arm] = EndPose(arm+"_zero", (0.,)*3, (0.,)*3)
            return dict(job_id=self.job["id"])
        return result


class PlaceTest(TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("grab_and_move.test.pick_console.sleep"))
        self.enterContext(patch("grab_and_move.test.live_place.sleep"))
        self.enterContext(patch("grab_and_move.test.live_place.monotonic", side_effect=lambda: self.http.t))
        self.api = Mock()
        self.api.chat.completions.create.side_effect = self.model
        self.planner = GPTPlacePlanner(self.api, "offline")
        self.reset()

    def reset(self):
        self.http = PlaceHTTP()
        self.http.grips.update(left=.49, right=0.)
        # 抓瓶模拟器默认把左爪持瓶时的右爪闭合视为空闭。此处模拟右爪接稳。
        self.http.empty_close_rad = .39
        self.moves, self.checks = [], []
        self.contact_frames = []
        self.contacts = iter([True])
        self.deny = None

    def model(self, **request):
        data = unpack(request)
        self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
        seq = data["capture_seq"]
        if request["response_format"]["json_schema"]["name"] == "right_tray_contact":
            self.contact_frames.append(data)
            return answer(dict(capture_seq=seq, contact=next(self.contacts)))
        if "checkpoint" in data:
            self.checks.append(data)
            name = data["checkpoint"]
            return answer(dict(capture_seq=seq, checkpoint=name, approved=name != self.deny))
        self.moves.append(deepcopy(data))
        p = data["arms"][data["arm"]]["endpoint"]
        action = data["subtask"]["action"]
        final = True
        if "vertical_delta_m" in data:
            # 从实测起点计算总行程，下降拆成两步。
            dz = data["vertical_delta_m"]
            if action == "table_down":
                dz = -.0937
            if dz < 0 and data["previous_target"] is None:
                dz /= 2
                final = False
            p["position_m"][2] = data["subtask_start"]["position_m"][2]+dz
        elif data.get("handoff_misses"):
            p["position_m"][0] += .006
        elif "goal" in data["reference"]:
            goal = data["reference"]["goal"]
            if action == "above_tray" and data["arm"] == "left":
                goal["position_m"][2] += .002
            step = max(1., dist(p["position_m"], goal["position_m"])/.09,
                       sum(abs(a-b) for a, b in zip(p["rpy_deg"], goal["rpy_deg"]))/15.)
            for k in ("position_m", "rpy_deg"):
                p[k] = [a+(b-a)/step for a, b in zip(p[k], goal[k])]
            final = step == 1.
        else:
            p["position_m"][0] -= .06
            if action == "tray_retreat":
                p["position_m"][2] += .07
        return answer(dict(capture_seq=seq, blocked=False, is_final_step=final, **p))

    def place(self, slot="left_near", *, confirmation=None):
        run_place(self.http, PlaceTarget("blue", slot), calibration(slot), self.planner, confirmation=confirmation)

    def grips(self):
        return [(body["side"], body["target"]) for path, body in self.http.calls if path == "gripper"]

    def cli(self, slot, *options):
        sdk = Mock()
        sdk.OpenAI.return_value = nullcontext(self.api)
        args = ["--server", "offline.invalid", "--model", "offline", "--color", "blue",
                "--position", slot, *options]
        with (patch.dict("sys.modules", openai=sdk), patch.dict("os.environ", OPENAI_API_KEY="offline"),
              patch("grab_and_move.test.live_place.PickHTTP", return_value=self.http),
              patch("sys.stdin.isatty", return_value=False),
              patch("builtins.input", side_effect=AssertionError("不应读取终端")),
              redirect_stderr(StringIO())):
            return main(args)

    def test_free_cli_only_checks_right_tray_contact(self):
        for slot, side in POSITION_SIDES.items():
            with self.subTest(slot=slot):
                self.reset()
                self.assertEqual(self.cli(slot, "--execute", "--confirmation-mode", "free"), 0)
                self.assertFalse(self.checks)
                self.assertEqual(len(self.contact_frames), int(side == "right"))
                if side == "right":
                    self.assertEqual(self.contact_frames[0]["position"], slot)
                    self.assertEqual(self.contact_frames[0]["arm"], "right")
                    self.assertGreater(self.contact_frames[0]["capture_seq"], self.moves[-2]["capture_seq"])
                self.assertEqual(self.moves[-1]["subtask"]["action"], "tray_retreat")
                self.assertEqual(self.grips()[-1], (side, 0.))
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"][-1], [side])
                self.assertEqual(self.http.calls[-1][0], "control/release")

    def test_contact_connection_retry_does_not_repeat_motion_or_release_on_failure(self):
        for failures in (2, 6):
            with self.subTest(failures=failures):
                self.reset()
                attempts = []
                def disconnect(**request):
                    if request["response_format"]["json_schema"]["name"] == "right_tray_contact":
                        attempts.append((unpack(request)["capture_seq"], self.http.pose_count, self.grips()))
                        if len(attempts) <= failures:
                            raise APIConnectionError(request=Mock(headers={}))
                    return self.model(**request)
                self.api.chat.completions.create.side_effect = disconnect
                with patch("grab_and_move.pick_gpt.sleep") as wait:
                    if failures == 6:
                        with self.assertRaises(APIConnectionError):
                            self.place("right_near", confirmation=ConfirmationFree())
                        self.assertEqual(self.http.grips["right"], .39)
                        self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])
                    else:
                        self.place("right_near", confirmation=ConfirmationFree())
                        self.assertEqual(self.grips()[-2:], [("right", 1.526), ("right", 0.)])
                self.assertEqual(wait.call_count, min(5, failures))
                self.assertEqual(attempts, [attempts[0]]*min(6, failures+1))
                self.assertEqual(self.http.pose_count, len(self.moves))

    def simulate_tray_feedback(self, z_errors):
        """只在右臂最后一段落盘及补降时注入有符号末端 Z 偏差。"""
        send = self.http._call
        commands = []
        def feedback(path, body=None, **kwargs):
            result = send(path, body, **kwargs)
            if (path == "pose" and self.moves[-1]["subtask"]["action"] == "tray_down"
                    and self.moves[-1]["previous_target"] is not None):
                error = z_errors[len(commands)]
                commands.append(body)
                p = self.http.positions["right"]
                x, y, z = p.position_m
                self.http.positions["right"] = EndPose(p.frame, (x, y, z+error), p.rpy_deg)
            return result
        self.http._call = feedback
        return commands

    def test_free_contact_after_three_vertical_lowerings_from_measured_pose(self):
        self.contacts = iter([False, False, False, True])
        commands = self.simulate_tray_feedback([.010, -.012, .003, 0.])
        self.place("right_far", confirmation=ConfirmationFree())
        self.assertEqual(len(commands), 4)
        self.assertEqual(len(self.contact_frames), 4)
        self.assertEqual(sum(m["subtask"]["action"] == "tray_down" for m in self.moves), 2)
        for before, after, cmd in zip(self.contact_frames, self.contact_frames[1:], commands[1:]):
            self.assertGreater(after["capture_seq"], before["capture_seq"])
            pose = before["arms"]["right"]["endpoint"]
            x, y, z = pose["position_m"]
            self.assertEqual(cmd["side"], "right")
            self.assertEqual(tuple(cmd["xyz"]), (x, y, z-.01))
            for actual, expected in zip(cmd["rpy"], pose["rpy_deg"]):
                self.assertAlmostEqual(actual, radians(expected))
        self.assertEqual(self.grips()[-2:], [("right", 1.526), ("right", 0.)])

    def test_free_high_z_releases_even_with_visible_gap_on_initial_or_extra_descent(self):
        for errors in ([.014363241], [.002, .010001]):
            with self.subTest(errors=errors):
                self.reset()
                commands = self.simulate_tray_feedback(errors)
                self.contacts = iter([False]*len(errors))
                with redirect_stdout(StringIO()) as log:
                    self.place("right_near", confirmation=ConfirmationFree())
                self.assertIn("按高差条件松爪", log.getvalue())
                self.assertEqual(len(commands), len(errors))
                self.assertEqual(len(self.contact_frames), len(errors))
                self.assertEqual(self.grips()[-2:], [("right", 1.526), ("right", 0.)])

    def test_free_exhausted_or_unclear_contact_stops_without_release(self):
        for replies, message in (([False]*4, "已补降 3 次"), ([None], "接触状态"), (["false"], "接触状态")):
            with self.subTest(replies=replies):
                self.reset()
                self.contacts = iter(replies)
                commands = self.simulate_tray_feedback([0.]*len(replies))
                with self.assertRaisesRegex(PlanError, message):
                    self.place("right_near", confirmation=ConfirmationFree())
                self.assertEqual(len(commands), len(replies))
                self.assertEqual(self.http.grips["right"], .39)
                self.assertEqual(self.moves[-1]["subtask"]["action"], "tray_down")
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_free_stale_contact_or_failed_lowering_blocks_release(self):
        for stale in (True, False):
            with self.subTest(stale=stale):
                self.reset()
                def reply(**request):
                    if request["response_format"]["json_schema"]["name"] == "right_tray_contact":
                        seq = unpack(request)["capture_seq"]
                        if stale:
                            return answer(dict(capture_seq=seq-1, contact=True))
                        self.http.pose_failures[self.http.pose_count+1] = dict(state="failed", error="补降失败")
                        return answer(dict(capture_seq=seq, contact=False))
                    return self.model(**request)
                self.api.chat.completions.create.side_effect = reply
                with self.assertRaisesRegex(PlanError if stale else RobotError, "帧号不符" if stale else "补降失败"):
                    self.place("right_far", confirmation=ConfirmationFree())
                self.assertEqual(self.http.grips["right"], .39)
                self.assertEqual(self.http.pose_count, len(self.moves)+(0 if stale else 1))
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_right_far_waits_for_left_arm_without_resending_or_replanning(self):
        read = self.http.readings
        polls = 0
        def feedback():
            nonlocal polls
            status = read()
            if self.http.pose_count == 3:
                polls += 1
                if polls in (2, 3):
                    status["readings"]["left_joints"]["velocity"][2] = .08
            return status
        self.http.readings = feedback
        self.assertEqual(self.cli("right_far", "--execute", "--confirmation-mode", "free"), 0)
        self.assertEqual(self.http.pose_count, len(self.moves))
        self.assertEqual([m["capture_seq"] for m in self.moves[:4]], [1, 2, 3, 4])
        self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"], [["left"], ["right"]])

    def test_grip_loss_while_waiting_for_left_arm_aborts_immediately(self):
        read = self.http.readings
        polls = 0
        def feedback():
            nonlocal polls
            status = read()
            if self.http.pose_count:
                polls += 1
                status["readings"]["left_joints"]["velocity"][1] = .08
                if polls >= 3:
                    status["readings"]["left_grip"]["position"] = .02
            return status
        self.http.readings = feedback
        with self.assertRaisesRegex(RobotError, "夹持开度"):
            self.place("right_far")
        self.assertEqual(polls, 3)
        self.assertEqual(self.http.pose_count, 1)
        self.assertFalse(self.grips())

    def test_free_cli_keeps_grip_feedback_and_automatic_still_reviews(self):
        self.http.grip_changes[1] = .02
        self.assertEqual(self.cli("right_far", "--execute", "--confirmation-mode", "free"), 1)
        self.assertFalse(self.grips())
        self.assertFalse(self.checks)
        self.reset()
        self.assertEqual(self.cli("left_near", "--execute", "--confirmation-mode", "automatic"), 0)
        self.assertEqual(self.checks[-1]["checkpoint"], "joint_home")

    def test_free_conflicts_and_noninteractive_default_fail_before_control(self):
        for options in (("--execute",), ("--confirmation-mode", "free"),
                        ("--check", "--confirmation-mode", "free"),
                        ("--execute", "--confirmation-mode", "free", "--completion-mode", "human")):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.cli("left_far", *options)
        self.assertFalse(self.http.calls)
        self.api.chat.completions.create.assert_not_called()

    def test_all_slots_and_real_reference_selection(self):
        for slot, side in POSITION_SIDES.items():
            with self.subTest(slot=slot):
                self.reset()
                self.place(slot)
                self.assertIsNone(self.http._token)
                self.assertFalse(self.contact_frames)
                self.assertTrue(all(m["position"] == slot for m in self.moves))
                self.assertTrue(all(m["frame"] == m["arm"]+"_zero" for m in self.moves))
                self.assertTrue(all(not any("reference" in k for k in m["calibration"]) for m in self.moves))
                actions = {m["subtask"]["action"]: m["reference"] for m in self.moves}
                checks = [c["checkpoint"] for c in self.checks]
                self.assertEqual(checks[0], "place_start")
                self.assertEqual(checks[-3:], ["placed", "close_empty", "joint_home"])
                jobs = [(k, b) for k, b in self.http.calls if k in ("pose", "joints", "gripper")]
                homes = [i for i, (k, b) in enumerate(jobs) if k == "joints"]
                self.assertEqual(len(homes), 1 if side == "left" else 2)
                self.assertEqual([k for k, _ in jobs[-3:]], ["pose", "gripper", "joints"])
                self.assertEqual([b["side"] for _, b in jobs[-3:-1]], [side, side])
                self.assertEqual(jobs[-2][1]["target"], 0.)
                self.assertEqual(jobs[-1][1], dict(sides=[side], targets=[[0.]*6], speed=radians(5)))
                self.assertEqual(checks.count("release"), 2)
                cal = calibration(slot)
                if side == "left":
                    self.assertEqual(list(actions), ["above_table", "table_down", "table_retreat", "table_grasp",
                                                     "lift", "above_tray", "tray_down", "tray_retreat"])
                    self.assertEqual(self.grips(), [("left", 1.526), ("left", 0.)]*2)
                    for action, key in [("above_table", "left_table_lift_reference"),
                                        ("table_down", "left_table_regrasp_closed_reference"),
                                        ("table_grasp", "left_table_place_reference")]:
                        self.assertEqual(actions[action]["goal"]["position_m"], list(cal[key]["position_m"]))
                    self.assertAlmostEqual(actions["lift"]["goal"]["position_m"][2],
                                           cal["left_table_place_reference"]["position_m"][2]+.1)
                    self.assertAlmostEqual(actions["above_tray"]["goal"]["position_m"][2],
                                           actions["tray_down"]["goal"]["position_m"][2]+.1)
                    self.assertEqual(actions["tray_down"]["goal"], actions["tray_retreat"]["origin"])
                else:
                    self.assertEqual(list(actions), ["handoff", "prepare", "receive", "handoff_retreat",
                                                     "above_tray", "tray_down", "tray_retreat"])
                    self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.), ("left", 1.526),
                                                    ("left", 0.), ("right", 1.526), ("right", 0.)])
                    self.assertLess(checks.index("handoff"), checks.index("close_empty"))
                    self.assertLess(checks.index("close_empty"), checks.index("joint_home"))
                    i = homes[0]
                    self.assertEqual(jobs[i-2][1]["side"], "left")
                    self.assertEqual(jobs[i-1][0], "gripper")
                    self.assertEqual(jobs[i-1][1]["target"], 0.)
                    self.assertEqual(jobs[i][1], dict(sides=["left"], targets=[[0.]*6], speed=radians(5)))
                    self.assertEqual((jobs[i+1][0], jobs[i+1][1]["side"]), ("pose", "right"))
                    tray = next(m for m in self.moves if m["subtask"]["action"] == "above_tray")
                    self.assertEqual(tray["arms"]["left"]["opening_rad"], 0.)
                    self.assertEqual(tray["arms"]["left"]["endpoint"]["position_m"], [0.]*3)
                    self.assertEqual(actions["receive"]["goal"]["position_m"],
                                     list(cal["place_receive_pregrasp_reference"]["right"]["position_m"]))
                    self.assertEqual(actions["receive"]["left_held"]["position_m"],
                                     list(cal["place_receive_pregrasp_reference"]["left"]["position_m"]))
                    self.assertEqual(actions["handoff"]["goal"]["position_m"],
                                     list(cal["receive_closed_reference"]["left"]["position_m"]))
                    self.assertEqual(actions["above_tray"]["goal"]["position_m"],
                                     list(cal["right_tray_lift_reference"]["position_m"]))
                    self.assertEqual(actions["above_tray"]["origin"]["position_m"],
                                     list(cal["right_transfer_reference"]["position_m"]))
                    self.assertNotIn("goal", actions["tray_retreat"])
                ref = cal.get(side+"_tray_grasp_reference") or cal[side+"_tray_pregrasp_reference"]
                self.assertEqual(actions["tray_down"]["goal"]["position_m"], list(ref["position_m"]))
                self.assertEqual(self.http.grips[side], 0.)
                self.assertEqual(len([m for m in self.moves if m["subtask"]["action"] == "tray_down"]), 2)

    def test_left_empty_close_incomplete_blocks_home(self):
        self.http.left_empty_rad = .35
        with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: self.http.t), \
                self.assertRaisesRegex(RobotTimeout, "空载左爪"):
            self.place("right_far")
        self.assertFalse(any(path == "joints" for path, _ in self.http.calls))
        self.assertEqual(self.http.grips["right"], .39)

    def test_right_far_mouth_reference_survives_release(self):
        cal = calibration("right_far")
        ref = cal["place_mouth_reference"]
        self.assertAlmostEqual(ref["opening_rad"], .2996492385864258)
        self.http.empty_close_rad = .227169  # 现场曾被误判为斜抓的瓶口夹持读数
        self.place("right_far")
        above = cal["place_mouth_above_reference"]
        self.assertAlmostEqual(above["position_m"][2], .1240623356090017)
        retreat = cal["place_mouth_retreat_reference"]
        self.assertAlmostEqual(retreat["position_m"][2], .08004115032885961)
        for move in self.moves:
            action = move["subtask"]["action"]
            if action not in ("above_tray", "tray_down", "tray_retreat"):
                continue
            key = "origin" if action == "tray_retreat" else "goal"
            pose = move["reference"][key]
            expected = above if action == "above_tray" else ref
            self.assertEqual(pose["position_m"], list(expected["position_m"]))
            self.assertEqual(pose["rpy_deg"], list(expected["rpy_deg"]))
            if action == "tray_retreat":
                self.assertEqual(move["arms"]["right"]["opening_rad"], 1.526)
                goal = move["reference"]["goal"]
                self.assertEqual(goal["position_m"], list(retreat["position_m"]))
                self.assertEqual(goal["rpy_deg"], list(retreat["rpy_deg"]))
                self.assertNotIn("opening_rad", goal)
        self.assertEqual(self.moves[-1]["subtask"]["action"], "tray_retreat")

    def test_mouth_opening_threshold_and_slot_isolation(self):
        cal = calibration("right_far")
        target = PlaceTarget("blue", "right_far")
        ref = cal["place_mouth_reference"]
        center = ref["opening_rad"]
        for opening in (.20, .227169, .294309, center, .38):
            self.assertTrue(target.for_tray(cal, opening).mouth_grasp)
        for opening in (.199999, .380001, .472839, .541886):
            selected = target.for_tray(cal, opening)
            self.assertFalse(selected.mouth_grasp)
            self.assertEqual(references(cal, selected)["tray_down"]["goal"], cal["right_tray_grasp_reference"])
        del cal["place_mouth_above_reference"]
        del cal["place_mouth_retreat_reference"]
        legacy = references(cal, target.for_tray(cal, center))
        self.assertAlmostEqual(legacy["above_tray"]["goal"]["position_m"][2], ref["position_m"][2]+.15)
        self.assertNotIn("goal", legacy["tray_retreat"])
        del cal["place_mouth_reference"]
        self.assertFalse(target.for_tray(cal, center).mouth_grasp)
        near = calibration("right_near")
        self.assertNotIn("place_mouth_reference", near)
        self.assertNotIn("place_mouth_above_reference", near)
        self.assertNotIn("place_mouth_retreat_reference", near)
        self.http.empty_close_rad = center
        self.place("right_near")
        down = next(m for m in self.moves if m["subtask"]["action"] == "tray_down")
        self.assertEqual(down["reference"]["goal"]["position_m"], list(near["right_tray_grasp_reference"]["position_m"]))

    def test_mouth_range_validation_and_legacy_tolerance(self):
        common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")
        raw = json.loads((DEFAULT_CALIBRATION_DIR / "right_far.json").read_text())
        ref = raw["place_mouth_reference"]
        with TemporaryDirectory() as td:
            path = Path(td) / "right_far.json"
            del ref["opening_range_rad"]
            ref["opening_tolerance_rad"] = .02
            path.write_text(json.dumps(raw))
            legacy = position_calibration(path.parent, common, "right_far")
            target = PlaceTarget("blue", "right_far")
            self.assertTrue(target.for_tray(legacy, .294309).mouth_grasp)
            self.assertFalse(target.for_tray(legacy, .227169).mouth_grasp)
            for limits in ([.38, .20], [.20], [.20, .21], [.20, "0.38"]):
                ref["opening_range_rad"] = limits
                path.write_text(json.dumps(raw))
                with self.subTest(limits=limits), self.assertRaisesRegex(RobotError, "开度范围"):
                    position_calibration(path.parent, common, "right_far")

    def test_final_empty_close_incomplete_blocks_same_arm_home(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.reset()
                setattr(self.http, side+"_empty_rad", .35)
                with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: self.http.t), \
                        self.assertRaisesRegex(RobotTimeout, "未闭合到位"):
                    self.place(side+"_near")
                self.assertEqual(self.grips()[-1], (side, 0.))
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"],
                                 [] if side == "left" else [["left"]])

    def test_final_right_home_checks_right_arm_feedback(self):
        for error, change in (
            ("右臂回零失败", lambda s: s["job"].update(state="failed")),
            ("右臂回零后最大关节偏差", lambda s: s["readings"]["right_joints"].update(position=[.12]*6)),
            ("右臂回零任务或关节反馈超时", lambda s: s["reading_times"].update(right_joints=s["job"]["finished"]-1)),
            ("未保持闭合", lambda s: s["readings"]["right_grip"].update(position=.2)),
        ):
            with self.subTest(error=error):
                self.reset()
                read = self.http.readings
                def readings():
                    status = read()
                    if status["job"].get("kind") == "joints" and self.http.grips["right"] == 0.:
                        change(status)
                    return status
                self.http.readings = readings
                with self.assertRaisesRegex(RobotError, error):
                    self.place("right_far")
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"], [["left"], ["right"]])

    def test_failed_home_or_lost_grip_blocks_transport(self):
        for error, change in (
            ("回零失败", lambda s: s["job"].update(state="failed")),
            ("关节偏差", lambda s: s["readings"]["left_joints"].update(position=[.12]*6)),
            ("超时", lambda s: s["reading_times"].update(left_joints=s["job"]["finished"]-1)),
            ("夹持开度", lambda s: s["readings"]["right_grip"].update(position=.02)),
            ("未保持闭合", lambda s: s["readings"]["left_grip"].update(position=.2)),
        ):
            with self.subTest(error=error):
                self.reset()
                read = self.http.readings
                def readings():
                    status = read()
                    if status["job"].get("kind") == "joints":
                        change(status)
                    return status
                self.http.readings = readings
                with self.assertRaisesRegex(RobotError, error):
                    self.place("right_near")
                self.assertEqual(self.moves[-1]["subtask"]["action"], "handoff_retreat")
                self.assertEqual(self.grips()[-1], ("left", 0.))
                self.assertEqual(sum(path == "joints" for path, _ in self.http.calls), 1)

    def test_right_far_contact_goes_to_support_check_without_extra_descent(self):
        # 现场第 21 帧，实测指垫下降 124.55 mm，转角 3.518°。
        start = EndPose("right_zero", (.304419291, .143861303, .183278789), (.292410, 34.530945, .951478))
        actual = EndPose("right_zero", (.306541736, .143964911, .051610661), (1.352767, 31.150135, 1.133459))

        def plan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "tray_down":
                self.moves.append(data)
                return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=True,
                                   frame=start.frame, position_m=(*start.position_m[:2], .0366),
                                   rpy_deg=start.rpy_deg))
            return self.model(**request)

        self.api.chat.completions.create.side_effect = plan
        for supported in (True, False):
            with self.subTest(supported=supported):
                self.reset()
                send = self.http._call
                def contact(path, body=None, **kwargs):
                    result = send(path, body, **kwargs)
                    if path == "pose":
                        step = self.moves[-1]
                        if (step["subtask"]["action"] == "above_tray"
                                and dist(body["xyz"], step["reference"]["goal"]["position_m"]) < 1e-6):
                            self.http.positions["right"] = start
                        if step["subtask"]["action"] == "tray_down":
                            self.http.positions["right"] = actual
                    return result
                self.http._call = contact
                if supported:
                    self.place("right_far")
                    self.assertEqual(self.grips()[-1], ("right", 0.))
                else:
                    def deny_tray(**request):
                        data = unpack(request)
                        if data.get("checkpoint") == "release" and data["arm"] == "right":
                            self.deny = "release"
                        return plan(**request)
                    self.api.chat.completions.create.side_effect = deny_tray
                    with self.assertRaisesRegex(RobotError, "release"):
                        self.place("right_far")
                    self.assertEqual(self.http.grips["right"], .39)
                    self.assertEqual(self.moves[-1]["subtask"]["action"], "tray_down")
                downs = [m for m in self.moves if m["subtask"]["action"] == "tray_down"]
                self.assertEqual(len(downs), 1)
                self.assertEqual(downs[0]["subtask_start"]["position_m"], list(start.position_m))
                release = next(c for c in self.checks if c["checkpoint"] == "release" and c["arm"] == "right")
                self.assertGreater(release["capture_seq"], downs[0]["capture_seq"])
                self.assertEqual(release["endpoints"]["right"]["position_m"], list(actual.position_m))

    def test_left_tray_contact_does_not_require_minimum_descent(self):
        send = self.http._call
        def contact(path, body=None, **kwargs):
            result = send(path, body, **kwargs)
            if (path == "pose" and self.moves[-1]["subtask"]["action"] == "tray_down"
                    and self.moves[-1]["previous_target"] is not None):
                p = self.http.positions["left"]
                x, y, z = p.position_m
                self.http.positions["left"] = EndPose(p.frame, (x+.012, y, z+.02), p.rpy_deg)
            return result
        self.http._call = contact
        self.place("left_near")
        self.assertEqual(self.grips()[-1], ("left", 0.))
        self.assertEqual(self.checks[-1]["checkpoint"], "joint_home")

    def test_right_far_replans_above_tray_after_singularity(self):
        error = "逆解在奇异点附近不连续，未下发运动"
        def plan(**request):
            data = unpack(request)
            if data.get("subtask_number") == 10 and not self.http.pose_failures:
                self.http.pose_failures[self.http.pose_count+1] = dict(
                    state="failed", phase="planning", progress=0., error=error)
                self.moves.append(data)
                return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=False,
                                   frame="right_zero", position_m=[.27, .122, .295], rpy_deg=[5.5, 32., 16.5]))
            return self.model(**request)
        self.api.chat.completions.create.side_effect = plan
        self.assertEqual(self.cli("right_far", "--execute", "--confirmation-mode", "free"), 0)
        first, retry = [m for m in self.moves if m["subtask_number"] == 10][:2]
        failure, = retry["rejected_plans"]
        self.assertEqual(failure["error"], error)
        self.assertFalse(failure["motion_sent"])
        self.assertEqual(failure["target"]["position_m"], [.27, .122, .295])
        self.assertGreater(retry["capture_seq"], first["capture_seq"])
        self.assertEqual(retry["arms"]["right"], first["arms"]["right"])
        self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"], [["left"], ["right"]])

    def test_human_checks_and_rejected_plan(self):
        self.http.pose_failures[1] = dict(state="failed", phase="planning", progress=0., error="路径不可达，未下发运动")
        planner = self.model
        def replan(**request):
            result = planner(**request)
            if len(self.moves) == 1:
                msg = result.choices[0].message
                raw = json.loads(msg.content)
                raw["position_m"][0] -= .005
                msg.content = json.dumps(raw)
            return result
        self.api.chat.completions.create.side_effect = replan
        points = []
        self.place(confirmation=lambda point: points.append(point) or True)
        self.assertFalse(self.moves[1]["rejected_plans"][0]["motion_sent"])
        self.assertGreater(self.moves[1]["capture_seq"], self.moves[0]["capture_seq"])
        releases = [point.prompt for point in points if point.word == "release"]
        self.assertIn("桌面", releases[0])
        self.assertIn("托盘", releases[1])
        self.assertEqual([p.word for p in points[-3:]], ["placed", "close_empty", "joint_home"])

    def test_support_or_handoff_denied_no_release(self):
        for slot in ("left_near", "right_far"):
            with self.subTest(slot=slot):
                self.reset()
                self.deny = "release"
                with self.assertRaisesRegex(RobotError, "release"):
                    self.place(slot)
                self.assertNotIn(("left", 1.526), self.grips())
                self.assertIsNone(self.http._token)

    def test_tray_support_denied_no_final_release(self):
        def check(point):
            return not (point.word == "release" and "托盘" in point.prompt)
        for slot in ("left_far", "right_near"):
            self.reset()
            with self.assertRaisesRegex(RobotError, "release"):
                self.place(slot, confirmation=check)
            self.assertLess(self.http.grips[POSITION_SIDES[slot]], 1.)
            self.assertNotIn("tray_retreat", [m["subtask"]["action"] for m in self.moves])

    def test_success_after_one_or_two_misses(self):
        for slot, misses in (("right_near", 1), ("right_far", 2)):
            with self.subTest(slot=slot):
                self.reset()
                self.http.empty_close_rad = .01
                def retry(**request):
                    data = unpack(request)
                    if len(data.get("handoff_misses", [])) == misses:
                        self.http.empty_close_rad = .39
                    return self.model(**request)
                self.api.chat.completions.create.side_effect = retry
                self.place(slot)
                retries = [m for m in self.moves if "handoff_misses" in m]
                checks = [c for c in self.checks if c["checkpoint"] == "handoff_retry"]
                self.assertEqual(len(retries), misses)
                self.assertEqual(len(checks), misses)
                for n, (m, check) in enumerate(zip(retries, checks), 1):
                    self.assertEqual(m["subtask"]["action"], "receive")
                    self.assertEqual(m["arm"], "right")
                    self.assertGreater(m["capture_seq"], check["capture_seq"])
                    self.assertEqual(m["arms"]["right"]["opening_rad"], 1.526)
                    self.assertEqual(len(m["handoff_misses"]), n)
                    last = m["handoff_misses"][-1]
                    self.assertEqual(last["right_closed_rad"], .01)
                    self.assertEqual(last["right_before_close"], m["subtask_start"])
                    self.assertEqual(last["left_held"], m["arms"]["left"]["endpoint"])
                self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.)]*(misses+1) +
                                 [("left", 1.526), ("left", 0.), ("right", 1.526), ("right", 0.)])
                self.assertEqual(self.checks[-1]["checkpoint"], "joint_home")

    def test_three_empty_closures_stop_with_left_holding(self):
        self.http.empty_close_rad = 0.
        with self.assertRaisesRegex(PlanError, "已用完 2 次"):
            self.place("right_far")
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.)]*3)
        self.assertEqual(len([m for m in self.moves if "handoff_misses" in m]), 2)
        self.assertEqual(self.http.grips["left"], .49)
        self.assertIsNone(self.http._token)

    def test_intermediate_steps_also_consume_retry_budget(self):
        self.http.empty_close_rad = .01
        def intermediate(**request):
            result = self.model(**request)
            if "handoff_misses" in unpack(request):
                msg = result.choices[0].message
                msg.content = json.dumps(dict(json.loads(msg.content), is_final_step=False))
            return result
        self.api.chat.completions.create.side_effect = intermediate
        with self.assertRaisesRegex(PlanError, "限定轮数"):
            self.place("right_near")
        self.assertEqual(len([m for m in self.moves if "handoff_misses" in m]), 2)
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.), ("right", 1.526)])

    def test_empty_closure_requires_fresh_confirmation(self):
        self.http.empty_close_rad = .01
        self.deny = "handoff_retry"
        with self.assertRaisesRegex(RobotError, "handoff_retry"):
            self.place("right_far")
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.)])
        self.assertFalse(any("handoff_misses" in m for m in self.moves))

    def test_loss_of_left_grip_aborts_before_reopening_right(self):
        self.http.empty_close_rad = 0.
        def lose(point):
            if point.word == "handoff_retry":
                self.http.grips["left"] = .01
            return True
        with self.assertRaisesRegex(RobotError, "夹持开度"):
            self.place("right_near", confirmation=lose)
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.)])

    def test_old_calibration_falls_back_to_closed_pair(self):
        cal = calibration("right_far")
        del cal["place_receive_pregrasp_reference"]
        ref = references(cal, PlaceTarget("blue", "right_far"))
        self.assertEqual(ref["receive"]["goal"], cal["receive_closed_reference"]["right"])

    def test_unstable_right_grip_never_opens_left(self):
        self.http.empty_close_rad = .08
        with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: self.http.t), \
                self.assertRaises(RobotTimeout):
            self.place("right_near")
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.)])

    def test_loss_during_move_stops_without_open(self):
        self.http.grip_changes[1] = .02
        with self.assertRaisesRegex(RobotError, "开度异常"):
            self.place()
        self.assertFalse(self.grips())

    def test_start_or_final_not_confirmed(self):
        for name in ("place_start", "placed"):
            self.reset()
            self.deny = name
            with self.assertRaisesRegex(RobotError, name):
                self.place()
            if name == "place_start":
                self.assertFalse(self.moves)
            else:
                self.assertEqual(self.grips()[-1], ("left", 1.526))
                self.assertFalse(any(k == "joints" for k, _ in self.http.calls))

    def test_table_contact_at_89_07_mm_goes_to_release_check_without_extra_descent(self):
        for supported in (True, False):
            with self.subTest(supported=supported):
                self.reset()
                send = self.http._call
                def contact(path, body=None, **kwargs):
                    result = send(path, body, **kwargs)
                    if (path == "pose" and self.moves[-1]["subtask"]["action"] == "table_down"
                            and self.moves[-1]["previous_target"] is not None):
                        p = self.http.positions["left"]
                        x, y, z = self.moves[-1]["subtask_start"]["position_m"]
                        self.http.positions["left"] = EndPose(p.frame, (x+.00072, y, z-.08907), p.rpy_deg)
                    return result
                self.http._call = contact
                if supported:
                    self.place("left_far")
                    self.assertEqual(self.grips()[0], ("left", 1.526))
                else:
                    self.deny = "release"
                    with self.assertRaisesRegex(RobotError, "release"):
                        self.place("left_far")
                    self.assertFalse(self.grips())
                downs = [m for m in self.moves if m["subtask"]["action"] == "table_down"]
                self.assertEqual(len(downs), 2)
                release = next(c for c in self.checks if c["checkpoint"] == "release")
                self.assertIn("桌面", release["requirement"])
                self.assertGreater(release["capture_seq"], downs[-1]["capture_seq"])
                self.assertAlmostEqual(downs[0]["subtask_start"]["position_m"][2]
                                       - release["endpoints"]["left"]["position_m"][2], .08907)

    def test_nonvertical_or_excessive_descent_stops(self):
        for dx, dz in ((.03, -.10), (0., -.11)):
            self.reset()
            def wrong(**request):
                data = unpack(request)
                if data.get("subtask", {}).get("action") == "table_down":
                    p = data["subtask_start"]
                    p["position_m"][0] += dx
                    p["position_m"][2] += dz
                    return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=True, **p))
                return self.model(**request)
            self.api.chat.completions.create.side_effect = wrong
            with self.assertRaisesRegex(PlanError, "下降"):
                self.place()
            self.assertFalse(self.grips())

    def test_invalid_calibration_and_initial_grip(self):
        cal = calibration("right_near")
        del cal["right_tray_lift_reference"]
        with self.assertRaisesRegex(PlanError, "缺少"):
            references(cal, PlaceTarget("red", "right_near"))
        with self.assertRaisesRegex(PlanError, "原瓶位"):
            references(cal, PlaceTarget("red", "right_far"))
        self.http.grips["left"] = 0.
        with self.assertRaisesRegex(RobotError, "持瓶"):
            self.place()
        self.assertFalse(self.http.calls)

    def test_held_bottle_and_trip_log(self):
        record = BottleDetection(42, "red", "right", (1, 1), None, (1, 3), "right_far")
        held = HeldBottle("old", "red", "left", None, .45, record)
        self.assertEqual(original_target(held), PlaceTarget("red", "right_far"))
        with self.assertRaises(PlanError):
            original_target(HeldBottle("old", "blue", "left", None, .45, record))
        with TemporaryDirectory() as td:
            path = Path(td)/"outbound.json"
            step = dict(trial="pick", color="red", position="right_far", ok=True)
            log = dict(direction="outbound", color="red", server="offline.invalid:50051", steps=[step])
            path.write_text(json.dumps(log))
            self.assertEqual(read_target(path, "offline.invalid:8088"), original_target(held))
            self.assertEqual(main(["--outbound-log", str(path)]), 0)
            with self.assertRaises(RobotError):
                read_target(path, "other.invalid")
            step["ok"] = False
            path.write_text(json.dumps(log))
            with self.assertRaises(RobotError):
                read_target(path, None)

    def test_blocked_path_or_stale_frame_never_moves(self):
        for blocked in (True, False):
            self.reset()
            def unsafe(**request):
                data = unpack(request)
                return answer(dict(capture_seq=data["capture_seq"] if blocked else -1, blocked=blocked,
                                   is_final_step=True, frame="left_zero", position_m=[.12, 0, .1], rpy_deg=[0]*3))
            self.api.chat.completions.create.side_effect = unsafe
            with self.assertRaisesRegex(PlanError, "净空|帧号"):
                self.place(confirmation=lambda point: True)
            self.assertEqual(self.http.pose_count, 0)
            self.assertFalse(self.grips())

    def test_incomplete_handoff_never_starts_tray_motion(self):
        self.deny = "handoff"
        with self.assertRaisesRegex(RobotError, "handoff"):
            self.place("right_far")
        self.assertEqual(self.moves[-1]["subtask"]["action"], "handoff_retreat")
        self.assertEqual(self.http.grips["right"], .39)

    def test_wrong_home_pose_rejected_before_acquire(self):
        readings = self.http.readings
        def off_home():
            status = readings()
            status["readings"]["right_joints"]["position"][2] = .15
            return status
        self.http.readings = off_home
        with self.assertRaisesRegex(RobotError, "回零"):
            self.place()
        self.assertFalse(self.http.calls)

    def test_below_left_tray_limit_never_executes(self):
        def low(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "tray_down":
                p = data["subtask_start"]
                p["position_m"][2] -= .1
                return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=True, **p))
            result = self.model(**request)
            if data.get("subtask", {}).get("action") == "above_tray":
                msg = result.choices[0].message
                raw = json.loads(msg.content)
                if raw["is_final_step"]:
                    raw["position_m"][2] -= .003
                    msg.content = json.dumps(raw)
            return result
        self.api.chat.completions.create.side_effect = low
        with self.assertRaisesRegex(PlanError, "高度越界"):
            self.place()
        self.assertEqual(self.grips(), [("left", 1.526), ("left", 0.)])
        self.assertGreater(self.http.positions["left"].position_m[2], .12)

    def test_check_read_only(self):
        with patch("grab_and_move.test.live_place.PickHTTP", return_value=self.http):
            self.assertEqual(main(["--server", "offline.invalid", "--position", "right_near",
                                   "--color", "green", "--check"]), 0)
        self.assertFalse(self.http.calls)
        self.api.chat.completions.create.assert_not_called()
