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
from grab_and_move.test.test_pick_vision import answer, checkpoint_answer, unpack
from robot.errors import RobotError, RobotTimeout


def calibration(slot):
    common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")
    return position_calibration(DEFAULT_CALIBRATION_DIR, common, slot)


class PlaceHTTP(Console):
    left_empty_rad = 0.
    right_empty_rad = 0.
    regrasped = False

    def _call(self, path, body=None, *, timeout_s=1.):
        result = super()._call(path, body, timeout_s=timeout_s)
        if path == "gripper" and body["target"] == 0.:
            arm = body["side"]
            if self.regrasped:
                self.grips[arm] = getattr(self, arm+"_empty_rad")
            else:
                self.regrasped = True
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

    def reset(self, side="left"):
        self.http = PlaceHTTP()
        self.http.grips.update({a: .49 if a == side else 0. for a in ("left", "right")})
        self.http.closures = iter([.39])
        self.moves, self.checks = [], []
        self.deny = None

    def model(self, **request):
        data = unpack(request)
        self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
        seq = data["capture_seq"]
        if "checkpoint" in data:
            self.checks.append(data)
            name = data["checkpoint"]
            return checkpoint_answer(seq, name, name != self.deny)
        self.moves.append(deepcopy(data))
        p = data["arms"][data["arm"]]["endpoint"]
        action = data["subtask"]["action"]
        final = True
        if "vertical_delta_m" in data:
            # 从实测起点计算总行程，下降拆成两步。
            dz = data["vertical_delta_m"]
            if action == "table_down" and data["position"].endswith("_near"):
                dz = -.0937
            if dz < 0 and data["previous_target"] is None:
                dz /= 2
                final = False
            p["position_m"][2] = data["subtask_start"]["position_m"][2]+dz
        elif "goal" in data["reference"]:
            goal = data["reference"]["goal"]
            if action == "above_tray" and data["position"].endswith("_near"):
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

    def test_free_cli_plans_all_slots_without_prompts_or_checkpoint_requests(self):
        for slot, side in POSITION_SIDES.items():
            with self.subTest(slot=slot):
                self.reset(side)
                self.api.chat.completions.create.reset_mock()
                self.assertEqual(self.cli(slot, "--execute", "--confirmation-mode", "free"), 0)
                self.assertFalse(self.checks)
                self.assertEqual(self.api.chat.completions.create.call_count, len(self.moves))
                self.assertEqual(self.http.pose_count, len(self.moves))
                self.assertEqual(self.moves[-1]["subtask"]["action"], "tray_retreat")
                self.assertEqual(self.grips()[-1], (side, 0.))
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"][-1], [side])
                self.assertEqual(self.http.calls[-1][0], "control/release")

    def test_descent_connection_retry_does_not_repeat_motion_or_release_on_failure(self):
        for failures in (2, 6):
            with self.subTest(failures=failures):
                self.reset("right")
                attempts = []
                def disconnect(**request):
                    data = unpack(request)
                    if data["subtask"]["action"] == "tray_down" and data["previous_target"] is not None:
                        if attempts:
                            self.assertEqual(request["timeout"], 15.)
                        attempts.append((data["capture_seq"], self.http.pose_count, self.grips()))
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

    def test_free_cli_keeps_grip_feedback_and_automatic_still_reviews(self):
        self.reset("right")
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
                self.reset(side)
                self.place(slot)
                self.assertEqual(self.grips(), [(side, 1.526), (side, 0.)]*2)
                self.assertTrue(all(move["arm"] == side for move in self.moves))
                far = slot.endswith("_far")
                expected = ["above_table", "table_down", "table_grasp", "lift", "above_tray", "tray_down", "tray_retreat"]
                if not far:
                    expected.insert(2, "table_retreat")
                self.assertEqual(list(dict.fromkeys(m["subtask"]["action"] for m in self.moves)), expected)
                cal = calibration(slot)
                for move in self.moves:
                    ref = move["reference"]
                    for p in ref.values():
                        self.assertEqual(p["frame"], side+"_zero")
                    if move["subtask"]["action"] == "table_grasp":
                        key = "_table_release_reference" if far else "_table_place_reference"
                        self.assertEqual(ref["goal"], json.loads(json.dumps(cal[side+key])))
                self.assertEqual([b["sides"] for k,b in self.http.calls if k == "joints"], [[side]])

    def test_final_empty_close_incomplete_blocks_same_arm_home(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.reset(side)
                setattr(self.http, side+"_empty_rad", .35)
                with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: self.http.t), \
                        self.assertRaisesRegex(RobotTimeout, "未闭合到位"):
                    self.place(side+"_near")
                self.assertEqual(self.grips()[-1], (side, 0.))
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"],
                                 [])

    def test_final_right_home_checks_right_arm_feedback(self):
        for error, change in (
            ("右臂回零失败", lambda s: s["job"].update(state="failed")),
            ("右臂回零后最大关节偏差", lambda s: s["readings"]["right_joints"].update(position=[.12]*6)),
            ("右臂回零任务或关节反馈超时", lambda s: s["reading_times"].update(right_joints=s["job"]["finished"]-1)),
            ("未保持闭合", lambda s: s["readings"]["right_grip"].update(position=.2)),
        ):
            with self.subTest(error=error):
                self.reset("right")
                read = self.http.readings
                def readings():
                    status = read()
                    if status["job"].get("kind") == "joints" and self.http.grips["right"] == 0.:
                        change(status)
                    return status
                self.http.readings = readings
                with self.assertRaisesRegex(RobotError, error):
                    self.place("right_far")
                self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"], [["right"]])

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

    def test_far_uses_measured_horizontal_poses_in_reverse_order(self):
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                slot = arm+"_far"
                self.reset(arm)
                self.place(slot)
                raw = json.loads((DEFAULT_CALIBRATION_DIR / (slot+".json")).read_text())
                def pose(key):
                    return {k: raw[key+"_reference"][k] for k in ("frame", "position_m", "rpy_deg")}
                moves = {m["subtask"]["action"]: m for m in self.moves}
                refs = {k: v["reference"] for k, v in moves.items()}
                low = pose("table_in_place_closed")
                high = pose(arm+"_table_release")
                self.assertEqual(refs["table_down"]["goal"], low)
                above = refs["above_table"]["goal"]
                self.assertEqual(above["position_m"][:2], low["position_m"][:2])
                self.assertAlmostEqual(above["position_m"][2], low["position_m"][2]+.1)
                self.assertEqual(above["rpy_deg"], [0.]*3)
                self.assertEqual(refs["table_grasp"], dict(origin=pose("table_in_place"), goal=high))
                self.assertEqual(refs["lift"], dict(origin=high, goal=pose(arm+"_table_above")))
                self.assertEqual(refs["above_tray"]["goal"], pose("tray_lift"))
                self.assertEqual(refs["tray_down"], dict(origin=pose("tray_lift"), goal=pose("tray_grasp")))
                self.assertEqual(refs["tray_retreat"], dict(origin=pose("tray_pregrasp"), goal=pose("tray_above")))
                for action, following in (("table_grasp", "lift"), ("lift", "above_tray"), ("above_tray", "tray_down")):
                    self.assertNotIn("vertical_delta_m", moves[action])
                    expected = refs[action]["goal"]
                    actual = moves[following]["subtask_start"]
                    for field in ("position_m", "rpy_deg"):
                        self.assertLess(dist(expected[field], actual[field]), 1e-10)
                self.assertAlmostEqual(moves["tray_down"]["vertical_delta_m"],
                                       pose("tray_grasp")["position_m"][2]-pose("tray_lift")["position_m"][2])
                self.assertFalse(any("tray_height_limits" in m for m in self.moves))
                self.assertNotIn("斜", "".join(self.moves[0]["full_task"]))
                self.assertEqual(len(self.moves[0]["full_task"]), 12)
                self.assertGreater(sum(m["subtask"]["action"] == "above_tray" for m in self.moves), 2)

    def test_far_table_regrasp_replans_without_sending_wrong_targets(self):
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                self.reset(arm)
                attempts = []
                def plan(**request):
                    data = unpack(request)
                    if data.get("subtask", {}).get("action") != "table_grasp":
                        return self.model(**request)
                    attempts.append((data, self.http.pose_count))
                    p = deepcopy(data["reference"]["goal"])
                    if len(attempts) == 1:
                        p["position_m"][0] += .01
                    elif len(attempts) == 2:
                        p["rpy_deg"][2] = 5.
                    elif len(attempts) == 3:
                        p["position_m"][2] = data["subtask_start"]["position_m"][2]-.01
                    elif len(attempts) == 4:
                        p["position_m"][2] += .01
                    else:
                        return self.model(**request)
                    return answer(dict(capture_seq=data["capture_seq"], blocked=False,
                                       is_final_step=len(attempts) != 3, **p))
                self.api.chat.completions.create.side_effect = plan
                self.place(arm+"_far", confirmation=ConfirmationFree())
                self.assertEqual(len(attempts), 5)
                self.assertEqual(len({count for _, count in attempts}), 1)
                last = attempts[-1][0]
                self.assertEqual(len(last["rejected_plans"]), 4)
                self.assertTrue(all(not failure["motion_sent"] for failure in last["rejected_plans"]))
                start = last["subtask_start"]["position_m"]
                target = last["reference"]["goal"]
                self.assertNotIn("in_place_target", last)
                self.assertNotEqual(target["rpy_deg"], [0.]*3)
                self.assertGreater(target["position_m"][2], start[2])
                self.assertEqual(self.grips(), [(arm, 1.526), (arm, 0.)]*2)

    def test_far_rejects_wrong_final_pose_and_restores_rounded_goal(self):
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                self.reset(arm)
                failed = {}
                goals = {}
                def plan(**request):
                    data = unpack(request)
                    reply = self.model(**request)
                    action = data["subtask"]["action"]
                    message = reply.choices[0].message
                    result = json.loads(message.content)
                    if action in ("table_grasp", "lift", "above_tray") and result["is_final_step"]:
                        goal = data["reference"]["goal"]
                        goals[action] = goal
                        if action not in failed:
                            failed[action] = self.http.pose_count
                            result["rpy_deg"] = [0., 0., 0.]
                        else:
                            self.assertEqual(failed[action], self.http.pose_count)
                            self.assertIn("reference.goal", data["rejected_plans"][-1]["error"])
                            result["position_m"] = [round(x, 3) for x in goal["position_m"]]
                            result["rpy_deg"] = [round(x, 1) for x in goal["rpy_deg"]]
                        message.content = json.dumps(result)
                    return reply
                self.api.chat.completions.create.side_effect = plan
                self.place(arm+"_far", confirmation=ConfirmationFree())
                self.assertEqual(list(goals), ["table_grasp", "lift", "above_tray"])
                commands = [body for path, body in self.http.calls if path == "pose"]
                for goal in goals.values():
                    self.assertTrue(any(list(cmd["xyz"]) == goal["position_m"] and
                                        list(cmd["rpy"]) == list(map(radians, goal["rpy_deg"])) for cmd in commands))

    def test_far_missing_or_reversed_references_fail_before_control(self):
        for arm in ("left", "right"):
            slot = arm+"_far"
            target = PlaceTarget("green", slot)
            self.reset(arm)
            for key in ("table_in_place_closed", "table_release", "tray_above", "tray_lift", "tray_grasp"):
                with self.subTest(slot=slot, key=key):
                    cal = calibration(slot)
                    del cal[arm+"_"+key+"_reference"]
                    with self.assertRaisesRegex(PlanError, "缺少放瓶参考"):
                        run_place(self.http, target, cal, self.planner)
            cal = calibration(slot)
            cal[arm+"_tray_lift_reference"] = cal[arm+"_tray_grasp_reference"]
            with self.assertRaisesRegex(PlanError, "参考高度顺序错误"):
                run_place(self.http, target, cal, self.planner)
            self.assertFalse(self.http.calls)
            self.assertFalse(self.moves)

    def test_far_cannot_substitute_common_near_table_height(self):
        common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")
        raw = json.loads((DEFAULT_CALIBRATION_DIR / "left_far.json").read_text())
        del raw["left_table_above_reference"]
        with TemporaryDirectory() as directory:
            (Path(directory) / "left_far.json").write_text(json.dumps(raw))
            cal = position_calibration(Path(directory), common, "left_far")
            with self.assertRaisesRegex(PlanError, "缺少放瓶参考 left_table_above_reference"):
                references(cal, PlaceTarget("blue", "left_far"))

    def test_far_tray_descent_cannot_exceed_calibrated_distance(self):
        def wrong(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "tray_down":
                p = data["subtask_start"]
                p["position_m"][2] += data["vertical_delta_m"]-.003
                return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=True, **p))
            return self.model(**request)
        self.api.chat.completions.create.side_effect = wrong
        for arm in ("left", "right"):
            self.reset(arm)
            with self.assertRaisesRegex(PlanError, "下降"):
                self.place(arm+"_far")
            self.assertEqual(self.grips(), [(arm, 1.526), (arm, 0.)])

    def test_right_far_table_regrasp_recovers_502_without_replaying_move(self):
        self.reset("right")

        def plan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "table_grasp":
                self.http.lost_pose_replies.add(self.http.pose_count+1)
            return self.model(**request)

        self.api.chat.completions.create.side_effect = plan
        self.place("right_far", confirmation=ConfirmationFree())
        self.assertTrue(self.http.lost_pose_replies)
        self.assertEqual(self.http.pose_count, len(self.moves))
        self.assertEqual(self.grips(), [("right", 1.526), ("right", 0.), ("right", 1.526), ("right", 0.)])
        self.assertNotIn("stop", dict(self.http.calls))

    def test_pose_502_with_grip_loss_stops_before_release_or_replan(self):
        self.reset("right")
        self.http.lost_pose_replies.add(1)
        self.http.grip_changes[1] = .02
        with self.assertRaisesRegex(RobotError, "夹持开度异常"):
            self.place("right_far", confirmation=ConfirmationFree())
        self.assertEqual(self.http.pose_count, 1)
        self.assertFalse(self.grips())
        self.assertEqual([key for key, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_right_far_replans_above_tray_after_singularity(self):
        self.reset("right")
        error = "逆解在奇异点附近不连续，未下发运动"
        def plan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "above_tray" and not self.http.pose_failures:
                self.http.pose_failures[self.http.pose_count+1] = dict(
                    state="failed", phase="planning", progress=0., error=error)
                self.moves.append(data)
                p = deepcopy(data["arms"]["right"]["endpoint"])
                p["position_m"][0] += .01
                return answer(dict(capture_seq=data["capture_seq"], blocked=False, is_final_step=False, **p))
            return self.model(**request)
        self.api.chat.completions.create.side_effect = plan
        self.assertEqual(self.cli("right_far", "--execute", "--confirmation-mode", "free"), 0)
        first, retry = [m for m in self.moves if m["subtask"]["action"] == "above_tray"][:2]
        failure, = retry["rejected_plans"]
        self.assertEqual(failure["error"], error)
        self.assertFalse(failure["motion_sent"])
        self.assertAlmostEqual(failure["target"]["position_m"][0], first["arms"]["right"]["endpoint"]["position_m"][0]+.01)
        self.assertGreater(retry["capture_seq"], first["capture_seq"])
        self.assertEqual(retry["arms"]["right"], first["arms"]["right"])
        self.assertEqual([b["sides"] for k, b in self.http.calls if k == "joints"], [["right"]])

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

    def test_table_support_denied_no_release(self):
        for slot in ("left_near", "right_far"):
            with self.subTest(slot=slot):
                self.reset(POSITION_SIDES[slot])
                self.deny = "release"
                with self.assertRaisesRegex(RobotError, "release"):
                    self.place(slot)
                self.assertFalse(self.grips())
                self.assertIsNone(self.http._token)

    def test_tray_support_denied_no_final_release(self):
        def check(point):
            return not (point.word == "release" and "托盘" in point.prompt)
        for slot in ("left_far", "right_near"):
            self.reset(POSITION_SIDES[slot])
            with self.assertRaisesRegex(RobotError, "release"):
                self.place(slot, confirmation=check)
            self.assertLess(self.http.grips[POSITION_SIDES[slot]], 1.)
            self.assertNotIn("tray_retreat", [m["subtask"]["action"] for m in self.moves])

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
        del cal["right_table_place_reference"]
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
        held = HeldBottle("old", "red", "right", None, .45, record)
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
            path.write_text(json.dumps(dict(log, arm="left")))
            with self.assertRaisesRegex(RobotError, "持瓶臂与原瓶位不符"):
                read_target(path, None)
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
        self.reset("right")
        with patch("grab_and_move.test.live_place.PickHTTP", return_value=self.http):
            self.assertEqual(main(["--server", "offline.invalid", "--position", "right_near",
                                   "--color", "green", "--check"]), 0)
        self.assertFalse(self.http.calls)
        self.api.chat.completions.create.assert_not_called()
