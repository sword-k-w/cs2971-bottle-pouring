"""真机入口回归。控制台和模型在进程内替代，不连接设备或付费 API。"""

from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from math import degrees, radians
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move.pick import pick_bottle
from grab_and_move.pick_check import CheckResult, human_check
from grab_and_move.pick_gpt import EndPose, ImageSet, gpt_pose_planner
from grab_and_move.pick_plan import PlanError
from grab_and_move.test.live_pick import ReportPlanner, load_calibration, main
from grab_and_move.test.pick_console import CAMERAS, LivePick, PickHTTP, SIDES, endpoint, stationary
from grab_and_move.test.test_pick_vision import answer, observation, unpack
from robot.errors import RobotError, RobotTimeout

CAL = dict(id="test", lift_m=.4, neutral_origin_m={"left": [.3, .2, .5], "right": [.3, -.2, .5]},
           tcp_offset_m={arm: [.08, 0, 0] for arm in SIDES}, grip_range_rad={arm: [.25, .6] for arm in SIDES},
           cameras={key: {"test": True} for key in ("head_rgb", "head_depth", "left_wrist_rgb", "right_wrist_rgb")})


class Console(PickHTTP):
    def __init__(self):
        super().__init__("offline.invalid")
        self.calls = []
        self.positions = {arm: EndPose(arm+"_zero", (.1, 0., .1), (0., 0., 0.)) for arm in SIDES}
        self.grips = dict.fromkeys(SIDES, 1.526)
        self.closures = iter(())
        self.t = 100.
        self.job = {}
        self.pose_failures = {}
        self.pose_count = 0
        self.mode = 1

    def capture(self, seq, timeout_s=3.):
        return self.status(), ImageSet(seq, observation(seq).frames), self.status()

    def readings(self):
        self.t += .2
        safety = dict(emergency_stop_active=False, fault_alerts=[],
                      component_health=dict.fromkeys(("chassis", "head", "body", "left_arm", "right_arm",
                                                      "left_gripper", "right_gripper"), "ok"))
        health = dict(safety=safety, health=dict(active_error_count=0), motion=dict(is_navigating=False),
                      execution=dict(arm_state_left="idle", arm_state_right="idle"),
                      energy=dict(has_power_fault=False, is_charging=False))
        odom = dict(twist=dict(twist=dict(linear=dict(x=0, y=0), angular=dict(z=0))),
                    pose=dict(pose=dict(position=dict(x=0, y=0), orientation=dict(x=0,y=0,z=0,w=1))))
        r = dict(health=health, mode=dict(mode=self.mode), head=dict(yaw=0., pitch=0.),
                 lift=dict(position=.4), odom=odom)
        for arm, pose in self.positions.items():
            q = pose.pinch((0., 0., 0.)).quaternion()
            r[arm+"_pose"] = dict(header=dict(frame_id=arm+"_arm_neutral"),
                                  pose=dict(position=dict(zip("xyz", pose.position_m)),
                                            orientation=dict(zip("xyzw", q))))
            r[arm+"_grip"] = dict(position=self.grips[arm])
            r[arm+"_joints"] = dict(position=[0.]*6, velocity=[0.]*6)
        return dict(time=self.t, readings=r, reading_times=dict.fromkeys(r, self.t), job=dict(self.job),
                    connected=True, estopped=False, mine=bool(self._token), owned=bool(self._token),
                    limits={a: dict(gripper_open_rad=1.526, gripper_closed_rad=0.) for a in SIDES},
                    drive=dict(enabled=False))

    def _call(self, path, body=None, *, timeout_s=1.):
        if path.startswith("status"):
            return self.readings()
        self.calls.append((path, body))
        if path == "control/acquire":
            return {"token": "offline"}
        if not self._token:
            raise AssertionError("控制权缺失")
        if path == "pose":
            arm = body["side"]
            self.pose_count += 1
            self.job = dict(id=len(self.calls), kind="pose-"+arm, state="succeeded", progress=1., finished=self.t)
            if self.pose_count in self.pose_failures:
                self.job.update(self.pose_failures[self.pose_count])
            else:
                self.positions[arm] = EndPose(arm+"_zero", tuple(body["xyz"]), tuple(map(degrees, body["rpy"])))
            return dict(job_id=self.job["id"])
        if path == "gripper":
            self.grips[body["side"]] = body["target"] or next(self.closures, .42)
        return {"ok": True}


class LivePickTest(TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("grab_and_move.test.pick_console.sleep"))
        self.inputs = self.enterContext(patch("builtins.input", side_effect=self.respond))
        self.api = Mock()
        self.api.chat.completions.create.side_effect = self.model
        self.side = "right"
        self.color = "blue"
        self.http = Console()

    def respond(self, text):
        return "done" if "done" in text else text.split("输入 ")[1].split()[0]

    def model(self, **request):
        data = unpack(request)
        self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
        if "target_color" in data:
            self.assertEqual(data["target_color"], self.color)
            return answer(dict(capture_seq=1, target_color=self.color, side=self.side, bottle_center_pixel=[1, 2],
                               bottle_top_pixel=[1, 0], bottle_bottom_pixel=[1, 3]))
        self.assertEqual(data["color"], self.color)
        p = data["arms"][data["arm"]]["endpoint"]
        if data["subtask"]["action"] == "lift":
            p["position_m"][2] += .10
        else:
            p["position_m"][0] += .03
            p["rpy_deg"][1] = 12. if data["subtask"]["action"] != "regrasp" else 0.
        return answer(dict(capture_seq=data["capture_seq"], **p))

    def run_trial(self, checker=human_check, *, cal=CAL, max_rounds=12, resume=None):
        trial = LivePick(self.http, cal, resume=resume)
        with trial.session():
            return pick_bottle(trial, self.color, console=trial,
                               planner=ReportPlanner(gpt_pose_planner(self.api, "offline")), checker=checker,
                               max_rounds=max_rounds, resume_regrasp=trial.resume_plan,
                               resume_release=trial.resume_release)

    def regrasp_record(self):
        self.side, self.color = "left", "green"
        self.http.job = dict(id="prior", kind="pose-left", state="failed", phase="planning", progress=0.,
                             error="末端直线路径不可达或触及关节限位，未下发运动")
        self.http.positions["left"] = EndPose("left_zero", (.124746, .124809, -.042962),
                                             (.5197, 16.65485, -11.35483))
        return dict(action="regrasp", server="offline.invalid:8088", color="green", calibration_id="test",
                    arms={arm: asdict(self.http.positions[arm]) for arm in SIDES}, grips=self.http.grips.copy(),
                    job=self.http.job.copy(), head=[0., 0.], lift=.4, joints={arm: [0.]*6 for arm in SIDES},
                    base=self.http.readings()["readings"]["odom"]["pose"]["pose"],
                    rejected_target=dict(frame="left_zero", position_m=[.137, .119, -.123], rpy_deg=[0., 0., -11.5]))

    def release_record(self):
        saved = self.regrasp_record()
        self.http.job = dict(id="lower", kind="pose-left", state="succeeded", progress=1., error=None)
        self.http.grips["left"] = .539
        saved.update(action="release", job=self.http.job.copy(), grips=self.http.grips.copy())
        del saved["rejected_target"]
        return saved

    def run_resume_cli(self, saved):
        directory = Path(self.enterContext(TemporaryDirectory()))
        ref = dict(position_m=[.240208, .101511, -.096280], rpy_deg=[3.79, 5.015, -9.593])
        (directory/"cal.json").write_text(json.dumps(dict(CAL, left_table_regrasp_reference=ref)))
        (directory/"resume.json").write_text(json.dumps(saved))
        args = ["--server", "offline.invalid", "--color", "green", "--model", "offline",
                "--calibration", str(directory/"cal.json"), "--resume-"+saved["action"], str(directory/"resume.json")]
        self.enterContext(patch("grab_and_move.test.live_pick.PickHTTP", return_value=self.http))
        self.assertEqual(main(args+["--check"]), 0)
        self.assertFalse(self.http.calls)
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.enterContext(patch.dict("os.environ", OPENAI_API_KEY="offline"))
        sdk = Mock()
        sdk.OpenAI.return_value = nullcontext(self.api)
        self.enterContext(patch.dict("sys.modules", openai=sdk))
        self.assertEqual(main(args+["--execute"]), 0)
        return ref

    def test_resume_release_only_opens_after_confirmation_then_retreats(self):
        self.run_resume_cli(self.release_record())
        identify, retreat, grasp, lift = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual(identify["target_location"], "table_left_of_tray")
        self.assertEqual([p["subtask"]["action"] for p in (retreat, grasp, lift)], ["retreat", "regrasp", "lift"])
        self.assertEqual([self.respond(c.args[0]) for c in self.inputs.call_args_list],
                         ["resume", "table", "release", "move", "done", "move", "done", "close", "held", "move"])
        motions = [(k, b["side"], b.get("target")) for k, b in self.http.calls if k in ("pose", "gripper")]
        self.assertEqual(motions, [("gripper", "left", 1.526), ("pose", "left", None), ("pose", "left", None),
                                   ("gripper", "left", 0.), ("pose", "left", None)])

    def test_resume_release_typo_never_opens(self):
        self.inputs.side_effect = lambda text: "releasw" if "输入 release" in text else self.respond(text)
        with self.assertRaisesRegex(RobotError, "现场中止"):
            self.run_trial(resume=self.release_record())
        self.assertFalse(any(k in ("gripper", "pose") for k, _ in self.http.calls))

    def test_resume_release_rechecks_job_after_confirmation(self):
        def respond(text):
            if "输入 release" in text:
                self.http.job["id"] = "different"
            return self.respond(text)
        self.inputs.side_effect = respond
        with self.assertRaises(RobotError):
            self.run_trial(resume=self.release_record())
        self.assertFalse(any(k in ("gripper", "pose") for k, _ in self.http.calls))

    def test_resume_release_refuses_unfinished_job_or_lost_grip(self):
        for change in ("progress", "failed", "open", "slip"):
            with self.subTest(change=change):
                saved = self.release_record()
                if change == "progress":
                    self.http.job["progress"] = .99
                elif change == "failed":
                    self.http.job["state"] = "failed"
                elif change == "open":
                    self.http.grips["left"] = saved["grips"]["left"] = 1.526
                else:
                    self.http.grips["left"] = .4
                with self.assertRaises(RobotError):
                    self.run_trial(resume=saved)
                self.assertFalse(self.http.calls)

    def test_resume_cli_reidentifies_table_and_only_runs_remaining_steps(self):
        saved = self.regrasp_record()
        ref = self.run_resume_cli(saved)
        identify, grasp, lift = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual(identify["target_location"], "table_left_of_tray")
        self.assertEqual((grasp["subtask_number"], grasp["subtask"]["action"]), (9, "regrasp"))
        self.assertEqual(grasp["rejected_plans"][0]["target"], saved["rejected_target"])
        self.assertEqual(grasp["rejected_plans"][0]["error"], saved["job"]["error"])
        self.assertNotIn("left_tray_grasp", grasp)
        self.assertEqual(grasp["left_table_regrasp"]["reference_endpoint"], dict(ref, frame="left_zero"))
        self.assertNotIn("left_table_regrasp", lift)
        self.assertEqual(lift["subtask"]["action"], "lift")
        self.assertNotIn("rejected_plans", lift)
        self.assertEqual([k for k, _ in self.http.calls if k in ("pose", "gripper")], ["pose", "gripper", "pose"])
        self.assertEqual([b["target"] for k, b in self.http.calls if k == "gripper"], [0.])
        self.assertEqual([self.respond(c.args[0]) for c in self.inputs.call_args_list],
                         ["resume", "table", "move", "done", "close", "held", "move"])

    def test_resume_refuses_changed_job_or_robot_before_acquire(self):
        for change in ("job", "arm", "grip", "base"):
            with self.subTest(change=change):
                saved = self.regrasp_record()
                if change == "job":
                    saved["job"]["id"] = "other"
                elif change == "arm":
                    saved["arms"]["left"]["position_m"] = [.25, .11, .1]
                elif change == "base":
                    saved["base"]["position"]["x"] += .2
                else:
                    saved["grips"]["left"] = .4
                with self.assertRaises(RobotError):
                    self.run_trial(resume=saved)
                self.assertFalse(self.http.calls)
                self.api.chat.completions.create.assert_not_called()

    def test_resume_never_replays_failed_target_or_falls_back_to_tray(self):
        saved = self.regrasp_record()
        self.side = "right"
        with self.assertRaisesRegex(PlanError, "取消恢复"):
            self.run_trial(resume=saved)
        self.side = "left"
        def repeat(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            return answer(dict(capture_seq=data["capture_seq"], **saved["rejected_target"]))
        self.api.chat.completions.create.side_effect = repeat
        with self.assertRaisesRegex(PlanError, "重复"):
            self.run_trial(resume=saved)
        self.assertFalse(any(k in ("pose", "gripper") for k, _ in self.http.calls))

    def test_colors_and_handoff(self):
        for color in ("red", "green", "blue", "yellow"):
            for side in SIDES:
                with self.subTest(color=color, side=side):
                    self.http = Console()
                    self.color, self.side = color, side
                    held = self.run_trial()
                    self.assertEqual((held.color, held.arm, held.opening_rad), (color, "left", .42))
                    self.assertEqual(self.http.calls[-1][0], "control/release")
                    self.assertNotIn("stop", dict(self.http.calls))
                    grips = [b for k,b in self.http.calls if k == "gripper"]
                    self.assertEqual([(b["side"], b["target"]) for b in grips],
                        [("right",1.526), ("right",0.), ("left",1.526), ("left",0.), ("right",1.526)]
                        if side == "right" else [("left",1.526), ("left",0.)]*2)
                    self.assertAlmostEqual(grips[0]["speed"], 1.526*.3)
                    poses = [b for k,b in self.http.calls if k == "pose"]
                    self.assertEqual(poses[0]["frame"], side+"_arm_neutral")
                    self.assertEqual(poses[0]["execution"], "single_arm_ik")
                    self.assertAlmostEqual(poses[0]["rpy"][1], radians(12))
                    self.assertAlmostEqual(poses[0]["speed"], .025)
                    self.assertAlmostEqual(poses[0]["angular_speed"], radians(10))
                    self.assertEqual(len(poses), 6 if side == "right" else 7)

    def test_replacing_checker_preserves_motion_and_release_confirmations(self):
        checker = Mock(return_value=CheckResult("completed"))
        self.inputs.side_effect = lambda text: "no" if "输入 release" in text else self.respond(text)
        with self.assertRaisesRegex(RobotError, "现场中止"):
            self.run_trial(checker)
        prompts = [call.args[0] for call in self.inputs.call_args_list]
        self.assertFalse(any("done" in prompt for prompt in prompts))
        self.assertEqual(sum("输入 move" in prompt for prompt in prompts), 6)
        self.assertEqual(sum("输入 held" in prompt for prompt in prompts), 2)
        self.assertEqual([call.args[0].task.action for call in checker.call_args_list],
                         ["grasp", "transfer", "receive"])
        self.assertEqual(self.http.grips, {"left": .42, "right": .42})
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_human_next_replans_and_cancel_stops(self):
        decisions = iter(["next", "cancel"])
        self.inputs.side_effect = lambda text: next(decisions) if "done" in text else self.respond(text)
        with self.assertRaisesRegex(ValueError, "现场中止"):
            self.run_trial()
        self.assertEqual(sum(k == "pose" for k,b in self.http.calls), 2)
        self.assertEqual(sum(k == "gripper" for k,b in self.http.calls), 1)
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_grasp_references_are_scoped_to_their_own_planning_steps(self):
        path = Path(self.enterContext(TemporaryDirectory()))/"green.json"
        ref = dict(position_m=[.231, -.098, .01675166622328661], rpy_deg=[-.22, 33.7, -15.22])
        table = dict(position_m=[.240208, .101511, -.096280], rpy_deg=[3.79, 5.015, -9.593])
        closed = dict(position_m=[.24111, .101816, -.095006], rpy_deg=[3.751, 5.129, -9.599], opening_rad=.54055)
        lifted = dict(position_m=[.240736, .101689, -.001309], rpy_deg=[3.636, 5.342, -9.609], opening_rad=.53883)
        path.write_text(json.dumps(dict(CAL, color="green", left_tray_grasp_reference=ref,
                                        left_table_regrasp_reference=table,
                                        left_table_regrasp_closed_reference=closed,
                                        left_table_lift_reference=lifted)))
        cal = load_calibration(path, "green")
        self.assertEqual(cal["grip_range_rad"], CAL["grip_range_rad"])
        self.color = "green"
        for side in SIDES:
            self.side = side
            self.http = Console()
            self.api.chat.completions.create.reset_mock()
            decisions = iter(["next", "done", "done", "done", "done", "next", "done"])
            self.inputs.side_effect = lambda text: next(decisions, "done") if "输入 done" in text else self.respond(text)
            self.run_trial(cal=cal)
            sent = table_sent = lift_sent = 0
            for call in self.api.chat.completions.create.call_args_list:
                data = unpack(call.kwargs)
                prompt = call.kwargs["messages"][0]["content"]
                self.assertNotIn("left_tray_grasp_reference", data.get("calibration", {}))
                self.assertNotIn("left_table_regrasp_reference", data.get("calibration", {}))
                self.assertNotIn("left_table_regrasp_closed_reference", data.get("calibration", {}))
                self.assertNotIn("left_table_lift_reference", data.get("calibration", {}))
                if side == "left" and data.get("subtask_number") == 11:
                    lift_sent += 1
                    self.assertEqual(data["left_table_lift"], dict(
                        reference_lift_m=.4, lifted_reference=dict(lifted, frame="left_zero"),
                        closed_reference=dict(closed, frame="left_zero")))
                    self.assertIn("累计提升 0.100 m", prompt)
                    self.assertIn("升降柱不动", prompt)
                else:
                    self.assertNotIn("left_table_lift", data)
                    self.assertNotIn("示范高度差", prompt)
                if data.get("subtask", {}).get("action") == "regrasp":
                    table_sent += 1
                    self.assertEqual(data["left_table_regrasp"], dict(
                        reference_endpoint=dict(table, frame="left_zero"), reference_lift_m=.4,
                        closed_reference=dict(closed, frame="left_zero")))
                    self.assertIn("闭合后的实测位姿", prompt)
                    self.assertIn("不作为闭合目标或夹稳判据", prompt)
                    self.assertIn("避免照搬参考坐标", prompt)
                else:
                    self.assertNotIn("left_table_regrasp", data)
                    self.assertNotIn("左爪桌面水平重抓参考位姿", prompt)
                if side == "left" and data.get("subtask", {}).get("action") == "grasp":
                    sent += 1
                    limit = data["left_tray_grasp"]
                    self.assertEqual(limit["reference_endpoint"], dict(ref, frame="left_zero"))
                    self.assertEqual(limit["min_endpoint_z_m"], ref["position_m"][2])
                    self.assertEqual(limit["reference_lift_m"], .4)
                    self.assertIn("不得低于 0.01675166622328661 m", prompt)
                    self.assertIn("闭合会碰到托盘边缘", prompt)
                else:
                    self.assertNotIn("left_tray_grasp", data)
                    self.assertNotIn("临界闭爪位姿", prompt)
            self.assertEqual(sent, 2 if side == "left" else 0)
            self.assertEqual(table_sent, 2 if side == "left" else 0)
            self.assertEqual(lift_sent, 1 if side == "left" else 0)

    def test_read_only_grip_sample(self):
        self.enterContext(patch("grab_and_move.test.live_pick.sleep"))
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = directory/"green.json"
        path.write_text(json.dumps({**CAL, "color": "green", "grip_range_rad": dict(left=None, right=None)}))
        args = ["--server", "offline.invalid", "--color", "green",
                "--record-grip", "left", "--calibration", str(path)]
        with patch("grab_and_move.test.live_pick.PickHTTP", return_value=self.http):
            self.http.grips["left"] = .52
            self.assertEqual(main(args), 0)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["grip_range_rad"], {"left": [.48, .56], "right": None})
            self.assertEqual(len(saved["samples_rad"]["left"]), 5)
            self.http.grips["left"] = 0.
            with patch("sys.stderr", StringIO()):
                self.assertEqual(main(args), 1)
            self.assertEqual(json.loads(path.read_text()), saved)
        self.assertEqual(self.http.calls, [])

    def test_direct_close_without_presampling_for_regrasp_and_handoff(self):
        path = Path(self.enterContext(TemporaryDirectory()))/"green.json"
        self.color = "green"
        for side in SIDES:
            with self.subTest(side=side):
                self.side = side
                self.http = Console()
                self.http.closures = iter([.35, .53])
                raw = dict(CAL, color="green")
                if side == "left":
                    del raw["grip_range_rad"]
                else:
                    raw["grip_range_rad"] = dict(left=None, right=None)
                path.write_text(json.dumps(raw))
                held = self.run_trial(cal=load_calibration(path, "green"))
                self.assertEqual((held.arm, held.opening_rad), ("left", .53))
                closes = [b["side"] for k, b in self.http.calls if k == "gripper" and b["target"] == 0.]
                self.assertEqual(closes, [side, "left"])
                self.assertEqual(json.loads(path.read_text()), raw)

    def test_empty_or_unchanged_grip_blocks_lift_and_optional_range_is_enforced(self):
        for pos, ranges in ((.02, {}), (1.526, {}), (.5, {"right": [.3, .4]})):
            with self.subTest(pos=pos), patch("grab_and_move.test.pick_console.monotonic",
                                               side_effect=lambda: self.http.t):
                self.http = Console()
                self.http.closures = iter([pos])
                with self.assertRaisesRegex(RobotError, "未确认稳定夹持"):
                    self.run_trial(cal=dict(CAL, grip_range_rad=ranges))
                self.assertFalse(any("输入 held" in c.args[0] for c in self.inputs.call_args_list))
                self.assertEqual(sum(k == "pose" for k, _ in self.http.calls), 1)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_site_warning_requires_confirmation_and_active_fault_always_blocks(self):
        original = self.http.readings
        def warning():
            status = original()
            status["readings"]["health"]["safety"]["component_health"]["body"] = "error"
            return status
        self.http.readings = warning
        self.inputs.side_effect = lambda text: "no" if "verified" in text else self.respond(text)
        with self.assertRaisesRegex(RobotError, "现场中止"):
            self.run_trial()
        self.assertEqual(self.http.calls, [])
        self.inputs.side_effect = self.respond
        self.assertEqual(self.run_trial().arm, "left")
        status = warning()
        status["readings"]["health"]["health"]["active_error_count"] = 1
        with self.assertRaises(RobotError):
            stationary(status, CAL, warnings={"body"})

    def test_unset_mode_allowed_only_before_lease(self):
        self.http.mode = None
        original = self.http._call
        def call(path, body=None, **kwargs):
            if path == "control/acquire":
                self.http.mode = 1
            return original(path, body, **kwargs)
        self.http._call = call
        self.assertEqual(self.run_trial().arm, "left")

    def test_charging_blocks_before_control_and_sampling(self):
        original = self.http.readings
        def charging():
            status = original()
            status["readings"]["health"]["energy"]["is_charging"] = True
            status["readings"]["health"]["safety"]["component_health"]["body"] = "error"
            return status
        self.http.readings = charging
        with self.assertRaisesRegex(RobotError, "充电"):
            self.run_trial()
        path = Path(self.enterContext(TemporaryDirectory()))/"green.json"
        path.write_text(json.dumps(CAL))
        with patch("grab_and_move.test.live_pick.PickHTTP", return_value=self.http), patch("sys.stderr", StringIO()):
            self.assertEqual(main(["--server", "offline.invalid", "--color", "green",
                                  "--record-grip", "left", "--calibration", str(path)]), 1)
        self.assertEqual(json.loads(path.read_text()), CAL)
        self.inputs.assert_not_called()
        self.assertEqual(self.http.calls, [])

    def test_bad_mode_no_control(self):
        self.http.mode = 0
        with self.assertRaises(RobotError):
            self.run_trial()
        self.assertEqual(self.http.calls, [])

    def test_unknown_or_faulty_component_blocks(self):
        status = self.http.readings()
        status["readings"]["health"]["safety"]["component_health"]["left_gripper"] = "error"
        with self.assertRaises(RobotError):
            stationary(status, CAL)

    def test_no_right_release_on_unconfirmed_handoff(self):
        self.inputs.side_effect = lambda text: "no" if "left 开度" in text else self.respond(text)
        with self.assertRaises(RobotError):
            self.run_trial()
        self.assertEqual(self.http.grips, {"left": .42, "right": .42})
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_lost_grip_during_plan(self):
        def drop(**request):
            if unpack(request).get("subtask", {}).get("action") == "lift":
                self.http.grips["right"] = .33
            return self.model(**request)
        self.api.chat.completions.create.side_effect = drop
        with self.assertRaises(RobotError):
            self.run_trial(cal=dict(CAL, grip_range_rad={}))
        self.assertEqual(sum(k == "pose" for k,b in self.http.calls), 1)
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_replaced_job(self):
        original = self.http.readings
        def replaced():
            state = original()
            if state["job"]:
                state["job"]["id"] = "replaced"
            return state
        self.http.readings = replaced
        with self.assertRaisesRegex(RobotError, "替换"):
            self.run_trial()
        self.assertEqual(sum(k == "pose" for k,b in self.http.calls), 1)
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_full_progress_uses_measured_pose_despite_grip_error(self):
        target = EndPose("left_zero", (.243, -.104, .032), (.5, 31., -17.))
        actual = EndPose("left_zero", (.24294369, -.10275717, .03444044),
                         (-.21614281, 30.33683099, -16.04296476))
        cal = dict(CAL, tcp_offset_m={**CAL["tcp_offset_m"], "left": [.15, 0., -.01]})
        self.http.positions["left"] = EndPose("left_zero", (.16, -.104, .032), target.rpy_deg)
        trial = LivePick(self.http, cal)
        original = self.http.readings
        polls = 0

        def feedback():
            nonlocal polls
            if self.http.job:
                self.http.positions["left"] = actual
                polls += 1
            status = original()
            if polls == 1:
                status["job"]["state"] = "running"
            return status

        self.http.readings = feedback
        with redirect_stdout(StringIO()) as output, trial.session():
            obs = trial.get_observation(required=(), timeout_s=3.)
            trial.move_and_wait("left", target, trial.snapshot(obs))
            self.assertEqual(polls, 1)
            after = trial.get_observation(required=(), timeout_s=3.)
            self.assertEqual(trial.snapshot(after).left.position_m, actual.position_m)
        self.assertIn("指垫 5.008 mm", output.getvalue())
        self.assertNotIn("stop", dict(self.http.calls))
        self.assertEqual(sum(k == "pose" for k, _ in self.http.calls), 1)

    def test_progress_and_failure_checks(self):
        for state, progress, error, expected in (
            ("running", .999, None, RobotTimeout),
            ("succeeded", None, None, RobotTimeout),
            ("pending", 1., None, RobotTimeout),
            ("cancelled", 1., None, RobotError),
            ("succeeded", 1., "failed", RobotError),
        ):
            with self.subTest(state=state, progress=progress):
                self.http = Console()
                original = self.http.readings

                def feedback():
                    status = original()
                    if status["job"]:
                        status["job"].update(state=state, progress=progress, error=error)
                    return status

                self.http.readings = feedback
                with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: self.http.t), \
                        self.assertRaises(expected) as raised:
                    self.run_trial()
                self.assertIs(type(raised.exception), expected)
                self.assertEqual(sum(k == "pose" for k, _ in self.http.calls), 1)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_failure_after_full_progress_blocks_next_observation(self):
        original = self.http.readings
        def feedback():
            status = original()
            if self.http.job:
                status["job"]["state"] = "running"
                self.http.job["error"] = "cancelled"
            return status
        self.http.readings = feedback
        with self.assertRaisesRegex(RobotError, "末端任务失败.*cancelled"):
            self.run_trial()
        self.assertEqual(sum(k == "pose" for k, _ in self.http.calls), 1)
        self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_replan_from_fresh_images_after_two_rejections(self):
        self.side = "left"
        errors = ["末端直线路径不可达或触及关节限位，未下发运动", "触及关节限位，未下发运动"]
        self.http.pose_failures = {
            i: dict(state="failed", phase="planning", progress=0., error=error)
            for i, error in enumerate(errors, 2)}
        requests = []

        def replan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") != "grasp":
                self.assertNotIn("rejected_plans", data)
                return self.model(**request)
            requests.append(data)
            if "rejected_plans" not in data:
                return self.model(**request)
            self.assertIn("不要重复被拒绝的位姿", request["messages"][0]["content"])
            self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
            p = unpack(request)["arms"]["left"]["endpoint"]
            p["position_m"][0] += .03 / (1+len(data["rejected_plans"]))
            return answer(dict(capture_seq=data["capture_seq"], **p))

        self.api.chat.completions.create.side_effect = replan
        checker = Mock(side_effect=[CheckResult("continue")]+[CheckResult("completed")]*5)
        self.assertEqual(self.run_trial(checker).arm, "left")
        self.assertEqual([d["capture_seq"] for d in requests], [2, 3, 4, 5])
        last = requests[-1]
        self.assertEqual(last["subtask_start"], requests[0]["subtask_start"])
        self.assertEqual(last["previous_target"], requests[1]["previous_target"])
        self.assertEqual([f["error"] for f in last["rejected_plans"]], errors)
        self.assertEqual([f["capture_seq"] for f in last["rejected_plans"]], [3, 4])
        self.assertEqual([c.args[0].current.observation.capture_seq for c in checker.call_args_list[:2]], [3, 6])
        poses = [b for k, b in self.http.calls if k == "pose"]
        for i, failure in enumerate(last["rejected_plans"], 1):
            self.assertFalse(failure["motion_sent"])
            self.assertEqual(failure["target"]["position_m"], poses[i]["xyz"])
            self.assertEqual(failure["start"], last["arms"]["left"]["endpoint"])
        self.assertEqual(sum("输入 move" in c.args[0] for c in self.inputs.call_args_list), len(poses))
        self.assertEqual(sum(k == "control/acquire" for k, _ in self.http.calls), 1)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_rejected_lift_keeps_cumulative_goal_and_holding(self):
        self.http.pose_failures[3] = dict(state="failed", phase="planning", progress=0.,
                                          error="路径不可达，未下发运动")
        def replan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") != "lift":
                return self.model(**request)
            p = data["arms"]["right"]["endpoint"]
            z0 = data["subtask_start"]["position_m"][2]
            self.assertAlmostEqual(z0, .1)
            if data.get("rejected_plans"):
                self.assertAlmostEqual(p["position_m"][2], z0+.1)
                self.assertAlmostEqual(data["previous_target"]["position_m"][2], z0+.1)
                self.assertAlmostEqual(data["rejected_plans"][0]["target"]["position_m"][2], z0+.2)
            p["position_m"][2] = min(z0+.30, p["position_m"][2]+(.05 if "rejected_plans" in data else .10))
            return answer(dict(capture_seq=data["capture_seq"], **p))
        self.api.chat.completions.create.side_effect = replan
        self.assertEqual(self.run_trial().arm, "left")
        self.assertAlmostEqual(self.http.positions["right"].position_m[2], .4)
        self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 5)

    def test_rejected_target_not_resent_and_budget_is_bounded(self):
        for rounds, message in [(1, "规划轮数上限"), (12, "重复")]:
            with self.subTest(rounds=rounds):
                self.http = Console()
                self.http.pose_failures[1] = dict(state="failed", phase="planning", progress=0.,
                                                  error="路径不可达，未下发运动")
                with self.assertRaisesRegex(PlanError, message):
                    self.run_trial(max_rounds=rounds)
                self.assertEqual(self.http.pose_count, 1)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_ambiguous_or_unrelated_failure_never_replans(self):
        for phase, progress, error in [
            ("planning", 0., "路径不可达"),
            ("planning", 0., "急停，未下发运动"),
            ("command_sent", 0., "触及关节限位，未下发运动"),
            ("planning", .1, "路径不可达，未下发运动"),
        ]:
            with self.subTest(phase=phase, progress=progress, error=error):
                self.http = Console()
                self.api.chat.completions.create.reset_mock()
                self.http.pose_failures[1] = dict(state="failed", phase=phase, progress=progress, error=error)
                with self.assertRaisesRegex(RobotError, error):
                    self.run_trial()
                self.assertEqual(self.api.chat.completions.create.call_count, 2)
                self.assertEqual(self.http.pose_count, 1)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_status_and_heartbeat_reconnect_with_same_lease(self):
        client = PickHTTP("offline.invalid")
        client._token = "same-lease"
        def reply(code, **data):
            response = BytesIO(json.dumps(data).encode())
            response.status = code
            return response
        with patch("grab_and_move.pour_console.HTTPConnection") as connection:
            conn = connection.return_value
            conn.getresponse.side_effect = [
                TimeoutError(), reply(200, ok=True), reply(503), ConnectionResetError(),
                reply(200, mine=True, connected=True, estopped=False)]
            self.assertTrue(client.status()["mine"])
            self.assertEqual(connection.call_count, 5)
            calls = conn.request.call_args_list
            self.assertEqual([c.args[1] for c in calls],
                             ["/api/control/heartbeat"]*2 + ["/api/status?page=arms"]*3)
            self.assertTrue(all(c.args[3]["x-control-token"] == "same-lease" for c in calls))

    def test_lease_loss_or_denial_does_not_trigger_acquire(self):
        client = PickHTTP("offline.invalid")
        client._token = "old"
        client._next_pulse = float("inf")
        with patch("grab_and_move.pour_console.PourConsole._call",
                   side_effect=[TimeoutError(), dict(mine=False, owned=True)]) as send:
            with self.assertRaisesRegex(RobotError, "控制权已丢失"):
                client.status()
            self.assertEqual([c.args[0] for c in send.call_args_list], ["status?page=arms"]*2)
        with patch("grab_and_move.pour_console.HTTPConnection") as connection:
            connection.return_value.getresponse.return_value.status = 403
            with self.assertRaisesRegex(RobotError, "HTTP 403"):
                client._call("control/heartbeat", {})
            self.assertEqual(connection.call_count, 1)

    def test_retry_is_bounded_and_excludes_writes(self):
        client = PickHTTP("offline.invalid")
        with patch("grab_and_move.pour_console.PourConsole._call", side_effect=TimeoutError()) as send:
            with self.assertRaisesRegex(RobotError, "重连失败"):
                client.status()
            self.assertEqual(send.call_count, 3)
            for path in ("pose", "gripper", "mode", "control/acquire", "control/release", "stop", "rpc"):
                send.reset_mock()
                with self.subTest(path=path), self.assertRaises(TimeoutError):
                    client._call(path, {})
                self.assertEqual(send.call_count, 1)

    def test_interrupted_camera_read_discards_first_group(self):
        client = PickHTTP("offline.invalid")
        frames = observation(1).frames
        with patch("grab_and_move.pour_console.PourConsole._call",
                   side_effect=[None, ConnectionResetError(), *(frames[k] for k in CAMERAS)]) as send, \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, reply: reply):
            images = client.images(1)
        self.assertEqual(images.frames, frames)
        methods = list(CAMERAS.values())
        self.assertEqual([c.args[1]["key"] for c in send.call_args_list], methods[:2]+methods)

    def test_check_uses_no_control_or_model(self):
        with patch("grab_and_move.test.live_pick.PickHTTP", return_value=self.http):
            self.assertEqual(main(["--server", "offline.invalid"]), 0)
        self.assertEqual(self.http.calls, [])
        self.inputs.assert_not_called()

    def test_wrong_frame_rejected(self):
        status = self.http.readings()
        status["readings"]["left_pose"]["header"]["frame_id"] = "right_arm_neutral"
        with self.assertRaises(RobotError):
            endpoint(status, "left")
