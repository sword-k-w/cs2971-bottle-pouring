"""真机入口回归。控制台和模型在进程内替代，不连接设备或付费 API。"""

from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, replace
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from math import ceil, degrees, radians
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move.pick import pick_bottle
from grab_and_move.pick_check import CheckResult, human_check, planner_check
from grab_and_move.pick_confirmation import AutomaticConfirmation
from grab_and_move.pick_gpt import BottleDetection, EndPose, ImageSet, Snapshot, build_request, gpt_pose_planner
from grab_and_move.pick_plan import PlanError
from grab_and_move.pour_console import ConsoleHTTPError
from grab_and_move.test.live_pick import (
    DEFAULT_CALIBRATION_DIR, ReportPlanner, load_calibration, main, position_calibration,
)
from grab_and_move.test.pick_console import CAMERAS, MODE_READ_PENDING, LivePick, PickHTTP, SIDES, endpoint, stationary
from grab_and_move.test.test_pick_vision import answer, checkpoint_answer, observation, unpack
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
        self.empty_close_rad = 0.
        self.t = 100.
        self.job = {}
        self.pose_failures = {}
        self.grip_changes = {}
        self.pose_count = 0
        self.lost_pose_replies = set()
        self.mode = 1
        self.energy = dict(has_power_fault=False, is_charging=False)

    def _submit_job(self, path, body):
        job_id = super()._submit_job(path, body)
        if path == "pose" and self.pose_count in self.lost_pose_replies:
            self._submitted_job_id = None
            raise ConsoleHTTPError("pose", 502)
        return job_id

    def capture(self, seq, timeout_s=6., *, guard=None):
        before, after = self.status(), self.status()
        if guard:
            guard(before, after)
        return before, ImageSet(seq, observation(seq).frames), after

    def readings(self):
        self.t += .2
        safety = dict(emergency_stop_active=False, fault_alerts=[],
                      component_health=dict.fromkeys(("chassis", "head", "body", "left_arm", "right_arm",
                                                      "left_gripper", "right_gripper"), "ok"))
        health = dict(safety=safety, health=dict(active_error_count=0), motion=dict(is_navigating=False),
                      execution=dict(arm_state_left="idle", arm_state_right="idle"),
                      energy=self.energy.copy())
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
            if self.pose_count in self.grip_changes:
                self.grips[arm] = self.grip_changes[self.pose_count]
            self.job = dict(id=len(self.calls), kind="pose-"+arm, state="succeeded", progress=1.,
                            started=self.t, finished=self.t+.01)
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
        self.row = "near"
        self.color = "blue"
        self.http = Console()

    def respond(self, text):
        return "done" if "done" in text else text.split("输入 ")[1].split()[0]

    def model(self, **request):
        data = unpack(request)
        self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
        if "target_color" in data:
            self.assertEqual(data["target_color"], self.color)
            location = {"side": self.side} if "target_location" in data else {"position": self.side+"_"+self.row}
            return answer(dict(capture_seq=data["capture_seq"], target_color=self.color, **location, bottle_center_pixel=[1, 2],
                               bottle_top_pixel=[1, 0], bottle_bottom_pixel=[1, 3]))
        self.assertEqual(data["color"], self.color)
        p = data["arms"][data["arm"]]["endpoint"]
        if data["subtask"]["action"] == "lift":
            p["position_m"][2] += .05 if data["arm"] == "right" else .10
        elif data["subtask"]["action"] == "regrasp" and data["initial_detection"]["position"] == data["arm"]+"_far":
            ref = data[data["arm"]+"_table_regrasp"]
            p["position_m"][2] -= .05
            p["rpy_deg"] = [0., 0., 0.]
            p = ref.get("reference_endpoint", p)
        elif data["subtask"]["action"] == "retreat" and data["arm"] == "right":
            p["position_m"][0] -= .08
        else:
            p["position_m"][0] += .03
            if data["subtask"]["action"] == "regrasp":
                p["rpy_deg"][:2] = [0., 0.]
            else:
                p["rpy_deg"][1] = 12.
        return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **p))

    def run_trial(self, checker=planner_check, *, cal=CAL, max_rounds=12, resume=None):
        trial = LivePick(self.http, cal, resume=resume)
        with trial.session():
            return pick_bottle(trial, self.color, console=trial,
                               planner=ReportPlanner(gpt_pose_planner(self.api, "offline")), checker=checker,
                               max_rounds=max_rounds, resume_regrasp=trial.resume_plan,
                               resume_release=trial.resume_release, resume_carry=trial.resume_carry)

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

    def carry_record(self):
        saved = self.release_record()
        self.http.job["id"] = "stage"
        saved.update(action="carry", job=self.http.job.copy(), is_final_step=False)
        return saved

    def run_resume_cli(self, saved, *options):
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
        self.assertEqual(main(args+["--execute", *options]), 0)
        return ref

    def test_resume_carry_reobserves_held_bottle_and_finishes_translation_before_lowering(self):
        def model(**request):
            data = unpack(request)
            if "target_color" in data:
                self.assertEqual(data["target_location"], "held_by_left_gripper")
                return answer(dict(capture_seq=1, target_color="green", side="left", bottle_center_pixel=[1, 2],
                                   bottle_top_pixel=None, bottle_bottom_pixel=[1, 3]))
            if data["subtask"]["action"] in ("stage", "lower"):
                self.assertEqual(data["arms"]["left"]["contact"], "CANDIDATE")
                pose = data["arms"]["left"]["endpoint"]
                if data["subtask"]["action"] == "stage":
                    self.assertEqual(data["subtask_number"], 5)
                    self.assertIn("剩余水平平移", request["messages"][0]["content"])
                    pose["position_m"][1] += .04
                else:
                    pose["position_m"][2] -= .1
                return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **pose))
            return self.model(**request)

        self.api.chat.completions.create.side_effect = model
        saved = self.carry_record()
        self.run_resume_cli(saved)
        calls = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list[1:]]
        self.assertEqual([p["subtask"]["action"] for p in calls], ["stage", "lower", "retreat", "regrasp", "lift"])
        self.assertIsNone(calls[0]["previous_target"])
        self.assertEqual(calls[0]["subtask_start"]["position_m"], list(saved["arms"]["left"]["position_m"]))
        self.assertEqual([self.respond(c.args[0]) for c in self.inputs.call_args_list],
                         ["resume", "carry", "move", "move", "release", "move", "move", "close", "held", "move"])
        self.assertEqual([k for k, _ in self.http.calls if k in ("pose", "gripper")],
                         ["pose", "pose", "gripper", "pose", "pose", "gripper", "pose"])

    def test_resume_carry_rejects_uncertain_state_before_control(self):
        for change in ("task", "grip", "final", "missing"):
            with self.subTest(change=change):
                saved = self.carry_record()
                if change == "task":
                    self.http.job["id"] = "new"
                elif change == "grip":
                    self.http.grips["left"] = .099
                elif change == "final":
                    saved["is_final_step"] = True
                else:
                    del saved["is_final_step"]
                with self.assertRaises(RobotError):
                    self.run_trial(resume=saved)
                self.assertFalse(self.http.calls)
                self.api.chat.completions.create.assert_not_called()

    def test_resume_carry_wrong_arm_no_motion_or_release(self):
        saved = self.carry_record()
        self.side = "right"
        with self.assertRaisesRegex(PlanError, "悬空"):
            self.run_trial(resume=saved)
        self.assertFalse(any(k in ("gripper", "pose") for k, _ in self.http.calls))

    def test_resume_release_only_opens_after_confirmation_then_retreats(self):
        saved = self.release_record()
        self.http.grips["left"] = .489
        self.run_resume_cli(saved)
        identify, retreat, grasp, lift = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual(identify["target_location"], "table_left_of_tray")
        self.assertEqual([p["subtask"]["action"] for p in (retreat, grasp, lift)], ["retreat", "regrasp", "lift"])
        self.assertEqual([self.respond(c.args[0]) for c in self.inputs.call_args_list],
                         ["resume", "table", "release", "move", "move", "close", "held", "move"])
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
                    self.http.grips["left"] = .099
                with self.assertRaises(RobotError):
                    self.run_trial(resume=saved)
                self.assertFalse(self.http.calls)

    def test_resume_cli_reidentifies_table_and_only_runs_remaining_steps(self):
        saved = self.regrasp_record()
        ref = self.run_resume_cli(saved, "--completion-mode", "human")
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
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **saved["rejected_target"]))
        self.api.chat.completions.create.side_effect = repeat
        with self.assertRaisesRegex(PlanError, "重复"):
            self.run_trial(resume=saved)
        self.assertFalse(any(k in ("pose", "gripper") for k, _ in self.http.calls))

    def test_colors_and_same_arm_regrasp(self):
        for color in ("red", "green", "blue", "yellow"):
            for side in SIDES:
                with self.subTest(color=color, side=side):
                    self.http = Console()
                    self.color, self.side = color, side
                    held = self.run_trial()
                    self.assertEqual((held.color, held.arm, held.opening_rad), (color, side, .42))
                    self.assertEqual(self.http.calls[-1][0], "control/release")
                    self.assertNotIn("stop", dict(self.http.calls))
                    grips = [b for k,b in self.http.calls if k == "gripper"]
                    self.assertEqual([(b["side"], b["target"]) for b in grips],
                        [(side, 1.526), (side, 0.)]*2)
                    self.assertAlmostEqual(grips[0]["speed"], 1.526*.3)
                    poses = [b for k,b in self.http.calls if k == "pose"]
                    self.assertEqual(poses[0]["frame"], side+"_arm_neutral")
                    self.assertEqual(poses[0]["execution"], "single_arm_ik")
                    self.assertAlmostEqual(poses[0]["rpy"][1], radians(12))
                    self.assertAlmostEqual(poses[0]["speed"], .025)
                    self.assertAlmostEqual(poses[0]["angular_speed"], radians(10))
                    self.assertTrue(all(b["side"] == side for b in poses))
                    self.assertEqual(len(poses), 9 if side == "right" else 7)

    def test_planner_uses_only_successful_predictions_and_measured_lift(self):
        self.http.pose_failures[1] = dict(state="failed", phase="planning", progress=0.,
                                          error="路径不可达，未下发运动")
        def model(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            pose = data["arms"][data["arm"]]["endpoint"]
            action = data["subtask"]["action"]
            if action == "lift":
                # 故意在第一步预测结束、最后一步预测继续，仍须按实测累计抬升 10 cm。
                pose["position_m"][2] += .05
                final = data["previous_target"] is None
            else:
                # 被拒绝的第一步预测结束。改为中间点后，必须继续斜抓而非直接闭爪。
                pose["position_m"][0] += .01 if "rejected_plans" in data else .03
                final = "rejected_plans" not in data
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=final, **pose))

        self.api.chat.completions.create.side_effect = model
        self.assertEqual(self.run_trial().arm, self.side)
        requests = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual([d["subtask"]["action"] for d in requests[1:]],
                         ["grasp"]*3 + ["lift"]*2 + ["stage", "lower", "retreat", "regrasp", "lift", "lift"])
        self.assertIsNone(requests[2]["previous_target"])
        self.assertEqual(requests[3]["previous_target"], requests[3]["arms"]["right"]["endpoint"])
        self.assertAlmostEqual(self.http.positions["right"].position_m[2], .30)
        self.assertEqual(len(requests), self.http.pose_count+1)
        prompts = [self.respond(c.args[0]) for c in self.inputs.call_args_list]
        self.assertNotIn("done", prompts)
        self.assertEqual(prompts.count("close"), 2)
        self.assertEqual(prompts.count("held"), 2)
        self.assertEqual(prompts.count("release"), 1)

    def test_nonfinal_prediction_exhausts_budget_without_closing(self):
        def model(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            pose = data["arms"][data["arm"]]["endpoint"]
            pose["position_m"][0] += .03
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=False, **pose))
        self.api.chat.completions.create.side_effect = model
        with self.assertRaisesRegex(PlanError, "限定轮数"):
            self.run_trial(max_rounds=2)
        self.assertEqual(self.http.pose_count, 2)
        self.assertEqual([b["target"] for k, b in self.http.calls if k == "gripper"], [1.526])

    def test_final_prediction_never_bypasses_gripper_confirmation(self):
        for word, expected in (("close", [1.526]), ("held", [1.526, 0.]), ("release", [1.526, 0.])):
            with self.subTest(word=word):
                self.http = Console()
                self.side = "left"
                self.inputs.side_effect = lambda text: "cancel" if f"输入 {word} " in text else self.respond(text)
                with self.assertRaisesRegex(RobotError, "现场中止"):
                    self.run_trial()
                self.assertEqual([b["target"] for k, b in self.http.calls if k == "gripper"], expected)
                self.assertEqual(self.http.pose_count, 4 if word == "release" else 1)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_replacing_checker_preserves_motion_and_release_confirmations(self):
        checker = Mock(return_value=CheckResult("completed"))
        self.inputs.side_effect = lambda text: "no" if "输入 release" in text else self.respond(text)
        with self.assertRaisesRegex(RobotError, "现场中止"):
            self.run_trial(checker)
        prompts = [call.args[0] for call in self.inputs.call_args_list]
        self.assertFalse(any("done" in prompt for prompt in prompts))
        self.assertEqual(sum("输入 move" in prompt for prompt in prompts), 5)
        self.assertEqual(sum("输入 held" in prompt for prompt in prompts), 1)
        self.assertEqual([call.args[0].task.action for call in checker.call_args_list],
                         ["grasp", "stage", "lower"])
        self.assertEqual(self.http.grips, {"left": 1.526, "right": .42})
        self.assertEqual([k for k,b in self.http.calls[-2:]], ["stop", "control/release"])

    def test_human_next_replans_and_cancel_stops(self):
        decisions = iter(["next", "cancel"])
        self.inputs.side_effect = lambda text: next(decisions) if "done" in text else self.respond(text)
        with self.assertRaisesRegex(ValueError, "现场中止"):
            self.run_trial(human_check)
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
            self.run_trial(human_check, cal=cal)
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
                if side == "left" and data.get("subtask", {}).get("action") == "regrasp":
                    table_sent += 1
                    self.assertEqual(data["left_table_regrasp"], dict(
                        reference_endpoint=dict(table, frame="left_zero"), reference_lift_m=.4,
                        closed_reference=dict(closed, frame="left_zero")))
                    self.assertIn("闭合后的实测位姿", prompt)
                    self.assertIn("不作为闭合目标或夹稳判据", prompt)
                    self.assertIn("避免照搬参考坐标", prompt)
                    self.assertIn("若高度已接近但前伸不足", prompt)
                    self.assertIn("Roll、Pitch 必须均为 0°", prompt)
                    self.assertIn("Yaw 可", prompt)
                else:
                    self.assertNotIn("left_table_regrasp", data)
                    self.assertNotIn("左爪桌面水平重抓参考位姿", prompt)
                    self.assertNotIn("左爪桌面水平重抓", prompt)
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

    def position_directory(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory/"common.json").write_text(json.dumps(CAL))
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.enterContext(patch.dict("os.environ", OPENAI_API_KEY="offline"))
        sdk = Mock()
        sdk.OpenAI.return_value = nullcontext(self.api)
        self.enterContext(patch.dict("sys.modules", openai=sdk))
        return directory

    def position_cli(self, directory, *options, expected=0, confirmation=None):
        self.api.chat.completions.create.reset_mock()
        args = ["--server", "offline.invalid", "--model", "offline", "--color", self.color,
                "--calibration-dir", str(directory), *options]
        with patch("grab_and_move.test.live_pick.PickHTTP", return_value=self.http), patch("sys.stderr", StringIO()) as errors:
            self.assertEqual(main(args, confirmation=confirmation), expected, errors.getvalue())
        return [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]

    def confirmation_directory(self):
        directory = self.position_directory()
        for slot in ("left_near", "right_near"):
            (directory/(slot+".json")).write_text(json.dumps(dict(position=slot, calibration_id="test")))
        self.enterContext(patch("sys.stdin.isatty", return_value=False))
        self.inputs.side_effect = AssertionError("不应读取终端")
        return directory

    def test_free_both_routes_and_retry_without_input_or_confirmation_requests(self):
        directory = self.confirmation_directory()
        for side, slip in (("left", False), ("right", False), ("right", True)):
            with self.subTest(side=side, slip=slip):
                self.side, self.http = side, Console()
                if slip:
                    self.http.grip_changes[2] = .099
                requests = self.position_cli(directory, "--execute", "--confirmation-mode", "free")
                self.assertFalse(any("checkpoint" in r for r in requests))
                self.assertEqual(sum("after_regrasp" in r for r in requests), 0)
                self.assertEqual(sum("target_color" in r for r in requests), 2 if slip else 1)
                self.assertEqual(self.http.grips, {a: .42 if a == side else 1.526 for a in SIDES})
                self.assertEqual(self.http.calls[-1][0], "control/release")
        self.inputs.assert_not_called()

    def test_free_resume_without_input(self):
        self.run_resume_cli(self.release_record(), "--confirmation-mode", "free")
        self.inputs.assert_not_called()
        self.assertEqual(self.http.grips["left"], .42)

    def test_free_passes_warning_but_never_bypasses_emergency_stop(self):
        directory = self.confirmation_directory()
        original = self.http.readings
        def warning():
            status = original()
            status["readings"]["health"]["safety"]["component_health"]["body"] = "error"
            return status
        self.http.readings = warning
        self.position_cli(directory, "--execute", "--confirmation-mode", "automatic", expected=1)
        self.assertFalse(self.http.calls)
        self.position_cli(directory, "--execute", "--confirmation-mode", "free")
        self.assertGreater(self.http.pose_count, 0)
        self.http.calls.clear()
        self.http.readings = lambda: dict(warning(), estopped=True)
        self.position_cli(directory, "--execute", "--confirmation-mode", "free", expected=1)
        self.assertFalse(self.http.calls)
        self.inputs.assert_not_called()

    def test_automatic_uses_post_close_images_and_requires_positive_current_reply(self):
        directory = self.confirmation_directory()
        def review(**request):
            data = unpack(request)
            if "checkpoint" not in data:
                return self.model(**request)
            self.assertEqual(sum(c["type"] == "image_url" for c in request["messages"][1]["content"]), 4)
            seq = data["capture_seq"]
            word = data["checkpoint"]
            if word == "held":
                self.assertEqual(data["opening_rad"][data["arm"]], .42)
            if word == "move":
                self.assertEqual(data["target"]["frame"], data["arm"]+"_zero")
            if word == "release" and verdict == "stale":
                seq -= 1
            return checkpoint_answer(seq, word, True if word != "release" or verdict == "stale" else verdict)
        self.api.chat.completions.create.side_effect = review
        for verdict in (True, False, "stale", "true"):
            with self.subTest(verdict=verdict):
                self.http = Console()
                requests = self.position_cli(directory, "--execute", "--confirmation-mode", "automatic",
                                             expected=0 if verdict is True else 1)
                checks = [r for r in requests if "checkpoint" in r]
                self.assertEqual([r["checkpoint"] for r in checks if r["checkpoint"] != "move"],
                                 ["open", "close", "held", "release"]
                                 + (["close", "held"] if verdict is True else []))
                for prev, current in zip(checks, checks[1:]):
                    if current["checkpoint"] == "held":
                        self.assertGreater(current["capture_seq"], prev["capture_seq"])
                self.assertEqual(self.http.grips["right"], .42)
        self.inputs.assert_not_called()

    def test_injected_policy_receives_all_checkpoints_and_fails_closed(self):
        directory = self.confirmation_directory()
        points = []
        def decide(point):
            points.append(point)
            return 1 if point.word == "release" else True
        self.position_cli(directory, "--execute", confirmation=AutomaticConfirmation(decide), expected=1)
        self.assertEqual([p.word for p in points if p.word != "move"],
                         ["start", "right_near", "open", "close", "held", "release"])
        self.assertEqual(self.http.grips["right"], .42)
        self.inputs.assert_not_called()

    def test_noninteractive_modes_reject_conflicting_options_before_control(self):
        directory = self.confirmation_directory()
        for args in (("--execute",), ("--check", "--confirmation-mode", "free"),
                     ("--execute", "--confirmation-mode", "free", "--completion-mode", "human")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.position_cli(directory, *args)
        self.assertFalse(self.http.calls)
        self.inputs.assert_not_called()

    def test_default_calibration_loads_all_four_positions(self):
        directory = Path(__file__).resolve().parents[1] / "calibration"
        self.assertEqual(DEFAULT_CALIBRATION_DIR, directory)
        common = load_calibration(directory / "common.json")
        for slot in ("left_near", "left_far", "right_near", "right_far"):
            with self.subTest(position=slot):
                cal = position_calibration(directory, common, slot)
                self.assertEqual(cal["position"], slot)
                self.assertEqual(cal["id"], common["id"])

    def test_table_above_uses_current_slot_only_when_staging(self):
        directory = DEFAULT_CALIBRATION_DIR
        common = load_calibration(directory / "common.json")
        obs = replace(observation(1), calibration_id=common["id"])
        zero = (0., 0., 0.)
        for slot in ("left_far", "right_far", "left_near", "right_near"):
            with self.subTest(slot=slot):
                arm, row = slot.split("_")
                cal = position_calibration(directory, common, slot)
                source = "common" if slot == "left_near" else slot
                raw = json.loads((directory / (source+".json")).read_text())[arm+"_table_above_reference"]
                expected = {k: raw[k] for k in ("frame", "position_m", "rpy_deg")}
                sample = Snapshot(obs, EndPose("left_zero", zero, zero), EndPose("right_zero", zero, zero), cal)
                detection = BottleDetection(1, "blue", arm, (1, 1), None, (1, 3), slot)
                stage = 5 if row == "far" else 4
                for i in (stage-1, stage, stage+1):
                    request = build_request("offline", detection, i, sample, sample.pose(arm), None)
                    data = unpack(request)
                    prompt = request["messages"][0]["content"]
                    if i == stage:
                        self.assertEqual(data["subtask"]["action"], "stage")
                        self.assertEqual(data[arm+"_table_above"]["reference_endpoint"], expected)
                        self.assertEqual("分步抬高和调整偏航角" in prompt, row == "far")
                        self.assertEqual("原地下降调平" in prompt, row == "far")
                        self.assertEqual("撤离并从侧面水平重抓" in prompt, row == "near")
                        self.assertEqual("仅规划剩余水平平移" in prompt, row == "near")
                        self.assertEqual(arm+"_table_place" in data, row == "near")
                    else:
                        self.assertNotIn(arm+"_table_above", data)
                        self.assertNotIn("分步抬高和调整偏航角", prompt)
                    if row == "far" and i == stage+1:
                        lower = json.loads((directory / (slot+".json")).read_text())["table_lower_reference"]
                        endpoint = {k: lower[k] for k in ("frame", "position_m", "rpy_deg")}
                        self.assertEqual(data["subtask"]["action"], "lower")
                        self.assertEqual(data[arm+"_table_place"], dict(reference_endpoint=endpoint, reference_lift_m=.4))
                        self.assertIn("松爪前的示范", prompt)
                        self.assertNotIn(arm+"_table_lower_reference", data["calibration"])
                        self.assertNotEqual(tuple(endpoint["position_m"]), cal[arm+"_table_place_reference"]["position_m"])

    def test_far_regrasp_uses_release_xy_measured_z_and_free_yaw(self):
        directory = DEFAULT_CALIBRATION_DIR
        common = load_calibration(directory / "common.json")
        obs = replace(observation(1), calibration_id=common["id"])
        zero = (0., 0., 0.)
        for arm in SIDES:
            slot = arm+"_far"
            cal = position_calibration(directory, common, slot)
            raw = json.loads((directory / (slot+".json")).read_text())
            released = raw[arm+"_table_release_reference"]
            self.assertGreater(released["opening_rad"], raw["table_lower_reference"]["opening_rad"])
            pose = {k: released[k] for k in ("frame", "position_m", "rpy_deg")}
            sample = Snapshot(obs, EndPose("left_zero", zero, zero), EndPose("right_zero", zero, zero), cal)
            detection = BottleDetection(1, "blue", arm, (1, 1), None, (1, 3), slot)
            current = EndPose(arm+"_zero", (.26, .08, -.06), (1., 2., 3.))
            sample = replace(sample, **{arm: current})
            for step in (7, 9, 11):
                request = build_request("offline", detection, step-1, sample, current, None)
                data = unpack(request)
                self.assertNotIn(arm+"_table_retreat", data)
                self.assertEqual(len(data["full_task"]), 11)
                self.assertNotIn("撤离", "".join(data["full_task"]))
                if step == 9:
                    self.assertEqual(data["subtask"]["action"], "regrasp")
                    refs = data[arm+"_table_regrasp"]
                    self.assertEqual(refs["released_reference"], pose)
                    self.assertNotIn("closed_reference", refs)
                    z = raw["table_in_place_reference"]["position_m"][2]
                    self.assertEqual(refs["reference_endpoint"], dict(frame=current.frame,
                                     position_m=[.26, .08, z], rpy_deg=[0., 0., 0.]))
                    self.assertIn("允许改变末端 Z 和 Yaw", request["messages"][0]["content"])
                else:
                    self.assertNotIn(arm+"_table_regrasp", data)

    def test_right_refs_are_slot_specific_through_retreat_then_shared(self):
        directory = DEFAULT_CALIBRATION_DIR
        common = load_calibration(directory / "common.json")
        shared = json.loads((directory / "common.json").read_text())
        left = position_calibration(directory, common, "left_far")
        for slot in ("right_near", "right_far"):
            cal = position_calibration(directory, common, slot)
            raw = json.loads((directory / (slot+".json")).read_text())
            self.assertFalse(any(k.startswith("left_") or "handoff" in k for k in cal))
            extra = ("right_table_retreat_reference",) if slot == "right_near" else (
                "tray_above_reference", "place_tray_down_reference", "place_tray_retreat_reference")
            for key in (*extra, "tray_grasp_reference", "tray_pregrasp_reference", "tray_lift_reference",
                        "right_table_above_reference", "right_table_place_reference",
                        "right_table_release_reference"):
                ref = cal[key if key.startswith("right_") else "right_"+key]
                self.assertEqual(ref["frame"], "right_zero")
                self.assertEqual(ref["position_m"], tuple(raw[key]["position_m"]))
                self.assertEqual(ref["rpy_deg"], tuple(raw[key]["rpy_deg"]))
            for key in ("right_table_regrasp_reference", "right_table_regrasp_closed_reference",
                        "right_table_lift_reference"):
                self.assertNotIn(key, raw)
                self.assertNotIn(key, left)
                self.assertEqual(cal[key]["frame"], "right_zero")
                self.assertEqual(cal[key]["position_m"], tuple(shared[key]["position_m"]))
                self.assertEqual(cal[key]["rpy_deg"], tuple(shared[key]["rpy_deg"]))

    def test_right_measured_references_in_planning_requests(self):
        directory = DEFAULT_CALIBRATION_DIR
        common = load_calibration(directory / "common.json")
        obs = replace(observation(1), calibration_id=common["id"])
        zero = (0., 0., 0.)
        for slot in ("right_near", "right_far"):
            cal = position_calibration(directory, common, slot)
            sample = Snapshot(obs, EndPose("left_zero", zero, zero), EndPose("right_zero", zero, zero), cal)
            detection = BottleDetection(1, "blue", "right", (1, 1), None, (1, 3), slot)
            far = slot == "right_far"
            numbers = dict(grasp=2+far, lift=4+far, stage=5+far, lower=6+far, regrasp=9, table_lift=11)
            numbers["above_bottle" if far else "retreat"] = 2 if far else 8
            requests = {step: build_request("offline", detection, number-1, sample, sample.right, None)
                        for step, number in numbers.items()}
            data = {step: unpack(req) for step, req in requests.items()}
            for step, req in requests.items():
                self.assertNotIn("镜像", req["messages"][0]["content"])
                self.assertEqual("right_table_regrasp" in data[step], step == "regrasp")
                self.assertEqual("right_table_lift" in data[step], step == "table_lift")
                self.assertEqual("tray_above" in data[step], step == "above_bottle")
                self.assertEqual("tray_pregrasp" in data[step], step == "grasp")
                self.assertEqual("tray_closed" in data[step], far and step == "lift")
            if not far:
                self.assertEqual(data["regrasp"]["right_table_regrasp"]["closed_reference"],
                                 data["table_lift"]["right_table_lift"]["closed_reference"])
                self.assertEqual(data["regrasp"]["right_table_regrasp"]["reference_endpoint"]["rpy_deg"],
                                 list(common["right_table_regrasp_reference"]["rpy_deg"]))
            initial = (("above_bottle", "tray_above", "reference_endpoint", "tray_above") if far else
                       ("grasp", "right_tray_grasp", "reference_endpoint", "tray_grasp"))
            for step, group, field, key in (
                initial,
                ("lift", "right_tray_lift", "reference_endpoint", "tray_lift"),
                ("grasp", "tray_pregrasp", "reference_endpoint", "tray_pregrasp"),
                ("stage", "right_table_above", "reference_endpoint", "table_above"),
                ("lower", "right_table_place", "reference_endpoint", "table_lower" if far else "table_place"),
                ("regrasp" if far else "retreat", "right_table_regrasp" if far else "right_table_retreat",
                 "released_reference", "table_release"),
            ):
                expected = cal["right_"+key+"_reference"]
                self.assertEqual(data[step][group][field]["position_m"], list(expected["position_m"]))
                self.assertEqual(data[step][group][field]["rpy_deg"], list(expected["rpy_deg"]))

            grasp = data["grasp"]
            if not far:
                self.assertEqual(data["retreat"]["right_table_retreat"]["reference_endpoint"],
                                 json.loads(json.dumps(cal["right_table_retreat_reference"])))
                self.assertEqual(grasp["tray_height_limits"], sample.tray_height_limits("right"))
                self.assertIn("斜上方", grasp["subtask"]["requirement"])
            else:
                self.assertIn("先抬高", requests["above_bottle"]["messages"][0]["content"])
                self.assertIn("从瓶子上方下降", grasp["subtask"]["requirement"])
                self.assertTrue(all(d["full_task"][2] == grasp["subtask"]["requirement"] for d in data.values()))
                self.assertNotIn("tray_height_limits", grasp)
                self.assertNotIn("right_tray_grasp", grasp)
                pose = EndPose(**cal["right_tray_pregrasp_reference"])
                self.assertIsNone(sample.tray_height_error("right", pose))

    def test_far_closed_and_lifted_poses_only_guide_first_lift_without_changing_start(self):
        common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")
        obs = replace(observation(1), calibration_id=common["id"])
        zero = (0., 0., 0.)
        for arm in SIDES:
            slot = arm+"_far"
            cal = position_calibration(DEFAULT_CALIBRATION_DIR, common, slot)
            sample = Snapshot(obs, EndPose("left_zero", zero, zero), EndPose("right_zero", zero, zero), cal)
            detection = BottleDetection(1, "blue", arm, (1, 1), None, (1, 3), slot)
            raw = json.loads((DEFAULT_CALIBRATION_DIR / (slot+".json")).read_text())
            self.assertIsNone(sample.tray_height_limits(arm))
            for step in (2, 3, 5, 6, 7, 9, 11):
                request = build_request("offline", detection, step-1, sample, sample.pose(arm), None)
                data = unpack(request)
                if step == 5:
                    for field, key in (("tray_closed", "tray_grasp_reference"), (arm+"_tray_lift", "tray_lift_reference")):
                        pose = {k: raw[key][k] for k in ("frame", "position_m", "rpy_deg")}
                        self.assertEqual(data[field], dict(reference_endpoint=pose, reference_lift_m=.4))
                    self.assertEqual(data["subtask_start"], data["arms"][arm]["endpoint"])
                    prompt = request["messages"][0]["content"]
                    self.assertIn("不要照搬示范终点或示范高度差", prompt)
                    self.assertIn("从本次闭爪高度累计竖直抬升 10 cm", prompt)
                else:
                    self.assertNotIn("tray_closed", data)
                    self.assertNotIn(arm+"_tray_lift", data)

    def test_far_open_above_then_descend_to_horizontal_reference_before_close(self):
        self.row = "far"
        common = load_calibration(DEFAULT_CALIBRATION_DIR / "common.json")

        def plan(**request):
            data = unpack(request)
            if data.get("subtask_number") in (2, 3):
                above = data["subtask_number"] == 2
                key = "tray_above" if above else "tray_pregrasp"
                self.assertEqual(data["subtask"]["action"], "above_bottle" if above else "grasp")
                self.assertNotIn("tray_pregrasp" if above else "tray_above", data)
                self.assertNotIn("tray_height_limits", data)
                self.assertNotIn(self.side+"_tray_grasp", data)
                self.assertIsNone(data["previous_target"])
                self.assertEqual(self.http.grips[self.side], 1.526)
                return answer(dict(capture_seq=data["capture_seq"], is_final_step=True,
                                   **data[key]["reference_endpoint"]))
            if data.get("subtask_number") == 6:
                # 模拟每轮从当前位姿向暂放点上方前进，分步调整约 57° 的偏航角。
                pose = data["arms"][self.side]["endpoint"]
                goal = data[self.side+"_table_above"]["reference_endpoint"]
                n = max(1, ceil(abs(goal["rpy_deg"][2]-pose["rpy_deg"][2])/16.))
                for key in ("position_m", "rpy_deg"):
                    pose[key] = [a+(b-a)/n for a, b in zip(pose[key], goal[key])]
                return answer(dict(capture_seq=data["capture_seq"], is_final_step=n == 1, **pose))
            if data.get("subtask_number") == 7:
                pose = data["arms"][self.side]["endpoint"]
                pose["position_m"][2] = data[self.side+"_table_place"]["reference_endpoint"]["position_m"][2]
                return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **pose))
            return self.model(**request)

        self.api.chat.completions.create.side_effect = plan
        for arm, above_z, z, pitch in (("right", .05165523, -.05084047, .91071647),
                                       ("left", .04986101, -.06997595, .88845874)):
            with self.subTest(arm=arm):
                self.side, self.http = arm, Console()
                self.api.chat.completions.create.reset_mock()
                cal = position_calibration(DEFAULT_CALIBRATION_DIR, common, arm+"_far")
                above = EndPose(**cal[arm+"_tray_above_reference"])
                target = EndPose(**cal[arm+"_tray_pregrasp_reference"])
                self.assertAlmostEqual(above.position_m[2], above_z)
                self.assertAlmostEqual(target.position_m[2], z)
                self.assertAlmostEqual(target.rpy_deg[1], pitch)
                self.http.positions[arm] = replace(above, position_m=(.31, .00, .08))
                self.run_trial(cal=cal)
                calls = [(k, b) for k, b in self.http.calls if k in ("gripper", "pose")]
                self.assertEqual([k for k, b in calls[:4]], ["gripper", "pose", "pose", "gripper"])
                self.assertEqual([calls[i][1]["target"] for i in (0, 3)], [1.526, 0.])
                self.assertEqual([calls[i][1]["xyz"] for i in (1, 2)], [list(above.position_m), list(target.position_m)])
                release = max(i for i, (k, b) in enumerate(calls) if k == "gripper" and b["target"] > 0.)
                self.assertEqual([k for k, _ in calls[release:release+3]], ["gripper", "pose", "gripper"])
                command = calls[release+1][1]
                self.assertEqual(command["xyz"][:2], calls[release-1][1]["xyz"][:2])
                self.assertEqual(command["xyz"][2], cal[arm+"_table_in_place_reference"]["position_m"][2])
                self.assertEqual(command["rpy"], [0., 0., 0.])
                self.assertEqual(calls[release+2][1]["target"], 0.)
                first, second = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list[1:3]]
                self.assertGreater(second["capture_seq"], first["capture_seq"])
                self.assertEqual(second["subtask_start"], second["arms"][arm]["endpoint"])
                self.assertEqual(second["subtask_start"]["position_m"], list(above.position_m))
                for measured, expected in zip(second["subtask_start"]["rpy_deg"], above.rpy_deg, strict=True):
                    self.assertAlmostEqual(measured, expected, places=10)

    def test_near_regrasp_rejects_tilted_waypoints_and_preserves_yaw(self):
        requests = []

        def plan(**request):
            data = unpack(request)
            if data.get("subtask_number") != 9:
                return self.model(**request)
            requests.append(data)
            pose = data["arms"][self.side]["endpoint"]
            pose["position_m"][0] += .03
            pose["rpy_deg"] = [[0., 5.483, -8.], [.1, 0., -8.], [0., 0., -8.]][len(requests)-1]
            return answer(dict(capture_seq=data["capture_seq"], **pose, is_final_step=len(requests) > 1))

        self.api.chat.completions.create.side_effect = plan
        self.run_trial()
        self.assertEqual(len(requests), 3)
        self.assertEqual([r["motion_sent"] for r in requests[-1]["rejected_plans"]], [False, False])
        calls = [(k, b) for k, b in self.http.calls if k in ("pose", "gripper")]
        release = max(i for i, (k, b) in enumerate(calls) if k == "gripper" and b["target"] > 0.)
        self.assertEqual([k for k, _ in calls[release:release+4]], ["gripper", "pose", "pose", "gripper"])
        self.assertEqual(calls[release+2][1]["rpy"], [0., 0., radians(-8.)])

    def test_regrasp_rechecks_fresh_feedback_after_confirmation(self):
        for row, axis in (("near", 1), ("far", 0)):
            with self.subTest(row=row):
                self.row = row
                self.http = Console()
                original = self.http._submit_job
                regrasp = False

                def plan(**request):
                    nonlocal regrasp
                    regrasp = unpack(request).get("subtask_number") == 9
                    return self.model(**request)

                def send(path, body):
                    reply = original(path, body)
                    if path == "pose" and regrasp:
                        self.http.positions[self.side] = replace(
                            self.http.positions[self.side], rpy_deg=(.8, .8, 0.))
                    return reply

                def confirm_close(text):
                    if "允许闭爪" in text and regrasp:
                        pose = self.http.positions[self.side]
                        angles = list(pose.rpy_deg)
                        angles[axis] = 1.2
                        self.http.positions[self.side] = replace(pose, rpy_deg=tuple(angles))
                    return self.respond(text)

                self.http._submit_job = send
                self.api.chat.completions.create.side_effect = plan
                self.inputs.side_effect = confirm_close
                with self.assertRaisesRegex(PlanError, "重抓闭爪前未调平.*1.200°"):
                    self.run_trial()
                self.assertEqual([b["target"] for k, b in self.http.calls if k == "gripper"], [1.526, 0., 1.526])

    def test_far_regrasp_replans_lateral_motion_tilt_and_wrong_height(self):
        self.row = "far"
        ref = dict(frame="right_zero", position_m=[.26, -.08, .09], rpy_deg=[.4, 1., .6])
        cal = dict(CAL, position="right_far", right_table_in_place_reference=ref)
        requests = []

        def plan(**request):
            data = unpack(request)
            if data.get("subtask_number") != 9:
                return self.model(**request)
            requests.append(data)
            target = data["right_table_regrasp"]["reference_endpoint"]
            if len(requests) == 1:
                target["position_m"][0] += .02
            elif len(requests) == 2:
                target["rpy_deg"][0] = 1.
            elif len(requests) == 3:
                target["position_m"][2] -= .01
            else:
                target["rpy_deg"][2] = 7.
            return answer(dict(capture_seq=data["capture_seq"], **target, is_final_step=True))

        self.api.chat.completions.create.side_effect = plan
        self.run_trial(cal=cal)
        self.assertEqual(len(requests), 4)
        self.assertEqual([r["motion_sent"] for r in requests[-1]["rejected_plans"]], [False]*3)
        calls = [(k, b) for k, b in self.http.calls if k in ("pose", "gripper")]
        release = max(i for i, (k, b) in enumerate(calls) if k == "gripper" and b["target"] > 0.)
        self.assertEqual([k for k, _ in calls[release:release+3]], ["gripper", "pose", "gripper"])
        self.assertEqual(calls[release+1][1]["rpy"], [0., 0., radians(7.)])

    def test_far_lift_loss_retries_from_above_bottle(self):
        self.row = "far"
        self.http.grip_changes[3] = .099
        self.run_trial()
        retry = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        actions = [d["subtask"]["action"] for d in retry if "previous_grip_failure" in d and "subtask" in d]
        self.assertEqual(actions[:3], ["above_bottle", "grasp", "lift"])

    def test_first_identification_selects_slot_and_keeps_it_after_moving(self):
        directory = self.position_directory()
        refs = {}
        for i, slot in enumerate(("left_near", "left_far", "right_near", "right_far")):
            refs[slot] = dict(frame=slot.split("_")[0]+"_zero", position_m=[.1+i*.01, .01, .015],
                              rpy_deg=[0., 20., 0.])
            (directory/(slot+".json")).write_text(json.dumps(dict(
                position=slot, calibration_id="test", tray_pregrasp_reference=refs[slot])))
        for color in ("blue", "green"):
            for slot, ref in refs.items():
                with self.subTest(color=color, position=slot):
                    self.http, self.color = Console(), color
                    self.side, self.row = slot.split("_")
                    requests = self.position_cli(directory, "--execute")
                    self.assertEqual(requests[0]["target_color"], color)
                    self.assertNotIn("calibration", requests[0])
                    self.assertEqual(requests[1]["arm"], self.side)
                    self.assertEqual(requests[2 if self.row == "far" else 1]["tray_pregrasp"]["reference_endpoint"], ref)
                    for data in requests[1:]:
                        self.assertEqual(data["initial_detection"]["position"], slot)
                        self.assertEqual(data["calibration"]["position"], slot)
                        self.assertEqual(data["bottle_side"], self.side)
                        if data["subtask"]["action"] != "grasp":
                            self.assertNotIn("tray_pregrasp", data)

    def test_right_grip_drift_allows_transport_before_release(self):
        self.http.grip_changes[5] = .32
        self.assertEqual(self.run_trial().arm, self.side)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_lost_right_grip_stops_transport_before_release(self):
        self.http.grip_changes[5] = .099
        with self.assertRaisesRegex(RobotError, "right 夹持开度异常"):
            self.run_trial()
        self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 2)

    def test_high_approach_only_for_far_grasp_including_replanning(self):
        for side, row in (("right", "far"), ("right", "near"), ("left", "far"), ("left", "near")):
            with self.subTest(side=side, row=row):
                self.side, self.row, self.color = side, row, "red"
                self.http = Console()
                self.api.chat.completions.create.reset_mock()
                decisions = iter(["next", "done"])
                self.inputs.side_effect = lambda text: next(decisions, "done") if "输入 done" in text else self.respond(text)
                self.run_trial(human_check)
                approaches = 0
                for call in self.api.chat.completions.create.call_args_list:
                    data = unpack(call.kwargs)
                    prompt = call.kwargs["messages"][0]["content"]
                    approaches += data.get("subtask_number") == 2
                    expected = row == "far" and data.get("subtask_number") == 2
                    self.assertEqual("先抬高、再高位前伸" in prompt, expected)
                    self.assertEqual("前排蓝瓶" in prompt, expected and side == "right")
                self.assertEqual(approaches, 2)

    def test_move_confirmation_age_includes_planning_and_never_sends_expired_target(self):
        now = 100.
        def model(**request):
            nonlocal now
            if unpack(request).get("subtask_number") == 2:
                now += 12.
            return self.model(**request)
        def respond(text):
            nonlocal now
            if "输入 move" in text:
                now += 48.
            return self.respond(text)
        self.api.chat.completions.create.side_effect = model
        self.inputs.side_effect = respond
        with patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: now):
            with self.assertRaisesRegex(RobotError, "观测超时.*60.0 秒.*未下发"):
                self.run_trial()
        self.assertEqual(self.http.pose_count, 0)

    def test_left_positions_share_table_references_by_step(self):
        directory = self.position_directory()
        # 参考姿态和本轮夹持姿态不同。参考指垫中心为 (0.26, 0.10 + 0.08)。
        place = dict(frame="left_zero", position_m=[.26, .10, .02], rpy_deg=[0., 0., 90.])
        opened = dict(frame="left_zero", position_m=[.240, .102, -.096], rpy_deg=[3.8, 5., -9.6])
        closed = dict(opened, position_m=[.241, .102, -.095], opening_rad=.54)
        lifted = dict(closed, position_m=[.241, .102, -.001])
        (directory/"common.json").write_text(json.dumps(dict(
            CAL, left_table_place_reference=place, left_table_regrasp_reference=opened,
            left_table_regrasp_closed_reference=closed, left_table_lift_reference=lifted)))
        for slot in ("left_near", "left_far", "right_near", "right_far"):
            with self.subTest(slot=slot):
                self.http = Console()
                self.side, self.row = slot.split("_")
                config = dict(position=slot, calibration_id="test")
                if self.side == "right":
                    config["right_table_place_reference"] = dict(frame="right_zero", position_m=[.26, -.1, .02],
                                                                  rpy_deg=[0., 0., -90.])
                (directory/(slot+".json")).write_text(json.dumps(config))
                requests = self.position_cli(directory, "--execute")
                regrasp = [(r["subtask_number"], r["left_table_regrasp"]) for r in requests if "left_table_regrasp" in r]
                lift = [(r["subtask_number"], r["left_table_lift"]) for r in requests if "left_table_lift" in r]
                if slot == "left_far":
                    self.assertEqual(regrasp[0][0], 9)
                    self.assertNotIn("closed_reference", regrasp[0][1])
                else:
                    self.assertEqual(regrasp, [(9, dict(reference_lift_m=.4, reference_endpoint=opened,
                                                        closed_reference=closed))] if self.side == "left" else [])
                self.assertEqual(lift, [(11, dict(reference_lift_m=.4, lifted_reference=lifted,
                                                  closed_reference=closed))] if self.side == "left" else [])
                stages = []
                for data in requests:
                    self.assertNotIn("left_table_place_reference", data.get("calibration", {}))
                    if data.get("subtask", {}).get("action") != "stage":
                        self.assertNotIn("left_table_place", data)
                        continue
                    ref = data[self.side+"_table_place"]
                    self.assertEqual(ref["frame"], self.side+"_zero")
                    x, y = ref["preferred_pinch_xy_m"]
                    self.assertAlmostEqual(x, .26)
                    self.assertAlmostEqual(y, .18 if self.side == "left" else -.18)
                    self.assertNotEqual(ref["current_pinch_xy_m"], [x, y])
                    self.assertNotIn("rpy_deg", ref)
                    stages.append(ref)
                self.assertEqual(len(stages), 1)

    def test_left_near_pregrasp_sets_local_height_limits_only_during_tray_approach(self):
        directory = self.position_directory()
        self.side, self.row, self.color = "left", "near", "yellow"
        pose = dict(frame="left_zero", position_m=[.106, -.094, .024], rpy_deg=[.5, 33.6, -14.8])
        ref = dict(pose, lift_m=.4, opening_rad=1.512, joints_rad=[0.]*6, recorded_at_s=123.)
        path = directory/"left_near.json"
        path.write_text(json.dumps(dict(position="left_near", calibration_id="test", tray_pregrasp_reference=ref)))
        requests = self.position_cli(directory, "--execute")
        self.assertEqual(requests[1]["subtask"]["action"], "grasp")
        self.assertEqual(requests[1]["tray_pregrasp"], dict(reference_endpoint=pose, reference_lift_m=.4))
        self.assertEqual(requests[1]["tray_height_limits"]["min_endpoint_z_m"], .024)
        self.assertNotIn("left_tray_grasp", requests[1])
        for data in requests:
            self.assertNotIn("left_tray_pregrasp_reference", data.get("calibration", {}))
            if data.get("subtask", {}).get("action") != "grasp":
                self.assertNotIn("tray_pregrasp", data)
                self.assertNotIn("tray_height_limits", data)

    def test_additional_pregrasp_is_paired_and_does_not_change_limits(self):
        directory = self.position_directory()
        self.side, self.row, self.color = "left", "near", "yellow"
        ref = dict(frame="left_zero", position_m=[.106, -.094, .024], rpy_deg=[.5, 33.6, -14.8])
        alternative = dict(frame="left_zero", position_m=[.132, -.103, .066], rpy_deg=[-1.48, 52.47, -21.73])
        path = directory/"left_near.json"
        path.write_text(json.dumps(dict(position="left_near", calibration_id="test", tray_pregrasp_reference=ref,
                                        tray_pregrasp_alternatives=[dict(alternative, lift_m=.4, opening_rad=1.507)])))
        requests = self.position_cli(directory, "--execute")
        grasp = requests[1]
        self.assertEqual(grasp["tray_pregrasp"]["reference_endpoint"], ref)
        self.assertEqual(grasp["tray_pregrasp"]["alternative_endpoints"], [alternative])
        self.assertEqual(grasp["tray_height_limits"]["min_endpoint_z_m"], .024)
        for data in requests:
            self.assertNotIn("left_tray_pregrasp_alternatives", data.get("calibration", {}))
            if data.get("subtask", {}).get("action") != "grasp":
                self.assertNotIn("tray_pregrasp", data)

    def left_near_scene(self):
        self.side, self.row, self.color = "left", "near", "yellow"
        self.http.positions["left"] = EndPose("left_zero", (.106181, -.093325, .025284), (1.521, 33.022, -14.014))
        return dict(CAL, position="left_near", tcp_offset_m={**CAL["tcp_offset_m"], "left": [.15, 0., -.01]},
                    left_tray_pregrasp_reference=dict(frame="left_zero", position_m=[.105909, -.093674, .024304],
                                                     rpy_deg=[.534, 33.61, -14.847]))

    def test_tray_rim_rejected_before_move_even_if_planner_predicts_final(self):
        cal = self.left_near_scene()
        requests = []
        def plan(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            requests.append(data)
            # 现场撞盘目标、仅靠俯仰压低指垫、再给出保留高度的目标。
            z, pitch = [(-.031, 33.6), (.026, 42.), (.029, 33.6)][len(requests)-1]
            return answer(dict(capture_seq=data["capture_seq"], frame="left_zero", is_final_step=True,
                               position_m=[.122, -.104, z], rpy_deg=[.6, pitch, -14.8]))
        self.api.chat.completions.create.side_effect = plan
        self.inputs.side_effect = lambda text: "cancel" if "输入 close" in text else self.respond(text)
        with self.assertRaisesRegex(RobotError, "现场中止"):
            self.run_trial(cal=cal)
        self.assertEqual([r["capture_seq"] for r in requests], [2, 3, 4])
        self.assertTrue(all(r["subtask"]["action"] == "grasp" and r["previous_target"] is None for r in requests))
        self.assertEqual([r["motion_sent"] for r in requests[-1]["rejected_plans"]], [False, False])
        self.assertEqual([b["xyz"] for k,b in self.http.calls if k == "pose"], [[.122, -.104, .029]])
        self.assertEqual(sum("输入 move" in c.args[0] for c in self.inputs.call_args_list), 1)

    def test_tray_rim_rechecked_after_manual_close_approval(self):
        cal = self.left_near_scene()
        def plan(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            return answer(dict(capture_seq=data["capture_seq"], frame="left_zero", is_final_step=True,
                               position_m=[.11, -.094, .026], rpy_deg=[.6, 33.6, -14.8]))
        def respond(text):
            if "输入 close" in text:
                self.http.positions["left"] = replace(self.http.positions["left"], position_m=(.11, -.094, .023))
            return self.respond(text)
        self.api.chat.completions.create.side_effect = plan
        self.inputs.side_effect = respond
        with self.assertRaisesRegex(RobotError, "禁止闭爪"):
            self.run_trial(cal=cal)
        self.assertEqual([b["target"] for k,b in self.http.calls if k == "gripper"], [1.526])

    def test_missing_or_mismatched_slot_stops_before_open(self):
        directory = self.position_directory()
        (directory/"blue.json").write_text(json.dumps(CAL))
        self.assertEqual(len(self.position_cli(directory, "--identify")), 1)
        for change in (None, dict(position="right_far"), dict(calibration_id=None), dict(calibration_id="other"),
                       dict(color="blue"), dict(tray_pregrasp_reference=dict(frame="right_zero", lift_m=.5,
                            position_m=[.1, .01, .015], rpy_deg=[0., 20., 0.])),
                       dict(tray_grasp_reference=dict(frame="left_zero",
                            position_m=[.1, .01, .015], rpy_deg=[0., 20., 0.]))):
            with self.subTest(change=change):
                self.http = Console()
                if change:
                    slot = {**dict(position="right_near", calibration_id="test"), **change}
                    (directory/"right_near.json").write_text(json.dumps(slot))
                requests = self.position_cli(directory, "--execute", expected=1)
                self.assertEqual(len(requests), 1)
                self.assertFalse(any(k in ("gripper", "pose") for k, _ in self.http.calls))

    def test_resume_keeps_original_slot(self):
        directory = self.position_directory()
        saved = dict(self.regrasp_record(), position="left_far")
        self.http.positions["left"] = EndPose("left_zero", (.268, .102, -.059), (1.2, .4, .6))
        saved["arms"]["left"] = asdict(self.http.positions["left"])
        (directory/"resume.json").write_text(json.dumps(saved))
        ref = dict(frame="left_zero", position_m=[.24, .1, -.096], rpy_deg=[3., 5., -9.])
        (directory/"left_far.json").write_text(json.dumps(dict(
            position="left_far", calibration_id="test", table_in_place_reference=ref)))
        requests = self.position_cli(directory, "--resume-regrasp", str(directory/"resume.json"), "--execute")
        self.assertEqual(requests[0]["target_location"], "table_left_of_tray")
        self.assertEqual(requests[1]["initial_detection"]["position"], "left_far")
        self.assertEqual(requests[1]["calibration"]["position"], "left_far")
        goal = requests[1]["left_table_regrasp"]["reference_endpoint"]
        self.assertEqual(goal["position_m"][:2], requests[1]["subtask_start"]["position_m"][:2])
        self.assertEqual(goal["position_m"][2], ref["position_m"][2])
        self.assertEqual(goal["rpy_deg"], [0., 0., 0.])

    def test_read_only_grip_sample(self):
        self.http.energy["is_charging"] = True
        self.enterContext(patch("grab_and_move.test.live_pick.sleep"))
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = directory/"left_near.json"
        path.write_text(json.dumps(dict(position="left_near", calibration_id="test",
                                        grip_range_rad=dict(left=None, right=None))))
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

    def test_direct_close_without_presampling_for_regrasp(self):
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
                self.assertEqual((held.arm, held.opening_rad), (side, .53))
                closes = [b["side"] for k, b in self.http.calls if k == "gripper" and b["target"] == 0.]
                self.assertEqual(closes, [side, side])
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
        self.assertEqual(self.run_trial().arm, self.side)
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
        self.assertEqual(self.run_trial().arm, self.side)

    def test_missing_mode_on_acquire_is_read_again_without_mode_write(self):
        original = self.http.readings
        missing = []

        def delayed():
            status = original()
            if self.http._token and not missing:
                status["readings"]["mode"]["mode"] = None
                missing.append(True)
            return status

        with patch.object(self.http, "readings", delayed), patch("grab_and_move.pour_console.sleep"):
            self.assertEqual(self.run_trial().arm, self.side)
        self.assertTrue(missing)
        self.assertNotIn("mode", [path for path, _ in self.http.calls])

    def test_stale_mode_after_pose_completion_rechecks_same_pose(self):
        original = self.http.readings
        polls = []

        def delayed():
            status = original()
            if self.http.pose_count == 1:
                polls.append(status["time"])
                if len(polls) == 2:
                    status["reading_times"]["mode"] -= 5.
            return status

        with patch.object(self.http, "readings", delayed):
            self.assertEqual(self.run_trial().arm, self.side)
        self.assertGreaterEqual(len(polls), 3)
        self.assertNotIn("stop", [path for path, _ in self.http.calls])

    def test_mode_outage_does_not_hide_wrong_mode_lost_control_or_job_change(self):
        for fault, reason, reads in (("persistent", "遥测未恢复.*mode", 4),
                                     ("wrong", "切换到关节模式", 2),
                                     ("control", "控制权已丢失", 2),
                                     ("job", "被替换", 2),
                                     ("estop", "急停", 1)):
            with self.subTest(fault=fault):
                self.http = Console()
                original = self.http.readings
                polls = []

                def delayed():
                    status = original()
                    if self.http.pose_count == 1:
                        polls.append(status["time"])
                        if len(polls) == 1 or fault == "persistent":
                            status["reading_times"]["mode"] -= 2.1
                            if fault == "estop":
                                status["readings"]["health"]["safety"]["emergency_stop_active"] = True
                        elif fault == "wrong":
                            status["readings"]["mode"]["mode"] = 0
                        elif fault == "control":
                            status["mine"] = False
                        elif fault == "job":
                            status["job"]["id"] = "replacement"
                    return status

                with patch.object(self.http, "readings", delayed), self.assertRaisesRegex(RobotError, reason):
                    self.run_trial()
                self.assertEqual(len(polls), reads)
                self.assertEqual(self.http.pose_count, 1)
                self.assertEqual([path for path, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_charging_does_not_block_pick_table_release(self):
        for side in SIDES:
            with self.subTest(side=side):
                self.side = side
                self.http = Console()
                self.http.energy["is_charging"] = True
                self.assertEqual(self.run_trial().arm, self.side)
                self.assertEqual(sum(path == "gripper" and cmd["target"] > 0
                                     for path, cmd in self.http.calls), 2)

    def test_power_fault_still_blocks_pick(self):
        self.http.energy.update(is_charging=True, has_power_fault=True)
        with self.assertRaisesRegex(RobotError, "供电"):
            self.run_trial()
        self.assertFalse(self.http.calls)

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

    def test_narrowed_during_plan_continues_lift_without_extra_planning(self):
        def drop(**request):
            if unpack(request).get("subtask", {}).get("action") == "lift":
                self.http.grips["right"] = .33
            return self.model(**request)
        self.api.chat.completions.create.side_effect = drop
        self.run_trial(cal=dict(CAL, grip_range_rad={}))
        plans = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        lifts = [p for p in plans if p.get("subtask_number") == 4]
        self.assertEqual([p["arms"]["right"]["opening_rad"] for p in lifts], [.42, .33])
        self.assertEqual(self.http.pose_count, 9 if self.side == "right" else 7)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_lift_narrowing_at_threshold_keeps_goal_without_extra_confirmation(self):
        for side, step, pos in (("right", 2, .10), ("left", 2, .18), ("left", 7, .10)):
            with self.subTest(side=side, step=step):
                self.http, self.side = Console(), side
                self.http.grip_changes[step] = pos
                self.inputs.reset_mock()
                held = self.run_trial()
                words = [self.respond(c.args[0]) for c in self.inputs.call_args_list]
                self.assertEqual(words.count("held"), 2)
                self.assertNotIn("retry", words)
                self.assertNotIn("stop", dict(self.http.calls))
                self.assertEqual(self.http.pose_count, 9 if self.side == "right" else 7)
                self.assertEqual(held.opening_rad, pos if step == 7 else .42)

    def test_loss_retries_only_failed_grasp_with_new_images_and_failure_history(self):
        for side, step, action in (("left", 2, "grasp"), ("right", 3, "grasp"), ("left", 7, "regrasp"), ("right", 9, "regrasp")):
            with self.subTest(side=side, step=step):
                self.http, self.side = Console(), side
                self.http.grip_changes[step] = .099
                self.api.chat.completions.create.reset_mock()
                self.inputs.reset_mock()
                held = self.run_trial()
                self.assertEqual(held.initial_detection.capture_seq, 1)
                words = [self.respond(c.args[0]) for c in self.inputs.call_args_list]
                self.assertEqual(words.count("retry"), 1)
                self.assertEqual(words.count("close"), 3)
                self.assertEqual(words.count("held"), 3)
                calls = [k for k, _ in self.http.calls if k in ("pose", "gripper", "stop")]
                self.assertEqual(calls.count("stop"), 1)
                stop = calls.index("stop")
                self.assertEqual(calls[stop:stop+4], ["stop", "gripper", "pose", "gripper"])
                requests = [c.kwargs for c in self.api.chat.completions.create.call_args_list]
                retry = [unpack(r) for r in requests if "previous_grip_failure" in unpack(r)]
                self.assertGreater(retry[0]["capture_seq"], 1)
                self.assertEqual(retry[0]["target_color"], self.color)
                self.assertEqual(retry[0].get("target_location"), f"table_{side}_of_tray" if action == "regrasp" else None)
                if action == "regrasp":
                    prompt = next(r["messages"][0]["content"] for r in requests if unpack(r) == retry[0])
                    self.assertIn("左上角为 [0,0]", prompt)
                    self.assertIn(f"side={side}", prompt)
                self.assertEqual(retry[1]["subtask"]["action"], action)
                self.assertIsNone(retry[1]["previous_target"])
                failure = retry[1]["previous_grip_failure"]
                self.assertEqual((failure["arm"], failure["grasp_action"]), (side, action))
                self.assertEqual((failure["opening_at_close_rad"], failure["opening_at_loss_rad"]), (.42, .099))
                self.assertGreater(failure["stopped_pose"]["position_m"][2], failure["grasp_pose"]["position_m"][2])
                self.assertEqual(len(retry), 4 if side == "right" else 3)
                for r in retry:
                    self.assertEqual(r["previous_grip_failure"], failure)
                self.assertIn("瓶口", next(r["messages"][0]["content"] for r in requests if unpack(r) == retry[1]))
                self.assertEqual(retry[2]["subtask_start"], retry[2]["arms"][side]["endpoint"])

    def test_running_lift_loss_stops_before_retry_and_checks_new_position(self):
        directory = self.position_directory()
        self.side, self.color = "left", "yellow"
        (directory/"left_near.json").write_text(json.dumps(dict(position="left_near", calibration_id="test")))
        self.http.grip_changes[2] = .02
        self.http.pose_failures[2] = dict(state="running", progress=.4)
        original = self.http._call
        def request(path, body=None, **kwargs):
            if path == "stop" and self.http.job.get("state") == "running":
                self.http.job.update(state="cancelled", error="stopped")
                self.row = "far"
            return original(path, body, **kwargs)
        self.http._call = request
        requests = self.position_cli(directory, "--execute", expected=1)
        self.assertEqual(requests[-1]["target_color"], "yellow")
        self.assertIn("previous_grip_failure", requests[-1])
        calls = [k for k, _ in self.http.calls if k in ("pose", "gripper", "stop")]
        self.assertEqual(calls, ["gripper", "pose", "gripper", "pose", "stop", "gripper", "stop"])

    def test_loss_after_held_before_first_lift_and_during_replanning(self):
        def respond(text):
            if "输入 held" in text and self.http.pose_count == 1:
                self.http.grips["right"] = .01
            return self.respond(text)
        self.inputs.side_effect = respond
        self.http.pose_failures[2] = dict(state="failed", phase="planning", progress=0.,
                                          error="末端直线路径不可达或触及关节限位，未下发运动")
        def model(**request):
            response = self.model(**request)
            if "rejected_plans" in unpack(request):
                payload = json.loads(response.choices[0].message.content)
                payload["position_m"][0] -= .01
                return answer(payload)
            return response
        self.api.chat.completions.create.side_effect = model
        self.run_trial()
        requests = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual(requests[2]["previous_grip_failure"]["opening_at_close_rad"], .42)
        self.assertEqual(requests[4]["previous_grip_failure"], requests[2]["previous_grip_failure"])
        self.assertTrue(requests[4]["rejected_plans"])
        self.assertNotIn("previous_grip_failure", requests[-1])

    def test_second_lift_loss_stops_without_reopening(self):
        self.http.grip_changes = {2: .08, 4: .04}
        with self.assertRaisesRegex(PlanError, "已重抓一次"):
            self.run_trial()
        self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])
        self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 4)
        self.assertEqual(self.http.pose_count, 4)

    def test_loss_without_confirmed_support_or_with_holding_signal_never_opens(self):
        for blocked in ("retry", "holding"):
            with self.subTest(blocked=blocked):
                self.http = Console()
                self.http.grip_changes[2] = .06
                original = self.http.readings
                def readings():
                    status = original()
                    if blocked == "holding" and self.http.pose_count >= 2:
                        status["readings"]["health"]["execution"]["is_holding_object"] = True
                    return status
                self.http.readings = readings
                self.inputs.side_effect = lambda text: ("cancel" if self.http.pose_count >= 2
                                                       and self.respond(text) == blocked else self.respond(text))
                with self.assertRaises(RobotError):
                    self.run_trial()
                self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 2)
                self.assertEqual(self.http.pose_count, 2)

    def test_transfer_can_leave_initial_grip_range_without_stopping(self):
        self.side = "left"
        self.http.grip_changes[3] = .20
        self.assertEqual(self.run_trial().arm, self.side)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_lost_or_open_grip_stops_horizontal_transfer_without_release(self):
        self.side = "left"
        for value in (.099, 1.526):
            with self.subTest(value=value):
                self.http = Console()
                self.http.grip_changes[3] = value
                with self.assertRaisesRegex(RobotError, "夹持开度异常"):
                    self.run_trial()
                self.assertEqual(self.http.pose_count, 3)
                self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 2)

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

    def test_after_progress_waits_for_speeds_and_discards_unstable_images(self):
        trial = LivePick(self.http, CAL)
        with trial.session():
            obs = trial.get_observation(required=(), timeout_s=6.)
            trial.move_and_wait("left", EndPose("left_zero", (.13, 0., .1), (0.,)*3), trial.snapshot(obs))
            read = self.http.readings
            # 先在采图前超限，再在首组图采集结束时超限。第二组才可用于规划。
            speeds = iter([-.05, .049, 0., .06, 0., 0., 0.])
            def feedback():
                status = read()
                status["readings"]["left_joints"]["velocity"][4] = next(speeds)
                return status
            with patch.object(self.http, "readings", side_effect=feedback), \
                    patch.object(self.http, "capture", wraps=self.http.capture) as capture, \
                    patch("grab_and_move.test.pick_console.sleep") as wait:
                after = trial.get_observation(required=(), timeout_s=6.)
            self.assertEqual([args[0][0] for args in wait.call_args_list], [.1, .1])
            self.assertEqual([args[0][0] for args in capture.call_args_list], [2, 2])
            self.assertEqual(after.capture_seq, 2)
            self.assertEqual(self.http.pose_count, 1)

    def test_after_progress_velocity_timeout_shares_three_second_deadline(self):
        trial = LivePick(self.http, CAL)
        clock = [0.]
        def wait(delay):
            self.assertLessEqual(delay, .1)
            clock[0] += delay
        read = self.http.readings
        def feedback():
            status = read()
            if clock[0] < 1.:
                status["job"]["state"] = "running"
            status["readings"]["right_joints"]["velocity"][0] = -.07
            return status
        with self.assertRaisesRegex(RobotTimeout, "等待停稳超时.*right 臂未停稳.*0.0700"), trial.session():
            obs = trial.get_observation(required=(), timeout_s=6.)
            trial.move_and_wait("right", EndPose("right_zero", (.13, 0., .1), (0.,)*3), trial.snapshot(obs))
            with patch.object(self.http, "readings", side_effect=feedback), \
                    patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: clock[0]), \
                    patch("grab_and_move.test.pick_console.sleep", side_effect=wait):
                trial.get_observation(required=(), timeout_s=6.)
        self.assertAlmostEqual(clock[0], 3.)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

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

    def test_observation_change_replans_from_new_four_views_without_sending_old_pose(self):
        directory = self.confirmation_directory()
        for change in ("position", "angle", "opening"):
            with self.subTest(change=change):
                self.http = Console()
                def plan(**request):
                    data = unpack(request)
                    if data.get("capture_seq") == 2:
                        pose = self.http.positions["right"]
                        if change == "position":
                            self.http.positions["right"] = replace(pose, position_m=(.107, 0., .1))
                        elif change == "angle":
                            self.http.positions["right"] = replace(pose, rpy_deg=(0., 0., 1.2))
                        else:
                            self.http.grips["left"] -= .06
                        return answer(dict(capture_seq=2, frame="right_zero", position_m=[.18, 0., .1],
                                           rpy_deg=[0., 0., 0.], is_final_step=True))
                    return self.model(**request)

                self.api.chat.completions.create.side_effect = plan
                requests = self.position_cli(directory, "--execute", "--confirmation-mode", "free")
                first, retry = requests[1:3]
                self.assertEqual([first["subtask_number"], retry["subtask_number"]], [2, 2])
                self.assertGreater(retry["capture_seq"], first["capture_seq"])
                self.assertIn("观测后机械臂或夹爪发生变化", retry["observation_change"])
                self.assertNotEqual(first["arms"], retry["arms"])
                self.assertIsNone(retry["previous_target"])
                self.assertNotIn("rejected_plans", retry)
                self.assertNotIn([.18, 0., .1], [b["xyz"] for k,b in self.http.calls if k == "pose"])
                self.assertEqual(self.http.pose_count, 9 if self.side == "right" else 7)
                self.assertEqual(sum(k == "gripper" for k,_ in self.http.calls), 4)

    def test_automatic_held_check_reobserves_without_reclosing(self):
        directory = self.confirmation_directory()
        held_frames = []
        def model(**request):
            data = unpack(request)
            if "checkpoint" not in data:
                return self.model(**request)
            if data["checkpoint"] == "held" and data["arm"] == "right":
                held_frames.append(data["capture_seq"])
                if len(held_frames) == 1:
                    self.http.grips["left"] -= .06
            return checkpoint_answer(data["capture_seq"], data["checkpoint"])
        self.api.chat.completions.create.side_effect = model
        self.position_cli(directory, "--execute", "--confirmation-mode", "automatic")
        self.assertEqual(len(held_frames), 3)
        self.assertGreater(held_frames[1], held_frames[0])
        self.assertEqual(sum(k == "gripper" for k,_ in self.http.calls), 4)

    def test_observation_change_during_lift_keeps_progress_and_previous_success(self):
        changed = False
        def respond(text):
            nonlocal changed
            if "输入 move" in text and self.http.pose_count == 2 and not changed:
                changed = True
                self.http.grips["left"] -= .08
            return self.respond(text)
        self.inputs.side_effect = respond
        self.assertEqual(self.run_trial().arm, self.side)
        lifts = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list
                 if unpack(c.kwargs).get("subtask_number") == 4]
        self.assertEqual(len(lifts), 3)
        self.assertEqual(lifts[2]["subtask_start"], lifts[0]["subtask_start"])
        self.assertEqual(lifts[2]["previous_target"], lifts[1]["previous_target"])
        self.assertIn("空爪开度变化", lifts[2]["observation_change"])
        self.assertAlmostEqual(self.http.positions["right"].position_m[2], .30)
        self.assertEqual(self.http.pose_count, 9 if self.side == "right" else 7)

    def test_observation_change_during_camera_capture_discards_group_and_final_prediction(self):
        capture = self.http.capture
        dropped = []
        def unstable(seq, timeout_s=6., *, guard=None):
            if self.http.pose_count == 1 and not dropped:
                dropped.append(seq)
                before = self.http.status()
                self.http.positions["right"] = replace(self.http.positions["right"], position_m=(.14, 0., .1))
                guard(before, self.http.status())
                self.fail("未丢弃变化期间的图像")
            return capture(seq, timeout_s, guard=guard)
        self.http.capture = unstable
        self.assertEqual(self.run_trial().arm, self.side)
        requests = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual([d["subtask_number"] for d in requests[1:3]], [2, 2])
        self.assertGreater(requests[2]["capture_seq"], dropped[0])
        self.assertEqual(requests[2]["arms"]["right"]["endpoint"]["position_m"][0], .14)
        self.assertAlmostEqual(requests[2]["previous_target"]["position_m"][0], .13)
        self.assertEqual(sum(k == "gripper" for k,_ in self.http.calls), 4)

    def test_observation_change_before_closing_replans_approach_only(self):
        changed = False
        def respond(text):
            nonlocal changed
            if "输入 close " in text and not changed:
                changed = True
                self.http.positions["right"] = replace(self.http.positions["right"], position_m=(.14, 0., .1))
            return self.respond(text)
        self.inputs.side_effect = respond
        self.assertEqual(self.run_trial().arm, self.side)
        requests = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual([d["subtask_number"] for d in requests[1:3]], [2, 2])
        self.assertIn("observation_change", requests[2])
        self.assertEqual([k for k,_ in self.http.calls if k in ("pose", "gripper")][:4],
                         ["gripper", "pose", "pose", "gripper"])

    def test_observation_change_before_release_only_rechecks_support(self):
        self.side = "left"
        changed = False
        def respond(text):
            nonlocal changed
            if "输入 release" in text and not changed:
                changed = True
                self.http.grips["right"] -= .08
            return self.respond(text)
        def model(**request):
            data = unpack(request)
            if data.get("checkpoint") == "reobserve_open":
                self.assertEqual(self.http.grips["left"], .42)
                return answer(dict(approved=True, capture_seq=data["capture_seq"], checkpoint=data["checkpoint"]))
            return self.model(**request)
        self.inputs.side_effect = respond
        self.api.chat.completions.create.side_effect = model
        self.assertEqual(self.run_trial().arm, self.side)
        requests = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list]
        self.assertEqual(sum(d.get("checkpoint") == "reobserve_open" for d in requests), 1)
        self.assertEqual(sum(d.get("subtask_number") == 6 for d in requests), 1)
        self.assertEqual(sum(k == "gripper" for k,_ in self.http.calls), 4)

    def test_observation_replanning_bounded_and_never_masks_fault_or_replaced_job(self):
        for case in ("persistent", "base", "job", "estop"):
            with self.subTest(case=case):
                self.http = Console()
                original = self.http.readings
                attempts = []
                def readings():
                    status = original()
                    if attempts and case == "base":
                        status["readings"]["odom"]["pose"]["pose"]["position"]["x"] = .01
                    if attempts and case == "estop":
                        status["estopped"] = True
                    return status
                def respond(text):
                    if "输入 move" in text:
                        attempts.append(text)
                        self.http.grips["left"] -= .06
                        if case == "job":
                            self.http.job = dict(id="other", state="succeeded")
                    return self.respond(text)
                self.http.readings = readings
                self.inputs.side_effect = respond
                with self.assertRaises((PlanError, RobotError)):
                    self.run_trial()
                self.assertEqual(len(attempts), 4 if case == "persistent" else 1)
                self.assertEqual(self.http.pose_count, 0)
                self.assertEqual([k for k,_ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_step_rechecked_after_move_confirmation_replans_from_updated_pose(self):
        def plan(**request):
            data = unpack(request)
            if data.get("capture_seq") == 2:
                return answer(dict(capture_seq=2, frame="right_zero", position_m=[.25, 0., .1],
                                   rpy_deg=[0., 0., 0.], is_final_step=True))
            return self.model(**request)

        def respond(text):
            if "输入 move" in text and self.http.pose_count == 0:
                self.http.positions["right"] = EndPose("right_zero", (.099, 0., .1), (0., 0., 0.))
            return self.respond(text)

        self.api.chat.completions.create.side_effect = plan
        self.inputs.side_effect = respond
        self.assertEqual(self.run_trial().arm, self.side)
        retry = unpack(self.api.chat.completions.create.call_args_list[2].kwargs)
        failure, = retry["rejected_plans"]
        self.assertIn("15.100 cm", failure["error"])
        self.assertEqual(failure["start"], retry["arms"]["right"]["endpoint"])
        self.assertEqual(failure["start"]["position_m"][0], .099)
        self.assertFalse(failure["motion_sent"])
        self.assertNotIn([.25, 0., .1], [b["xyz"] for k, b in self.http.calls if k == "pose"])
        self.assertEqual(self.http.pose_count, 9 if self.side == "right" else 7)
        self.assertEqual(sum("输入 move" in c.args[0] for c in self.inputs.call_args_list), 10)

    def test_step_limit_exhaustion_stops_without_asking_to_move(self):
        def plan(**request):
            data = unpack(request)
            if "target_color" in data:
                return self.model(**request)
            return answer(dict(capture_seq=data["capture_seq"], frame="right_zero", position_m=[.1, 0., .1],
                               rpy_deg=[0., 25.-data["capture_seq"], 0.], is_final_step=True))
        self.api.chat.completions.create.side_effect = plan
        with self.assertRaisesRegex(PlanError, "规划轮数上限.*单步超限"):
            self.run_trial(max_rounds=2)
        self.assertEqual(self.api.chat.completions.create.call_count, 3)
        self.assertFalse(any("输入 move" in c.args[0] for c in self.inputs.call_args_list))
        self.assertEqual(self.http.pose_count, 0)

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
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **p))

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
            if data.get("subtask_number") != 4:
                return self.model(**request)
            p = data["arms"]["right"]["endpoint"]
            z0 = data["subtask_start"]["position_m"][2]
            self.assertAlmostEqual(z0, .1)
            if data.get("rejected_plans"):
                self.assertAlmostEqual(p["position_m"][2], z0+.05)
                self.assertAlmostEqual(data["previous_target"]["position_m"][2], z0+.05)
                self.assertAlmostEqual(data["rejected_plans"][0]["target"]["position_m"][2], z0+.10)
            p["position_m"][2] = min(z0+.10, p["position_m"][2]+(.025 if "rejected_plans" in data else .05))
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **p))
        self.api.chat.completions.create.side_effect = replan
        self.assertEqual(self.run_trial().arm, self.side)
        self.assertAlmostEqual(self.http.positions["right"].position_m[2], .30)
        self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 4)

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

    def test_mode_conflict_reobserves_same_step_without_blacklisting_target(self):
        self.side = "left"
        failure = dict(state="failed", phase="checking_scene", progress=0., error=MODE_READ_PENDING)
        self.http.pose_failures = {i: failure for i in (3, 4, 5)}
        self.assertEqual(self.run_trial().arm, self.side)
        stages = [unpack(c.kwargs) for c in self.api.chat.completions.create.call_args_list
                  if unpack(c.kwargs).get("subtask_number") == 5]
        self.assertEqual(len(stages), 4)
        self.assertEqual(len({s["capture_seq"] for s in stages}), 4)
        for s in stages:
            self.assertNotIn("rejected_plans", s)
            self.assertIsNone(s["previous_target"])
            self.assertEqual(s["subtask_start"], stages[0]["subtask_start"])
        self.assertEqual(sum(k == "gripper" for k, _ in self.http.calls), 4)

    def test_pose_502_requires_new_observation_after_verified_refusal(self):
        self.http.lost_pose_replies.update((1, 2))
        self.http.pose_failures[1] = dict(state="failed", phase="checking_scene", progress=0.,
                                          error=MODE_READ_PENDING)
        self.http.pose_failures[2] = dict(state="failed", phase="planning", progress=0.,
                                          error="触及关节限位，未下发运动")
        frames = []

        def replan(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "grasp":
                frames.append(data["capture_seq"])
            if "rejected_plans" not in data:
                return self.model(**request)
            rejection, = data["rejected_plans"]
            self.assertFalse(rejection["motion_sent"])
            self.assertIn("502", rejection["error"])
            pose = data["arms"]["right"]["endpoint"]
            pose["position_m"][0] += .015
            return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **pose))

        self.api.chat.completions.create.side_effect = replan
        self.assertEqual(self.run_trial().arm, "right")
        self.assertEqual(frames, [2, 3, 4])
        self.assertEqual(sum(path == "control/acquire" for path, _ in self.http.calls), 1)

    def test_mode_conflict_is_bounded_and_checks_post_failure_state(self):
        failure = dict(state="failed", phase="checking_scene", progress=0., error=MODE_READ_PENDING)
        for case in ("limit", "moved", "replaced", "stale", "lost", "mode"):
            with self.subTest(case=case):
                self.http = Console()
                self.http.pose_failures = {i: failure for i in range(2, 6)}
                read = self.http.readings
                def changed():
                    s = read()
                    if self.http.pose_count == 2:
                        if case == "moved":
                            s["readings"]["right_pose"]["pose"]["position"]["x"] += .02
                        if case == "replaced":
                            s["job"]["id"] = "other"
                        if case == "stale":
                            s["reading_times"]["mode"] = s["job"]["finished"]
                        if case == "lost":
                            s["readings"]["right_grip"]["position"] = .05
                        if case == "mode":
                            s["readings"]["mode"]["mode"] = 0
                    return s
                self.http.readings = changed
                with self.assertRaises((PlanError, RobotError)):
                    self.run_trial()
                self.assertEqual(self.http.pose_count, 5 if case == "limit" else 2)
                self.assertEqual([k for k, _ in self.http.calls[-2:]], ["stop", "control/release"])

    def test_ambiguous_or_unrelated_failure_never_replans(self):
        for phase, progress, error in [
            ("command_sent", 0., MODE_READ_PENDING),
            ("checking_scene", .1, MODE_READ_PENDING),
            ("checking_scene", 0., MODE_READ_PENDING + " additional fault"),
            ("checking_scene", 0., MODE_READ_PENDING.replace("GetManipulatorControlMode", "Other")),
            ("planning", 0., "路径不可达"),
            ("planning", 0., "急停，未下发运动"),
            ("command_sent", 0., "触及关节限位，未下发运动"),
            ("planning", .1, "路径不可达，未下发运动"),
            ("planning", 0., "逆解在奇异点附近不连续"),
            ("command_sent", 0., "逆解在奇异点附近不连续，未下发运动"),
            ("planning", .1, "逆解在奇异点附近不连续，未下发运动"),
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

    def test_pose_502_binds_running_job_and_never_dispatches_twice(self):
        self.http.lost_pose_replies.add(1)
        original = self.http.readings
        states = iter(("old", "running", "succeeded"))

        def delayed():
            status = original()
            if self.http.pose_count == 1:
                state = next(states, None)
                if state == "old":
                    status["job"] = {}
                elif state == "running":
                    status["job"].update(state="running", phase="command_sent", progress=.5, finished=None)
            return status

        with patch.object(self.http, "readings", side_effect=delayed):
            self.assertEqual(self.run_trial().arm, "right")
        self.assertEqual(self.http.pose_count, sum("输入 move" in c.args[0] for c in self.inputs.call_args_list))
        self.assertEqual(sum(path == "control/acquire" for path, _ in self.http.calls), 1)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_pose_502_ambiguous_status_never_replans_or_opens_gripper(self):
        self.enterContext(patch("grab_and_move.pour_console.monotonic", side_effect=lambda: self.http.t))
        self.enterContext(patch("grab_and_move.pour_console.sleep"))
        for case in ("missing", "wrong_arm", "stale", "replaced", "lost_lease", "off_target",
                     "target_mismatch", "started_motion", "drift_on_rejection", "missing_finished",
                     "stale_feedback", "wrong_target", "motion_sent"):
            with self.subTest(case=case):
                self.http = Console()
                self.http.lost_pose_replies.add(1)
                original = self.http.readings
                count = 0

                def status():
                    nonlocal count
                    reply = original()
                    if not self.http.pose_count:
                        return reply
                    count += 1
                    job = reply["job"]
                    if case == "missing":
                        job.clear()
                    elif case == "wrong_arm":
                        job["kind"] = "pose-left"
                    elif case == "stale":
                        job["started"] = 1.
                    elif case == "replaced" and count > 1:
                        job["id"] = "another"
                    elif case == "lost_lease":
                        reply["mine"] = False
                    elif case == "off_target":
                        reply["readings"]["right_pose"]["pose"]["position"]["x"] += .03
                    elif case == "target_mismatch":
                        job["xyz"] = [0., 0., 0.]
                    elif case == "wrong_target":
                        job["target"] = {"side": "left"}
                    elif case == "stale_feedback":
                        reply["reading_times"]["right_pose"] = 0.
                    elif case == "motion_sent":
                        job.update(state="failed", phase="planning", motion_sent=True,
                                   progress=0., error="路径不可达，未下发运动")
                    elif case == "missing_finished":
                        job.pop("finished")
                    elif case in ("started_motion", "drift_on_rejection"):
                        if case == "started_motion" and count == 1:
                            job.update(state="running", phase="command_sent", progress=.1)
                        else:
                            job.update(state="failed", phase="planning", progress=0., error="路径不可达，未下发运动")
                    return reply

                with patch.object(self.http, "readings", side_effect=status), self.assertRaises(RobotError):
                    self.run_trial()
                self.assertEqual(self.http.pose_count, 1)
                self.assertEqual([p for p, _ in self.http.calls[-2:]], ["stop", "control/release"])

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

    def camera_group(self, start, skew=.18):
        frames = observation(1).frames
        return [replace(frames[k], timestamp_s=start+i*skew/3) for i, k in enumerate(CAMERAS)]

    def test_camera_skew_after_motion_retries_only_images(self):
        # 复现一次左臂已成功、四图时间差 519 ms 的情况。
        trial = LivePick(self.http, CAL)
        with trial.session():
            obs = trial.get_observation(required=(), timeout_s=3.)
            trial.move_and_wait("left", EndPose("left_zero", (.12, 0., .1), (0., 0., 0.)), trial.snapshot(obs))
            t = self.http.t
            original = self.http._call
            methods = []
            frames = iter(self.camera_group(t+.4, .519) + self.camera_group(t+.6))

            def send(path, body=None, **kwargs):
                if path == "rpc":
                    methods.append(body["key"])
                    return next(frames)
                return original(path, body, **kwargs)

            with patch.object(self.http, "capture", PickHTTP.capture.__get__(self.http)), \
                    patch.object(self.http, "_call", side_effect=send), \
                    patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value), \
                    redirect_stdout(StringIO()) as log:
                result = trial.get_observation(required=(), timeout_s=6.)
            self.assertIn("519.0 ms", log.getvalue())
            self.assertIn("right_wrist_rgb", log.getvalue())
            self.assertIn("已恢复", log.getvalue())
            self.assertEqual(result.capture_seq, 2)
            self.assertAlmostEqual(result.frames["head_rgb"].timestamp_s, t+.6)
            self.assertEqual(methods, list(CAMERAS.values())*2)
            self.assertEqual([k for k, _ in self.http.calls if k in ("pose", "gripper")], ["pose"])

    def test_camera_timeout_restarts_group_with_remaining_budget(self):
        client = PickHTTP("offline.invalid")
        clock = [0.]
        replies = iter(self.camera_group(1.) + self.camera_group(5.))

        def read(*args, **kwargs):
            clock[0] += .76 if clock[0] < 3. else .1
            return next(replies)

        with patch.object(client, "_call", side_effect=read) as send, \
                patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: clock[0]), \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value), \
                redirect_stdout(StringIO()) as log:
            images = client.images(9)
        self.assertIn("四图采集超时", log.getvalue())
        self.assertEqual(send.call_count, 8)
        self.assertEqual(images.frames["head_rgb"].timestamp_s, 5.)

    def test_stale_camera_group_rechecked_with_new_status(self):
        client = PickHTTP("offline.invalid")
        with patch.object(client, "ready", side_effect=[{"time": t} for t in (10., 10.3, 11., 11.3)]), \
                patch.object(client, "_call", side_effect=self.camera_group(9.) + self.camera_group(11.)), \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value):
            before, images, after = client.capture(2)
        self.assertEqual((before["time"], after["time"]), (10., 11.3))
        self.assertEqual(images.frames["head_rgb"].timestamp_s, 11.)

    def test_camera_skew_retries_are_bounded_and_guard_failure_stops(self):
        client = PickHTTP("offline.invalid")
        with patch.object(client, "_call", side_effect=self.camera_group(1., .519)*3) as send, \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value):
            with self.assertRaisesRegex(RobotError, "整组重采失败.*519.0 ms"):
                client.images(4)
            self.assertEqual(send.call_count, 12)
        guard = Mock(side_effect=RobotError("夹持开度异常"))
        with patch.object(client, "ready", return_value={"time": 1.}), \
                patch.object(client, "_call", side_effect=self.camera_group(1., .519)) as send, \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value):
            with self.assertRaisesRegex(RobotError, "夹持开度异常"):
                client.capture(4, guard=guard)
            self.assertEqual(send.call_count, 4)

    def test_camera_total_deadline_prevents_another_read(self):
        client = PickHTTP("offline.invalid")
        clock = [0.]

        def timeout(*args, **kwargs):
            clock[0] += 1.
            raise TimeoutError("head_rgb")

        with patch.object(client, "_call", side_effect=timeout) as send, \
                patch("grab_and_move.test.pick_console.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RobotTimeout, "总时限"):
                client.images(1, timeout_s=1.)
        self.assertEqual(send.call_count, 1)

    def test_future_frame_is_not_treated_as_temporary_skew(self):
        client = PickHTTP("offline.invalid")
        with patch.object(client, "ready", return_value={"time": 1.}), \
                patch.object(client, "_call", side_effect=self.camera_group(2.)) as send, \
                patch("grab_and_move.test.pick_console.frame", side_effect=lambda name, value: value):
            with self.assertRaisesRegex(RobotError, "时间戳超前"):
                client.capture(1)
        self.assertEqual(send.call_count, 4)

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
