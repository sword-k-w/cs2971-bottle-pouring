"""四图消息、独立零位系、模型输出与控制台调用之间的边界。"""

import base64
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import zlib

from openai import APIConnectionError

from grab_and_move.pick import PickConsole, ReceiveGapTooSmall, check_receive_gap, pick_bottle
from grab_and_move.pick_check import CheckResult
from grab_and_move.pick_gpt import EndPose, Snapshot, VIEWS, build_request, gpt_pose_planner
from grab_and_move.pick_plan import PlanError
from robot.feedback import Observation
from robot.fixtures import sample_feedback, sample_frames


ZERO = (0., 0., 0.)
CAL = {"id": "test", "tcp_offset_m": {"left": (.10, 0., 0.), "right": (.12, 0., 0.)},
       "neutral_origin_m": {"left": (0., .2, .5), "right": (0., -.2, .5)}}


def observation(seq):
    frames = sample_frames(seq)
    for i, name in enumerate(tuple(VIEWS)[:3]):
        frames[name] = replace(frames[name], shape=(4, 4, 3), data=bytes([30*i, 21, 42])*16)
    return Observation("demo", str(seq), seq, seq, sample_feedback("demo"), frames, "test")


def answer(payload):
    msg = SimpleNamespace(refusal=None, content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=msg)])


def checkpoint_answer(seq, word, approved=True):
    reply = dict(capture_seq=seq, checkpoint=word, approved=approved)
    if word == "move":
        reply["reason"] = "通过" if approved else "路径净空不足或不确定"
    return answer(reply)


def unpack(request):
    return json.loads(request["messages"][1]["content"][0]["text"])


class VisionTest(TestCase):
    def setUp(self):
        self.poses = {"left": EndPose("left_zero", (.15, .02, .03), ZERO),
                      "right": EndPose("right_zero", (.24, -.06, .04), ZERO)}
        self.devices = Mock(session_id="demo")
        self.devices.get_observation.side_effect = (observation(i) for i in range(1, 80))
        self.devices.confirms_observation.return_value = True
        self.console = Mock(spec=PickConsole)
        self.console.snapshot.side_effect = self.snapshot
        # 两个流程用同一组像素，半区完全取决于首轮回复。
        self.identification = dict(capture_seq=1, target_color="blue", position="right_near",
                                   bottle_center_pixel=[1, 2], bottle_top_pixel=[1, 0],
                                   bottle_bottom_pixel=[1, 3])
        self.console.grip_verified.return_value = True
        self.checker = Mock(return_value=CheckResult("completed"))
        self.console.move_and_wait.side_effect = self.move
        self.client = Mock()
        self.api = self.client.chat.completions.create
        self.api.side_effect = self.respond
        self.plan = gpt_pose_planner(self.client, "mock-model")

    def test_move_review_rejects_stale_mismatched_or_inconsistent_approval(self):
        from robot.errors import RobotError

        planner = gpt_pose_planner(self.client, "offline")
        review = dict(capture_seq=7, checkpoint="move", approved=True, reason="通过")
        for change, expected in ((dict(capture_seq=6), "帧号不符"),
                                 (dict(checkpoint="open"), "检查点不符"),
                                 (dict(reason="视野遮挡"), "无效或矛盾"),
                                 (dict(approved=False), "无效或矛盾"),
                                 (dict(approved=1), "无效或矛盾")):
            self.api.side_effect = None
            self.api.return_value = answer(review | change)
            with self.subTest(change=change), self.assertRaisesRegex(RobotError, expected):
                planner.review_checkpoint(observation(7), color="red", checkpoint="move",
                                          requirement="确认路径净空", arm="left", target=self.poses["left"],
                                          poses=self.poses, openings={}, calibration=CAL | {"cameras": {}})

    def snapshot(self, obs):
        return Snapshot(obs, self.poses["left"], self.poses["right"], CAL)

    def move(self, arm, pose, sample):
        self.assertEqual(arm+"_zero", pose.frame)
        self.poses[arm] = pose

    def respond(self, **request):
        data = unpack(request)
        if "after_regrasp" in data:
            return answer(dict(capture_seq=data["capture_seq"], secure=True, middle=True, parallel=True))
        if request["response_format"]["json_schema"]["name"] == "identify_bottle":
            self.console.grip_and_wait.assert_not_called()
            self.console.move_and_wait.assert_not_called()
            return answer(self.identification)
        position = data["arms"][data["arm"]]["endpoint"]["position_m"]
        if data["subtask"]["action"] == "lift":
            position[2] += .05 if data["arm"] == "right" else .10
        elif data["subtask"]["action"] == "retreat" and data["arm"] == "right":
            position[0] -= .10
        else:
            position[0] += .10
        reply = dict(capture_seq=data["capture_seq"], frame=data["frame"],
                     position_m=position, rpy_deg=ZERO, is_final_step=True)
        if data["subtask"]["action"] == "receive":
            reply["blocked"] = False
        return answer(reply)

    def run_pick(self):
        return pick_bottle(self.devices, "blue", console=self.console, planner=self.plan, checker=self.checker)

    def test_connection_retry_limit_resets_after_each_success(self):
        def responses():
            for seq in (1, 2):
                for _ in range(5):
                    yield APIConnectionError(request=Mock(headers={}))
                yield answer(dict(self.identification, capture_seq=seq))
        self.api.side_effect = responses()
        with patch("grab_and_move.pick_gpt.sleep") as wait:
            for seq in (1, 2):
                result = self.plan.identify_images("blue", observation(seq))
                self.assertEqual(result.capture_seq, seq)
        self.assertEqual([c.args[0] for c in wait.call_args_list], [.2, .4, .8, 1., 1.]*2)
        self.assertEqual([unpack(c.kwargs)["capture_seq"] for c in self.api.call_args_list], [1]*6+[2]*6)

    def test_connection_retry_keeps_original_timeout_budget(self):
        self.client.timeout = 35.
        self.api.side_effect = APIConnectionError(request=Mock(headers={}))
        with patch("grab_and_move.pick_gpt.monotonic", side_effect=[0., 30., 30.2, 34.9]), \
                patch("grab_and_move.pick_gpt.sleep") as wait, self.assertRaises(APIConnectionError):
            self.plan.identify_images("blue", observation(1))
        wait.assert_called_once_with(.2)
        self.assertEqual(self.api.call_count, 2)
        self.assertAlmostEqual(self.api.call_args.kwargs["timeout"], 4.8)

    def test_non_connection_error_and_invalid_reply_are_not_retried(self):
        self.api.side_effect = [ValueError("invalid request"), answer({})]
        with patch("grab_and_move.pick_gpt.sleep") as wait:
            with self.assertRaisesRegex(ValueError, "invalid request"):
                self.plan.identify_images("blue", observation(1))
            with self.assertRaisesRegex(PlanError, "模型回复字段不符"):
                self.plan.identify_images("blue", observation(2))
        wait.assert_not_called()
        self.assertEqual(self.api.call_count, 2)

    def test_receive_gap_uses_rotated_offsets_and_separate_zero_origins(self):
        left = EndPose("left_zero", (0., 0., .1), ZERO)
        right = EndPose("right_zero", (0., 0., .22), (0., 30., 0.))
        sample = Snapshot(observation(1), left, right, CAL)
        # 末端相差 12 cm，但右爪指垫因俯仰低了 6 cm。
        with self.assertRaises(ReceiveGapTooSmall):
            check_receive_gap(sample, left, right)
        cal = dict(CAL, neutral_origin_m={"left": (0., .2, .5), "right": (0., -.2, .53)})
        self.assertAlmostEqual(check_receive_gap(replace(sample, calibration=cal), left, right), .09)
        with self.assertRaises(ReceiveGapTooSmall):
            check_receive_gap(sample, left, replace(right, position_m=ZERO))
        with self.assertRaisesRegex(PlanError, "零位高度"):
            check_receive_gap(replace(sample, calibration=dict(CAL, neutral_origin_m={})), left, right)

    def test_images_and_task_on_every_request(self):
        held = self.run_pick()
        self.assertEqual(held.arm, "left")
        self.assertIsNone(held.original_bottom_odom_m)
        self.assertEqual(held.initial_detection.side, "right")
        self.assertEqual(held.initial_detection.bottle_bottom_pixel, (1, 3))
        self.assertEqual(self.api.call_count, 9)
        self.assertEqual(self.api.call_count, self.console.move_and_wait.call_count+2)
        data = []
        for index, call in enumerate(self.api.call_args_list):
            request = call.kwargs
            item = unpack(request)
            content = request["messages"][1]["content"]
            self.assertEqual(len(content), 9)
            for i, view in enumerate(VIEWS):
                self.assertTrue(content[i*2+1]["text"].startswith(view))
                image = content[i*2+2]["image_url"]["url"]
                self.assertTrue(image.startswith("data:image/png;base64,"))
                png = base64.b64decode(image.split(",")[1])
                raw = zlib.decompress(png[41:41+int.from_bytes(png[33:37], "big")])
                if i < 3:
                    self.assertEqual(raw[1:4], bytes([30*i, 21, 42]))
                else:
                    self.assertEqual(raw, bytes([0, 50, 60, 0, 70, 0]))
            schema = request["response_format"]["json_schema"]
            if index == 0:
                self.assertEqual(schema["name"], "identify_bottle")
                self.assertCountEqual(schema["schema"]["properties"]["position"]["enum"],
                                      ["left_near", "left_far", "right_near", "right_far", "unknown"])
                self.assertEqual(set(schema["schema"]["required"]), set(self.identification))
                self.assertEqual(item, dict(capture_seq=1, target_color="blue", head_rgb_size_px=[4, 4]))
                continue
            if index == self.api.call_count-1:
                self.assertEqual(schema["name"], "inspect_left_grip")
                self.assertFalse(item["after_regrasp"])
                self.assertGreater(item["capture_seq"], data[-1]["capture_seq"])
                continue
            self.assertEqual(schema["name"], "next_end_pose")
            self.assertIn("is_final_step", schema["schema"]["required"])
            self.assertEqual(schema["schema"]["properties"]["is_final_step"], {"type": "boolean"})
            self.assertIn("is_final_step", request["messages"][0]["content"])
            self.assertEqual(item["initial_detection"], {**self.identification, "side": "right"})
            self.assertEqual(item["bottle_side"], "right")
            data.append(item)
            self.assertNotIn("goal", item)
            self.assertNotIn("choices", item)
            self.assertEqual(item["color"], "blue")
            self.assertEqual(len(item["full_task"]), 11)
            self.assertEqual(item["frame"], item["arm"]+"_zero")
            self.assertEqual(item["arms"]["left"]["endpoint"]["frame"], "left_zero")
            self.assertEqual(item["arms"]["right"]["endpoint"]["frame"], "right_zero")
        self.assertEqual([d["arm"] for d in data], ["right"]*5+["left", "right"])
        self.assertEqual(len({d["capture_seq"] for d in data}), len(data))
        for turn in data[1:4]:
            self.assertEqual(turn["subtask_start"], data[1]["subtask_start"])
        self.assertEqual(data[2]["previous_target"], data[2]["arms"]["right"]["endpoint"])
        self.assertIsNone(data[-1]["previous_target"])
        self.assertEqual(data[-2]["subtask"]["action"], "receive")
        self.assertEqual(data[-1]["subtask"]["action"], "retreat")
        self.assertEqual(self.console.grip_and_wait.call_args.args[:2], ("right", "close_empty"))
        self.console.stop.assert_not_called()

    def test_missing_or_non_boolean_final_step_stops_before_moving(self):
        for extra in ({}, {"is_final_step": 1}, {"is_final_step": 0}, {"is_final_step": None},
                      {"is_final_step": "false"}, {"is_final_step": "true"}):
            with self.subTest(extra=extra):
                self.setUp()
                payload = dict(capture_seq=2, frame="right_zero", position_m=[.25, -.06, .04],
                               rpy_deg=ZERO, **extra)
                self.api.side_effect = [answer(self.identification), answer(payload)]
                with self.assertRaises(PlanError):
                    self.run_pick()
                self.console.move_and_wait.assert_not_called()
                self.assertEqual(self.console.grip_and_wait.call_args.args[:2], ("right", "open"))
                self.console.stop.assert_called_once()

    def test_checker_receives_fresh_context_and_can_request_another_step(self):
        self.checker.side_effect = [CheckResult("continue", "尚未对齐"),
                                    CheckResult("completed"), CheckResult("completed"),
                                    CheckResult("completed"), CheckResult("completed")]
        held = self.run_pick()
        contexts = [call.args[0] for call in self.checker.call_args_list]
        self.assertEqual([ctx.task.action for ctx in contexts], ["grasp", "grasp", "transfer", "receive", "retreat"])
        self.assertIs(contexts[0].start, contexts[1].start)
        self.assertIs(contexts[0].detection, held.initial_detection)
        self.assertEqual(contexts[0].start.observation.capture_seq, 2)
        self.assertEqual([ctx.current.observation.capture_seq for ctx in contexts[:2]], [3, 4])
        for ctx in contexts:
            self.assertIs(ctx.is_final_step, True)
            self.assertEqual(ctx.previous_target, ctx.current.pose(ctx.task.arm))
            self.assertTrue(VIEWS.keys() <= ctx.current.observation.frames.keys())
        self.assertEqual(self.console.move_and_wait.call_count, 8)

    def test_uncertain_or_invalid_check_never_closes_gripper(self):
        for result in (CheckResult("uncertain", "目标被遮挡"), CheckResult("invalid"), True, None):
            with self.subTest(result=result):
                self.setUp()
                self.checker.return_value = result
                with self.assertRaises(PlanError):
                    self.run_pick()
                self.console.grip_and_wait.assert_called_once()
                self.assertEqual(self.console.grip_and_wait.call_args.args[:2], ("right", "open"))
                self.console.move_and_wait.assert_called_once()
                self.console.stop.assert_called_once()

    def test_replaced_observation_invalidates_completion(self):
        def check(context):
            self.devices.confirms_observation.return_value = False
            return CheckResult("completed")
        self.checker.side_effect = check
        with self.assertRaisesRegex(PlanError, "判断期间"):
            self.run_pick()
        self.console.grip_and_wait.assert_called_once()
        self.console.stop.assert_called_once()

    def test_lift_overshoot_blocked_before_execution(self):
        def overshoot(**request):
            data = unpack(request)
            if data.get("subtask", {}).get("action") == "lift":
                xyz = data["arms"]["left"]["endpoint"]["position_m"]
                xyz[2] += .13
                return answer(dict(capture_seq=data["capture_seq"], frame=data["frame"],
                                   position_m=xyz, rpy_deg=ZERO, is_final_step=True))
            return self.respond(**request)
        self.identification["position"] = "left_far"
        self.api.side_effect = overshoot
        with self.assertRaisesRegex(PlanError, "累计目标"):
            self.run_pick()
        self.checker.assert_called_once()
        self.console.move_and_wait.assert_called_once()
        self.console.stop.assert_called_once()

    def test_left_flow(self):
        self.identification["position"] = "left_far"
        held = self.run_pick()
        self.assertEqual(held.initial_detection.side, "left")
        self.assertEqual(self.console.grip_and_wait.call_args_list[0].args[:2], ("left", "open"))
        calls = [unpack(c.kwargs) for c in self.api.call_args_list[1:]]
        self.assertTrue(all(item["arm"] == "left" for item in calls))
        self.assertEqual([item["subtask"]["action"] for item in calls],
                         ["grasp", "lift", "stage", "lower", "retreat", "regrasp", "lift"])

    def test_no_right_release_if_left_unconfirmed(self):
        self.console.grip_verified.side_effect = lambda arm, sample: arm == "right"
        with self.assertRaises(PlanError):
            self.run_pick()
        self.assertEqual(self.console.grip_and_wait.call_args.args[:2], ("left", "close"))
        self.console.stop.assert_called_once()

    def test_invalid_grip_inspection_never_starts_table_motion(self):
        for change in (dict(capture_seq=1), dict(secure=0), dict(secure="false"),
                       dict(middle="true"), dict(parallel=1), dict(extra=True)):
            with self.subTest(change=change):
                self.setUp()

                def respond(**request):
                    data = unpack(request)
                    if "after_regrasp" not in data:
                        return self.respond(**request)
                    result = dict(capture_seq=data["capture_seq"], secure=True, middle=True, parallel=True)
                    return answer({**result, **change})

                self.api.side_effect = respond
                with self.assertRaises(PlanError):
                    self.run_pick()
                self.assertEqual(self.console.move_and_wait.call_count, 7)
                self.assertEqual(self.console.grip_and_wait.call_args.args[:2], ("right", "close_empty"))
                self.console.stop.assert_called_once()

    def test_wrong_arm_stale_reply_and_unknown_fields_stop_without_replanning(self):
        for change in ({"frame": "left_zero"}, {"capture_seq": 99}, {"speed": .1}):
            self.setUp()
            payload = dict(capture_seq=2, frame="right_zero", position_m=[.25, -.06, .04], rpy_deg=ZERO, is_final_step=True)
            self.api.side_effect = [answer(self.identification), answer({**payload, **change})]
            with self.subTest(change=change), self.assertRaises(PlanError):
                self.run_pick()
            self.console.move_and_wait.assert_not_called()
            self.console.stop.assert_called_once()
            self.assertEqual(self.api.call_count, 2)

    def test_step_limits_replan_endpoint_rotation_and_pinch_without_sending(self):
        # 第三步仅指垫超限，末端平移 14 cm、转角 18° 均在限内。
        bad = [([.41, -.06, .04], ZERO), ([.25, -.06, .04], [0., 21., 0.]),
               ([.24, .08, .04], [0., 0., 18.])]
        def respond(**request):
            data = unpack(request)
            seq = data["capture_seq"]
            if 2 <= seq <= 4:
                self.console.move_and_wait.assert_not_called()
                xyz, rpy = bad[seq-2]
                return answer(dict(capture_seq=seq, frame="right_zero", position_m=xyz,
                                   rpy_deg=rpy, is_final_step=True))
            return self.respond(**request)

        self.api.side_effect = respond
        self.run_pick()
        requests = [unpack(c.kwargs) for c in self.api.call_args_list]
        self.assertEqual([r["capture_seq"] for r in requests[1:5]], [2, 3, 4, 5])
        for retry in requests[2:5]:
            self.assertEqual(retry["subtask"], requests[1]["subtask"])
            self.assertEqual(retry["subtask_start"], requests[1]["subtask_start"])
            self.assertIsNone(retry["previous_target"])
        failures = requests[4]["rejected_plans"]
        self.assertEqual([r["capture_seq"] for r in failures], [2, 3, 4])
        self.assertTrue(all(r["motion_sent"] is False for r in failures))
        self.assertIn("末端位移 17.000 cm", failures[0]["error"])
        self.assertIn("整体转角 21.000°", failures[1]["error"])
        self.assertIn("指垫中心位移 17.", failures[2]["error"])
        self.assertNotIn("rejected_plans", requests[5])
        self.assertEqual(self.console.move_and_wait.call_count, 7)
        self.assertEqual(self.console.move_and_wait.call_args_list[0].args[2].observation.capture_seq, 5)
        self.console.stop.assert_not_called()

    def test_missing_stale_and_invalid_frames(self):
        initial = observation(1)
        for name in VIEWS:
            frames = dict(initial.frames)
            del frames[name]
            sample = self.snapshot(replace(initial, frames=frames))
            with self.assertRaises(PlanError):
                self.plan.identify("red", sample)
        self.api.assert_not_called()
        stale = dict(observation(2).frames)
        stale["left_wrist_rgb"] = initial.frames["left_wrist_rgb"]
        self.devices.get_observation.side_effect = [initial, replace(observation(2), frames=stale)]
        with self.assertRaises(PlanError):
            self.run_pick()
        self.api.assert_called_once()
        self.console.move_and_wait.assert_not_called()

    def test_invalid_identification_stops_before_opening(self):
        for change in ({"position": "unknown", "bottle_center_pixel": None, "bottle_top_pixel": None,
                        "bottle_bottom_pixel": None}, {"position": "left"}, {"position": "../left_near"},
                        {"position": None}, {"side": "left"}, {"target_color": "red"},
                       {"capture_seq": 2}, {"capture_seq": True}, {"action": "open"},
                       {"bottle_center_pixel": [4, 0]}, {"bottle_bottom_pixel": [0, -1]},
                       {"bottle_top_pixel": [0, 4]}, {"bottle_center_pixel": None},
                       {"bottle_top_pixel": [True, 0]}, {"bottle_bottom_pixel": [2]}):
            self.setUp()
            self.identification.update(change)
            with self.subTest(change=change), self.assertRaises(PlanError):
                self.run_pick()
            self.api.assert_called_once()
            self.console.grip_and_wait.assert_not_called()
            self.console.move_and_wait.assert_not_called()
            self.console.stop.assert_called_once()

    def test_replaced_initial_observation_stops_before_opening(self):
        self.devices.confirms_observation.return_value = False
        with self.assertRaisesRegex(PlanError, "识别期间"):
            self.run_pick()
        self.devices.confirms_observation.assert_called_once_with("1")
        self.console.grip_and_wait.assert_not_called()
        self.console.move_and_wait.assert_not_called()
        self.console.stop.assert_called_once()

    def test_cross_arm_history_blocked(self):
        sample = self.snapshot(observation(1))
        detection = self.plan.identify("blue", sample)
        with self.assertRaises(PlanError):
            build_request("offline", detection, 6, sample, sample.left, sample.right)
