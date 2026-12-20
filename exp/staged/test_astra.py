"""Astra integration tests stop at the HTTP boundary. No external images or calls."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from controller.examples.module_fixtures import TASK
from controller.examples.volume_example import DemoReader
from controller.run import main
from robot.mock import MockRobot

from ..planners.gpt_api import GPTPlanner
from .cycle import Transfer
from .demo import build_controller, mock_transfer, propose
from .planning import AstraProvider


def response(result):
    return dict(status="completed", output=[dict(type="message", content=[
        dict(type="output_text", text=json.dumps(result))])])


def read(body):
    text = body["input"][0]["content"][0]["text"]
    return json.loads(text), propose(SimpleNamespace(prompt=text))


@patch.dict(os.environ, OPENAI_API_KEY="secret-test-key", OPENAI_MODEL="wrong-model")
class AstraTests(unittest.TestCase):
    def test_formal_disconnect_aborts_but_occlusion_allows_reread(self):
        for gpt in (True, False):
            for failure in ("disconnected", "unreadable"):
                with self.subTest(gpt=gpt, failure=failure), TemporaryDirectory() as tmp, \
                        patch.object(GPTPlanner, "_post", side_effect=lambda body: response(read(body)[1])), \
                        patch.object(DemoReader, "read", autospec=True, side_effect=DemoReader.read) as reads, \
                        redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    log = Path(tmp)/"run.jsonl"
                    args = ["--scenario", "test", "--color", "blue", "--target-ml", "40",
                            "--log", str(log), "--readings", failure, "25", "40"]
                    code = main((["--gpt"] if gpt else []) + args)
                    result = json.loads(log.read_text())
                    if failure == "disconnected":
                        self.assertEqual(code, 1)
                        self.assertEqual(reads.call_count, 1)
                        self.assertEqual(result["error"], "camera_disconnected")
                        self.assertEqual(result["events"][-1]["state"], "ABORTED")
                        self.assertEqual(result["pour"]["attempts"], 1)
                        self.assertIsNone(result["reset"])
                    else:
                        self.assertEqual(code, 0)
                        self.assertEqual(reads.call_count, 3)
                        self.assertEqual(result["pour"]["attempts"], 2)
                        self.assertTrue(result["reset"]["success"])

    def test_controller_roundtrip(self):
        requests = []
        def post(body):
            req, result = read(body)
            requests.append(req)
            self.assertEqual(body["model"], "gpt-6.3-astra")
            self.assertFalse(body["store"])
            self.assertTrue(body["text"]["format"]["strict"])
            self.assertFalse(any(s in json.dumps(body) for s in ("secret-test-key", "prompt_file", "/Users/")))
            parts = body["input"][0]["content"][1:]
            labels = [p["text"] for p in parts[::2]]
            self.assertEqual(labels[:3], ["head_rgb", "left_wrist_rgb", "right_wrist_rgb"])
            for item in parts[1::2]:
                self.assertTrue(item["image_url"].startswith("data:image/jpeg;base64,"))
            if req["previous"]:
                self.assertIn("previous_head_rgb", labels)
                self.assertEqual(req["previous"]["feedback_observation_id"], req["observation_id"])
            if req["step"] == "confirm_grip":
                self.assertIn("before_trial", labels)
            if req["step"] == "drive_destination" and req["state"]["odom"][0] == 0:
                result["action"]["amount"] = .35
            if req["step"] == "above_return_slot" and req["previous"]["step"] != req["step"]:
                result["action"] = dict(cmd="observe")
            return response(result)
        with patch.object(GPTPlanner, "_post", side_effect=post), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            log = Path(tmp)/"run.jsonl"
            self.assertEqual(main(["--color", "blue", "--target-ml", "40", "--gpt", "--log", str(log)]), 0)
            self.assertTrue(json.loads(log.read_text())["reset"]["success"])
        self.assertEqual(len({r["request_id"] for r in requests}), len(requests))
        self.assertEqual(len({r["observation_id"] for r in requests}), len(requests))
        drive = [r for r in requests if r["step"] == "drive_destination"]
        self.assertEqual([r["state"]["odom"][0] for r in drive], [0., .35])
        self.assertAlmostEqual(drive[-1]["signed_limit"], .65)
        above = [r for r in requests if r["step"] == "above_return_slot"]
        self.assertEqual(len(above), 2)
        self.assertEqual(above[-1]["previous"]["result"], "observed")
        self.assertEqual(above[0]["state"], above[1]["state"])
        self.assertEqual(requests[-1]["phase"], "reset")
        self.assertEqual(requests[-1]["step"], "verify_return")
        self.assertTrue(requests[-1]["release_verified"])
        self.assertTrue(requests[-1]["retreat_verified"])

    def test_archived_camera_reaches_astra_without_dispatch(self):
        from ..diagnostics.replay_staged import recorded
        folder = Path(__file__).parents[1]/"data/experiments/20261214-174849-blue"
        if not (folder/"localization.json").is_file():
            self.skipTest("Local X1 preflight missing")
        obs = recorded(folder/"preflight")
        ref = json.loads((folder/"localization.json").read_text())
        base = mock_transfer()
        base.site["support_z_m"] = ref["support"]
        base.site["transfer"]["source_edge_m"] = [.45, .22, .45, -.22]
        t = Transfer.astra(base.site, base.settings, "mock-v1")
        actions = []
        runtime = MockRobot(obs.state, frames=obs.frames, on_dispatch=actions.append)
        def stop_after_image(body):
            content = body["input"][0]["content"]
            req = json.loads(content[0]["text"])
            self.assertEqual(req["step"], "approach")
            self.assertEqual(req["bottle"]["color"], "blue")
            self.assertGreater(req["bottle"]["rgbd_samples"], 100)
            self.assertGreater(len(content[2]["image_url"]), 10000)
            self.assertEqual(len(content), 3)
            self.assertNotIn("depth_f32le_m", str(body))
            return response(dict(request_id=req["request_id"], action=dict(cmd="stop")))
        with patch.object(GPTPlanner, "_post", side_effect=stop_after_image) as post:
            result = build_controller(runtime, t).run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "planner_requested_stop")
        post.assert_called_once()
        self.assertFalse(actions)

    def test_missing_key_no_fallback(self):
        with patch.dict(os.environ, OPENAI_API_KEY=""), redirect_stderr(StringIO()), \
                patch.object(GPTPlanner, "_post") as post, self.assertRaises(SystemExit):
            main(["--color", "blue", "--target-ml", "40", "--gpt"])
        post.assert_not_called()

    def test_failure_does_not_dispatch(self):
        for reply in (TimeoutError(), {"status":"incomplete"}, response({"request_id":"stale",
                      "action":{"cmd":"lift", "height":.4}}), response({"action": {"cmd":"finish"}})):
            with self.subTest(reply=reply):
                calls = []
                runtime = MockRobot(on_dispatch=calls.append)
                transfer = mock_transfer(model=AstraProvider())
                with patch.object(GPTPlanner, "_post", side_effect=[reply]) as post:
                    result = build_controller(runtime, transfer).run(TASK, initial_volume_ml=0)
                self.assertFalse(result.success)
                post.assert_called_once()
                self.assertEqual(calls, [])
                self.assertEqual(runtime.phase, "stopped")

    def test_stale_reset_release_is_not_executed(self):
        requests, actions = [], []
        def post(body):
            req, result = read(body)
            requests.append(req)
            if req["phase"] == "reset" and req["step"] == "release":
                result["request_id"] = requests[-2]["request_id"]
            return response(result)
        runtime = MockRobot(on_dispatch=actions.append)
        t = mock_transfer(model=AstraProvider())
        with patch.object(GPTPlanner, "_post", side_effect=post):
            result = build_controller(runtime, t).run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "stale_model_reply")
        self.assertEqual(runtime.phase, "stopped")
        self.assertEqual(requests[-1]["step"], "release")
        self.assertNotIn(requests[-1]["request_id"], {a.request_id for a in actions})

    def test_changed_image_and_feedback_on_next_turn(self):
        requests = []
        class Camera(MockRobot):
            def _observe(self, *args, **kwargs):
                obs = super()._observe(*args, **kwargs)
                frame = obs.frames["head_rgb"]
                updated = replace(frame, data=bytes([obs.capture_seq*10])*len(frame.data))
                return replace(obs, frames={**obs.frames, "head_rgb":updated})
        def post(body):
            req, result = read(body)
            requests.append(body["input"][0]["content"])
            if len(requests) == 2:
                self.assertAlmostEqual(req["state"]["lift_m"], .40)
                result["action"] = {"cmd":"stop"}
            return response(result)
        with patch.object(GPTPlanner, "_post", side_effect=post):
            result = build_controller(Camera(), mock_transfer(model=AstraProvider())).run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "planner_requested_stop")
        self.assertNotEqual(requests[0][2], requests[1][2])
        self.assertEqual(requests[0][2], requests[1][-1])
