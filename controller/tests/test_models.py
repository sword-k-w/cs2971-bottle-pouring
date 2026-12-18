"""No model account, robot, or external service needed."""

import json
import socket
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from controller.adapters.mock import build_mock_controller
from controller.examples import grasp_model_example
from controller.examples.model_check import ARENA, RECALL, SCENE, check
from controller.examples.model_example import main as run_example
from controller.interfaces import ModelProvider, RobotSession
from controller.models import (
    CodexProvider,
    InvalidModelOutput,
    MockProvider,
    ModelConnectionError,
    ModelError,
    ModelSessionError,
    ModelTimeout,
    model_session,
)
from controller.state_machine import TaskState
from controller.types import GraspResult, Task

if TYPE_CHECKING:
    from websockets.sync.server import ServerConnection

SCHEMA = {
    "type": "object", "properties": {"label": {"type": "string"}},
    "required": ["label"], "additionalProperties": False,
}
HAS_SCHEMA = find_spec("jsonschema") is not None


class MockModelTests(unittest.TestCase):
    @unittest.skipUnless(HAS_SCHEMA, "install controller/models/requirements.txt")
    def test_grasp_example_passes_previous_feedback_and_current_request(self) -> None:
        provider = MockProvider([{"request_id": "demo-1", "cmd": "observe"},
                                 {"request_id": "demo-2", "cmd": "sense"}])
        with redirect_stdout(StringIO()) as output:
            grasp_model_example.run_demo(provider)
        first, second = provider.requests
        self.assertEqual(first.session_id, second.session_id)
        self.assertEqual(first.images, (ARENA,))
        self.assertEqual(second.output_schema, grasp_model_example.ACTION_SCHEMA)
        previous, final = [json.loads(line) for line in output.getvalue().splitlines()]
        current = json.loads(second.prompt.split("\n", 1)[1])
        self.assertEqual(current["request_id"], "demo-2")
        self.assertEqual(current["previous"], previous)
        self.assertFalse(previous["executed"])
        self.assertFalse(final["executed"])
        self.assertNotEqual(previous["command"]["tag"], final["command"]["tag"])
        with self.assertRaises(ModelSessionError):
            provider.request(second.session_id, "closed")

    @unittest.skipUnless(HAS_SCHEMA, "install controller/models/requirements.txt")
    def test_invalid_grasp_reply_does_not_emit_another_command(self) -> None:
        for fault, reason in (("timeout", "ModelTimeout"), ("invalid", "InvalidModelOutput"),
                              ("stale", "stale_request_id")):
            with self.subTest(fault=fault), redirect_stdout(StringIO()) as out, \
                    redirect_stderr(StringIO()) as err:
                self.assertEqual(grasp_model_example.main(["--mock-fault", fault]), 1)
                self.assertIn(reason, err.getvalue())
                self.assertEqual(json.loads(out.getvalue())["command"]["request_id"], "demo-1")

    def test_module_timeout_reaches_supervisor_without_retry(self) -> None:
        class GraspModule:
            def __init__(self, provider: ModelProvider) -> None:
                self.provider = provider

            def run(self, task: Task, robot: RobotSession) -> GraspResult:
                with model_session(self.provider) as sid:
                    self.provider.request(sid, f"Check visibility of the {task.color} bottle")
                raise AssertionError("Expected a timeout")

        provider = MockProvider([ModelTimeout("model_timeout")])
        controller = build_mock_controller([])
        controller.grasp_factory = lambda devices: GraspModule(provider)
        with patch.object(controller.robot, "stop") as stop, patch.object(controller.pour, "run") as pour:
            result = controller.run(Task("blue", 40), initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.GRASPING)
        self.assertEqual(result.error, "model_timeout")
        self.assertEqual(len(provider.requests), 1)
        self.assertNotEqual(provider.requests[0].session_id, result.session_id)
        stop.assert_called_once()
        pour.assert_not_called()

    def test_dynamic_reply_uses_current_request_and_validates_output(self) -> None:
        model = MockProvider([{"first": True}, lambda req: {"echo": req.prompt}, lambda req: {"bad": float("nan")}])
        with model_session(model) as sid:
            self.assertEqual(model.request(sid, "one"), {"first": True})
            self.assertEqual(model.request(sid, "two"), {"echo": "two"})
            with self.assertRaises(InvalidModelOutput):
                model.request(sid, "three")

    def test_context_detaches_and_resumes_with_same_id(self) -> None:
        model = MockProvider([{"label": "blue"}, '{"label":"red"}'])
        with model_session(model) as sid:
            self.assertEqual(model.request(sid, "first"), {"label": "blue"})
            with self.assertRaises(ModelSessionError):
                model.resume_session(sid)
        with self.assertRaises(ModelSessionError):
            model.request(sid, "closed")
        with model_session(model, sid) as resumed:
            self.assertEqual(resumed, sid)
            self.assertEqual(model.request(resumed, "second")["label"], "red")
            with self.assertRaises(ModelError):
                model.request(sid, "no more samples")
        with self.assertRaises(ModelSessionError):
            model.resume_session("unknown")

    def test_invalid_input_does_not_consume_response(self) -> None:
        model = MockProvider([{}])
        with model_session(model) as sid, TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                model.request(sid, " ")
            with self.assertRaises(FileNotFoundError):
                model.request(sid, "inspect", [Path(tmp) / "absent.jpg"])
            for limit in (0, -1, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    model.request(sid, "inspect", timeout_s=limit)
            self.assertEqual(model.request(sid, "valid"), {})
        self.assertEqual([r.prompt for r in model.requests], ["valid"])

    def test_invalid_output_and_disconnect(self) -> None:
        replies = ["[]", "not json", '{"a":1,"a":2}', '{"v":NaN}', '{"v":1e999}']
        model = MockProvider([*replies, ModelConnectionError("lost")])
        with model_session(model) as sid:
            for reply in replies:
                with self.subTest(reply=reply), self.assertRaises(InvalidModelOutput):
                    model.request(sid, "inspect")
            with self.assertRaises(ModelConnectionError):
                model.request(sid, "inspect")
            with self.assertRaises(ModelSessionError):
                model.request(sid, "inspect")

    @unittest.skipUnless(HAS_SCHEMA, "install controller/models/requirements.txt")
    def test_scene_check_requires_recall_and_only_sends_image_once(self) -> None:
        scene = {"bottle_count": 4, "colors_left_to_right": ["green", "blue", "yellow", "red"],
                 "front_tray_object": "graduated cylinder"}
        for code in ("ab12cd34ef56", "incorrect"):
            provider = MockProvider([scene, {"code": code, "leftmost_color": "green"}])
            with self.subTest(code=code), redirect_stdout(StringIO()), \
                    patch("controller.examples.model_check.secrets.token_hex", return_value="ab12cd34ef56"):
                self.assertEqual(check(provider), code == "ab12cd34ef56")
                first, second = provider.requests
                self.assertEqual(first.session_id, second.session_id)
                self.assertEqual(first.images, (ARENA,))
                self.assertEqual(second.images, ())
                self.assertEqual(first.output_schema, SCENE)
                self.assertEqual(second.output_schema, RECALL)
                self.assertIn("ab12cd34ef56", first.prompt)
                self.assertNotIn("ab12cd34ef56", second.prompt)

    @unittest.skipUnless(HAS_SCHEMA, "install controller/models/requirements.txt")
    def test_local_schema_validation(self) -> None:
        model = MockProvider([{}, {"label": 1}, {"label": "blue", "extra": 0}, {"label": "blue"}])
        with model_session(model) as sid:
            with self.assertRaises(ValueError):
                model.request(sid, "inspect", output_schema={"type": "typo"})
            for _ in range(3):
                with self.assertRaises(InvalidModelOutput):
                    model.request(sid, "inspect", output_schema=SCHEMA)
            self.assertEqual(model.request(sid, "inspect", output_schema=SCHEMA), {"label": "blue"})


@unittest.skipUnless(find_spec("websockets") is not None and HAS_SCHEMA,
                     "install controller/models/requirements.txt")
class CodexProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        from websockets.sync.server import serve

        self.messages: list[dict[str, Any]] = []
        self.interrupted = Event()
        server = serve(self.respond, "127.0.0.1", 0)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.model = CodexProvider(f"ws://127.0.0.1:{server.socket.getsockname()[1]}", model="test")

    def respond(self, socket: "ServerConnection") -> None:
        for raw in socket:
            msg = json.loads(raw)
            self.messages.append(msg)
            method = msg["method"]
            if method == "initialized":
                continue
            if method == "turn/interrupt":
                self.interrupted.set()
                return
            if method == "initialize":
                socket.send(json.dumps({"id": msg["id"], "result": {}}))
                continue
            if method in ("thread/start", "thread/resume"):
                socket.send(json.dumps({"id": msg["id"], "result": {"thread": {"id": "abc"}}}))
                continue
            if method != "turn/start":
                return
            prompt = msg["params"]["input"][0]["text"]
            if prompt == "disconnect":
                return
            if prompt == "reject":
                socket.send(json.dumps({"id": msg["id"], "error": {"code": -1, "message": "busy"}}))
                continue
            tid = str(msg["id"])
            reply = {"id": msg["id"], "result": {"turn": {"id": tid}}}
            if prompt != "early":
                socket.send(json.dumps(reply))
            if prompt == "timeout":
                continue
            text = '{"label":"blue"}'
            if "summary" in msg["params"].get("outputSchema", {}).get("properties", {}):
                text = '{"summary":"blue bottle"}'
            elif prompt == "bad":
                text = "{}"
            for sid, turn, phase, response_text in [
                ("abc", tid, "final_answer", text),
                ("abc", tid, "commentary", "ignore"),
                ("other", tid, "final_answer", "wrong thread"),
                ("abc", "old", "final_answer", "wrong turn"),
            ]:
                socket.send(json.dumps({"method": "item/completed", "params": {
                    "threadId": sid, "turnId": turn,
                    "item": {"type": "agentMessage", "phase": phase, "text": response_text},
                }}))
            for turn in ("old", tid):
                status = "failed" if prompt == "failed" or turn == "old" else "completed"
                socket.send(json.dumps({"method": "turn/completed", "params": {
                    "threadId": "abc", "turn": {"id": turn, "status": status},
                }}))
            if prompt == "early":
                socket.send(json.dumps(reply))

    def test_handshake_multiturn_schema_images_and_resume(self) -> None:
        image = Path(__file__).resolve().parents[2] / "arena/arena.jpg"
        with model_session(self.model) as sid:
            self.assertEqual(self.model.request(sid, "inspect", [image], SCHEMA), {"label": "blue"})
            self.assertEqual(self.model.request(sid, "early"), {"label": "blue"})
        with model_session(self.model, sid) as resumed:
            self.assertEqual(self.model.request(resumed, "next"), {"label": "blue"})
        self.assertEqual([msg["method"] for msg in self.messages], [
            "initialize", "initialized", "thread/start", "turn/start", "turn/start",
            "initialize", "initialized", "thread/resume", "turn/start",
        ])
        self.assertNotIn("id", self.messages[1])
        self.assertNotIn("ephemeral", self.messages[2]["params"])
        self.assertEqual(self.messages[2]["params"]["sandbox"], "read-only")
        self.assertEqual(self.messages[2]["params"]["model"], "test")
        params = self.messages[3]["params"]
        self.assertEqual(params["threadId"], sid)
        self.assertEqual(params["outputSchema"], SCHEMA)
        self.assertEqual(params["input"][1], {"type": "localImage", "path": str(image)})
        self.assertNotIn("outputSchema", self.messages[4]["params"])
        self.assertEqual(self.messages[7]["params"]["threadId"], sid)

    def test_ephemeral_session_is_explicit_and_cannot_resume(self) -> None:
        model = CodexProvider(self.model.endpoint, ephemeral=True)
        with model_session(model) as sid:
            self.assertTrue(self.messages[2]["params"]["ephemeral"])
            self.assertEqual(model.request(sid, "inspect"), {"label": "blue"})
        with self.assertRaises(ModelSessionError):
            model.resume_session(sid)
        self.assertNotIn("thread/resume", [m["method"] for m in self.messages])

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "Unix socket support required")
    def test_attach_example_to_unix_socket(self) -> None:
        from websockets.sync.server import unix_serve

        with TemporaryDirectory() as tmp:
            endpoint = Path(tmp) / "model.sock"
            with unix_serve(self.respond, str(endpoint)) as server:
                worker = Thread(target=server.serve_forever, daemon=True)
                worker.start()
                with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as err:
                    code = run_example(["--endpoint", f"unix://{endpoint}", "--schema"])
                self.assertEqual(code, 0, err.getvalue())
                self.assertEqual(json.loads(output.getvalue()), {"summary": "blue bottle"})
                self.assertIn("session_id=abc", err.getvalue())
            worker.join(2)

    def test_mismatched_thread_cannot_be_resumed(self) -> None:
        with self.assertRaises(ModelSessionError):
            self.model.resume_session("other")
        self.assertEqual(self.messages[-1]["method"], "thread/resume")

    def test_timeout_interrupts_once_and_detaches(self) -> None:
        with model_session(self.model) as sid:
            with self.assertRaises(ModelTimeout):
                self.model.request(sid, "timeout", timeout_s=0.25)
            self.assertTrue(self.interrupted.wait(2))
            self.assertEqual(self.messages[-1]["params"], {"threadId": sid, "turnId": "3"})
            with self.assertRaises(ModelSessionError):
                self.model.request(sid, "stale")
        self.assertEqual(sum(m["method"] == "turn/start" for m in self.messages), 1)

    def test_failures_do_not_return_decisions(self) -> None:
        for prompt, error in (("disconnect", ModelConnectionError), ("bad", InvalidModelOutput),
                              ("failed", ModelError), ("reject", ModelError)):
            with self.subTest(prompt=prompt), model_session(self.model) as sid, self.assertRaises(error):
                self.model.request(sid, prompt, output_schema=SCHEMA, timeout_s=2)
