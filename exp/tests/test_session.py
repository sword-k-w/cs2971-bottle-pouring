import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from planners.codex import action, pose_context, pose_plan
from tasks.run import main, settings
from tasks.session import Replay, Supervised, new_run, serve

SOURCE = Path(__file__).resolve().parents[1]/"data/green-real-20261208"
POSE = dict(cmd="pose", tag="near", arm="left", xyz=[.7, .1, .9], pitch=35, yaw=-45,
            obstacles=[[.6, .2, .04, .9]], request_id="one")


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.context = dict(arm="auto", scene={"obstacles_xyr_top_m": [[.7, .2, .04, .9]]},
                            stage="agent", frame="chassis_base_link")
        self.req = dict(request_id="one", context=self.context)

    def test_run_directory_collision(self):
        with patch("tasks.session.EXPERIMENTS", self.out), patch("tasks.session.datetime") as clock:
            clock.now.return_value.strftime.return_value = "20261213-153000"
            first = new_run("red")
            (first/"task.md").write_text("original")
            second = new_run("red")
            self.assertEqual(first.name, "20261213-153000-red")
            self.assertEqual(second.name, "20261213-153000-red-01")
            self.assertEqual((first/"task.md").read_text(), "original")

    def test_live_observation_folder(self):
        import numpy as np
        from grasp.real_grasp_controller import X1RealGraspController
        controller = Mock()
        controller.run_dir = self.out/"separate"
        controller.mapper.project_base_to_rgb.return_value = np.array([[0, 0]])
        controller.read_live_joints_and_body.return_value = dict(
            lift_m=.4, head_pitch_yaw_rad=[0, 0], q_left=[0]*6, q_right=[0]*6,
            grip_left_rad=.3, grip_right_rad=.5)
        image = np.zeros((80, 100, 3), np.uint8)
        depth = np.full((20, 25), 842, np.uint16)
        turn = self.out/"turn-0000"
        with patch("grasp.real_grasp_controller.rpc_retry"), patch(
                "grasp.real_grasp_controller.decode_image", side_effect=[image, depth, image, image]):
            X1RealGraspController.capture_step_observation(controller, "observation", output_root=turn)
        self.assertFalse(controller.run_dir.exists())
        self.assertEqual({p.name for p in (turn/"observation").iterdir()},
                         {"head_rgb.jpg", "head_depth.png", "left_wrist.jpg", "right_wrist.jpg",
                          "head_overlay.jpg", "left_wrist_guide.jpg", "body_state.json"})

    def test_dynamic_pose(self):
        a = action(POSE, self.req, set())
        self.assertEqual(pose_plan(a, self.context)["zyx_deg"], [-45, 35, 0])
        ctx = pose_context(self.context, a)
        self.assertEqual(len(ctx["scene"]["obstacles_xyr_top_m"]), 2)
        self.assertEqual(len(self.context["scene"]["obstacles_xyr_top_m"]), 1)
        for change in (dict(xyz=[1, 2]), dict(request_id="old"), dict(obstacles=None),
                       dict(tag="../bad"), dict(pitch=float("nan")), dict(table=0), dict(cmd="enable")):
            with self.assertRaises(ValueError):
                action(dict(POSE, **change), self.req, set())
        with self.assertRaises(ValueError):
            action(POSE, self.req, {"near"})

    def test_no_provider_switch(self):
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            main(["--observation", "unused", "--planner", "gemini"])
        config = self.out/"bad.yaml"
        config.write_text("planner: {type: gpt, mode: api}")
        with self.assertRaises(ValueError):
            settings(config)

    @patch("tasks.session.secrets.token_hex", side_effect=["one", "two"])
    def test_feedback_and_stale_command(self, token):
        backend = Mock(mode="replay")
        backend.capture.side_effect = [(self.context, None), (self.context, None), None]
        backend.apply.return_value = {"status": "rejected", "reason": "obstacle"}
        lines = [POSE, POSE, dict(cmd="observe", tag="refresh", request_id="two")]
        output = io.StringIO()
        serve(backend, self.out, "test", io.StringIO("\n".join(map(json.dumps, lines))), output)
        self.assertEqual(backend.apply.call_count, 2)
        req = json.loads((self.out/"turn-0001/request.json").read_text())
        self.assertEqual(req["previous"]["result"]["reason"], "obstacle")
        self.assertEqual(req["provider"], "gpt")
        events = [json.loads(line)["event"] for line in output.getvalue().splitlines()]
        self.assertIn("invalid", events)
        self.assertEqual(events[-1], "end_of_replay")

    def test_disconnect_and_failure_stop(self):
        for index, fail in enumerate([False, True]):
            out = self.out/str(index)
            out.mkdir()
            backend = Mock(mode="live")
            backend.capture.return_value = self.context, None
            if fail:
                backend.capture.side_effect = RuntimeError("fault")
                with self.assertRaises(RuntimeError):
                    serve(backend, out, "", io.StringIO(), io.StringIO())
            else:
                serve(backend, out, "", io.StringIO(), io.StringIO())
            backend.supervisor.stop.assert_called_once()
            backend.apply.assert_not_called()

    @patch("tasks.session.move_segment")
    @patch("tasks.session.check_real", return_value={"passed": True})
    def test_live_dispatch(self, check, move):
        ctrl, supervisor = Mock(), Mock()
        live = Supervised(ctrl, supervisor, self.context)
        a = action(POSE, self.req, set())
        self.assertEqual(live.apply(self.context, a)["status"], "rejected")
        move.assert_not_called()
        supervisor.approve_action.return_value = supervisor.verify_action.return_value = True
        live.apply(self.context, a)
        self.assertEqual(move.call_args.args[2]["xyz_m"], POSE["xyz"])
        self.assertEqual(len(move.call_args.args[1]["scene"]["obstacles_xyr_top_m"]), 2)
        live.apply(self.context, dict(cmd="close", arm="left"))
        supervisor.execute_auxiliary.assert_called_once_with(self.context, dict(cmd="close", arm="left"))
        supervisor.require_stationary.side_effect = RuntimeError("Chassis moving")
        with self.assertRaises(RuntimeError):
            live.apply(self.context, a)
        move.assert_called_once()

    def test_replan_needs_verification_and_clears_cached_scene(self):
        supervisor = Mock()
        live = Supervised(Mock(), supervisor, self.context)
        supervisor.approve_action.return_value = True
        supervisor.execute_auxiliary.return_value = dict(measured=.71, replan_reason="opening")
        command = dict(cmd="open", arm="left", rad=1.)
        supervisor.verify_action.return_value = False
        with self.assertRaisesRegex(RuntimeError, "feedback not verified"):
            live.apply(self.context, command)
        supervisor.verify_action.return_value = True
        result = live.apply(self.context, command)
        self.assertEqual(result["status"], "replan_required")
        self.assertEqual(result["feedback"]["measured"], .71)
        supervisor.stop.assert_called_once()
        supervisor.invalidate_survey.assert_called_once()
        self.assertIsNone(supervisor.bottle)

    @unittest.skipUnless((SOURCE/"execution.jsonl").exists(), "local robot replay missing")
    @patch("tasks.session.secrets.token_hex", side_effect=["one", "two"])
    def test_historical_pose_and_refresh(self, token):
        with (SOURCE/"execution.jsonl").open() as f:
            a = next(r["command"] for r in map(json.loads, f) if r["event"] == "request"
                     and r["command"].get("tag") == "01_above_green")
        base, prompt = settings()
        backend = Replay([SOURCE/"00_enabled", SOURCE/"01_above_green"], base,
                         {"support_z_m": .764, "table_z_m": .758})
        lines = [dict(a, request_id="one", arm="left"), dict(cmd="finish", tag="end", request_id="two")]
        serve(backend, self.out, prompt, io.StringIO("\n".join(map(json.dumps, lines))), io.StringIO())
        first, second = [json.loads((self.out/f"turn-{i:04d}/request.json").read_text()) for i in range(2)]
        for name, file in first["context"]["files"].items():
            self.assertEqual(Path(file).parent, self.out.resolve()/"turn-0000/observation")
            self.assertEqual(Path(file).read_bytes(), (SOURCE/"00_enabled"/name).read_bytes())
        self.assertNotEqual(first["context"]["observation_id"], second["context"]["observation_id"])
        self.assertEqual(second["previous"]["result"]["status"], "preview_passed")
        self.assertTrue(second["previous"]["result"]["check"]["passed"])
        self.assertFalse(second["previous"]["executed"])
