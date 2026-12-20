"""Python/API integration tests. Use synthetic input and no network or robot."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from execution.supervisor import Supervisor
from execution.transfer import verify_handoff, validate_transfer, verify_placement
from navigation.station_motion import Blocked
from planners.gpt_api import GPTPlanner
from tasks.gpt_control import GraspController, ReturnController, PythonSession, Task, monitored, run_gpt
from tasks.run import main, settings


class ApiTests(unittest.TestCase):
    @patch.dict(os.environ, OPENAI_API_KEY="test", X1_OPENAI_PROXY_PORT="")
    @patch("planners.gpt_api.HTTPSConnection")
    def test_optional_local_proxy_is_only_used_for_openai(self, connect):
        conn = connect.return_value
        conn.getresponse.return_value.status = 200
        with patch("planners.gpt_api.json.load", return_value={}):
            planner = GPTPlanner(timeout=7)
            planner._post({})
            connect.assert_called_once_with("api.openai.com", timeout=7)
            conn.set_tunnel.assert_not_called()
            os.environ["X1_OPENAI_PROXY_PORT"] = "7877"
            planner._post({})
            connect.assert_called_with("127.0.0.1", 7877, timeout=7)
            conn.set_tunnel.assert_called_once_with("api.openai.com", 443)
            self.assertEqual(conn.request.call_args.args[:2], ("POST", "/v1/responses"))
            self.assertEqual(conn.close.call_count, 2)
            for invalid in ("0", "65536", "remote:8080"):
                os.environ["X1_OPENAI_PROXY_PORT"] = invalid
                with self.assertRaisesRegex(ValueError, "X1_OPENAI_PROXY_PORT"):
                    planner._post({})
            self.assertEqual(connect.call_count, 2)

    def test_preflight_does_not_enable_gpt(self):
        for args in (["--live", "host:1", "--gpt"], ["--geometry", "unused", "--gpt"],
                     ["--live", "host:1", "--return-after-hold"]):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main(args)

    @patch.dict(os.environ, OPENAI_API_KEY="test_secret", OPENAI_MODEL="test")
    def test_request_redaction_and_refusals(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"head_rgb.jpg"
            path.write_bytes(b"synthetic")
            context = dict(files={"head_rgb.jpg": str(path)}, task={"prompt_file": "private.md"},
                           robot_status={"device_sn": "private_serial"})
            planner = GPTPlanner()
            req = dict(request_id="one", tag="turn1", allowed=["observe"])
            def reply(action, request_id="one"):
                value = json.dumps(dict(action=action, request_id=request_id))
                return dict(status="completed", output=[dict(type="message",
                            content=[dict(type="output_text", text=value)])])
            planner._post = Mock(return_value=reply(dict(cmd="observe")))
            a = planner.propose(req, context, "task")
            self.assertEqual(a, dict(request_id="one", tag="turn1", cmd="observe"))
            body = planner._post.call_args.args[0]
            self.assertFalse(body["store"])
            for secret in (root, "test_secret", "private_serial", "private.md"):
                self.assertNotIn(secret, json.dumps(body))
            for bad in (reply(dict(cmd="observe"), "old"), reply(dict(cmd="unhold")),
                        reply(dict(cmd="observe", tag="x")), {"status":"incomplete"}):
                planner._post.return_value = bad
                with self.assertRaises((ValueError, RuntimeError)):
                    planner.propose(req, context, "task")

    def test_discard_late_reply(self):
        with self.assertRaises(TimeoutError):
            monitored(lambda: time.sleep(.05), lambda: None, .005)

    @patch.dict(os.environ, OPENAI_API_KEY="test_secret", OPENAI_MODEL="test")
    def test_cli_replay_no_stdin(self):
        import cv2
        with TemporaryDirectory() as root:
            path = Path(root)
            cv2.imwrite(str(path/"head_rgb.jpg"), np.zeros((32,32,3), np.uint8))
            cv2.imwrite(str(path/"head_depth.png"), np.ones((32,32), np.uint16))
            (path/"body_state.json").write_text(json.dumps(dict(lift_m=.4, head_pitch_yaw_rad=[0,0],
                grip_left_rad=.2, grip_right_rad=.3, q_left=[0]*6, q_right=[0]*6)))
            def post(body):
                req = json.loads(body["input"][0]["content"][0]["text"])
                text = json.dumps(dict(request_id=req["request_id"], action=dict(cmd="observe")))
                return dict(status="completed", output=[dict(type="message",
                       content=[dict(type="output_text", text=text)])])
            with patch.object(GPTPlanner, "_post", side_effect=post), patch("sys.stdout",io.StringIO()):
                self.assertEqual(main(["--observation", root, "--table-z", ".75", "--gpt",
                                       "--output", str(path/"out")]), 0)
            result = json.loads((path/"out/turn-0000/result.json").read_text())
            self.assertFalse(result["executed"])


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.task = Task("blue", 40)
        self.base, prompt = settings(target="blue")
        self.site = dict(table_z_m=.75, support_z_m=.76, margin_m=.01,
            verified_bounds_m=[-1,-1,0,3,3,2], transfer=dict(
                cylinder_odom_m=[1.6,0,.95,.02], source_edge_m=[.4,.2,.4,-.2],
                destination_edge_m=[1.4,.2,1.4,-.2], source_size_m=[.4,.4],
                position_tol_m=.01, heading_tol_deg=2., measurement_basis="synthetic"))
        validate_transfer(self.site)
        self.body = dict(q_left=[0.]*6, q_right=[0.]*6, grip_right_rad=.4, lift_m=.4)
        g = self.guard = Supervisor(Mock(), Mock(), self.site, Mock())
        g.current = Mock(return_value=self.body)
        g.stop = Mock(side_effect=lambda: setattr(g,"stopped",True))
        g.points = np.array([[1.62,0,.95],[1.58,0,.95],[1.6,.02,.95],
                             [.58,0,.76],[.62,0,.76],[.60,.02,.76],
                             [.58,.6,.75],[.62,.6,.75],[.60,.62,.75]])
        self.pose = [0.,0.,0.]
        self.pos = np.array([.6,0.,.8])
        for name in ("execution.transfer.pinch_pose", "navigation.station_motion.pinch_pose"):
            patcher = patch(name,side_effect=lambda *args:(self.pos,Rotation.identity()))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.backend = Mock(base=self.base, supervisor=g)
        self.backend.capture.side_effect = self.capture
        self.backend.apply.side_effect = self.apply
        self.planner = Mock(model="test", timeout=3)
        self.robot = PythonSession(self.backend,self.out,prompt,self.planner)
        self.payload = dict(arm="right", height=.12, radius=.03, offset=.04, trial_verified=True,
                            axis_local=[0.,0.,1.], grip=.4)

    def capture(self, folder):
        staged = self.guard.support == self.site["table_z_m"]
        return dict(self.base, observation_id=folder.name, body=self.body, stage="agent",
                    scene=dict(odom=self.pose, obstacles_xyr_top_m=[], holding=self.guard.holding),
                    bottle=dict(center_xy_m=[.6, .6 if staged else 0.], height_m=.12,
                                support_z_m=self.guard.support)), None

    def apply(self, c, a):
        g = self.guard
        if a["cmd"] == "close":
            g.payload = dict(self.payload, trial_verified=False)
        if a["cmd"] == "confirm_grip":
            g.payload["trial_verified"] = True
        if a["cmd"] == "pose":
            self.pos = np.array(a["xyz"])
            if self.pos[2] == .9:
                self.pose = [1.,0.,0.]
            elif self.pos[2] == .8:
                self.pose = [0.,0.,0.]
        if a["cmd"] == "open":
            g.payload = None
            g.support = g.placement_z
        if a["cmd"] == "hold":
            g.holding = g.stopped = True
        return dict(status="feedback_verified", feedback={})

    def script(self,*commands):
        stream = iter(commands)
        def respond(req,*args):
            return dict(next(stream), request_id=req["request_id"], tag=req["tag"])
        self.planner.propose.side_effect = respond

    def test_cycle_and_identity(self):
        def pose(xyz, **fields):
            return dict(cmd="pose", arm="right", xyz=xyz, pitch=0, yaw=0, obstacles=[], **fields)
        close = dict(cmd="close",arm="right")
        stable = dict(cmd="confirm_grip",stable=True)
        release = dict(cmd="open",arm="right",rad=1.,supported=True)
        self.script(close,stable,pose([.6,.6,.79],set_down=True),release,close,stable,
                    pose([.6,.1,.9]),dict(cmd="hold"))
        result = GraspController().run(self.task,self.robot)
        self.assertTrue(result.success,result.error)
        self.assertEqual(result.ready.robot.mode,"mock")
        self.assertEqual(result.ready.robot.observation_id,"turn-0008")
        self.assertAlmostEqual(result.ready.bottle.mouth_xyz_m[2],.98)
        ctl = ReturnController()
        self.assertFalse(ctl.run(self.task,self.robot,replace(result.ready)).success)
        self.assertTrue(self.guard.holding)
        self.script(pose([.6,0.,.8]),pose([.6,0.,.8],set_down=True),release,pose([.6,0.,1.]),dict(cmd="finish"))
        result2 = ctl.run(self.task,self.robot,result.ready)
        self.assertTrue(result2.success,result2.error)
        self.assertTrue(self.guard.returning)
        self.assertEqual(self.guard.placement_z,.76)
        self.assertFalse(ctl.run(self.task,self.robot,result.ready).success)

    def test_failure_no_retry(self):
        self.planner.propose.side_effect = TimeoutError("no reply")
        result = GraspController().run(self.task,self.robot)
        self.assertFalse(result.success)
        self.guard.stop.assert_called_once()
        self.backend.apply.assert_not_called()
        self.assertEqual(self.planner.propose.call_count,1)

    def test_duplicate_confirmation_cannot_replace_regrasp(self):
        stable = dict(cmd="confirm_grip", stable=True)
        self.script(dict(cmd="close", arm="right"), stable, stable,
                    dict(cmd="pose", arm="right", xyz=[.6,.1,.9], pitch=0, yaw=0, obstacles=[]),
                    dict(cmd="hold"))
        result = GraspController().run(self.task, self.robot)
        self.assertFalse(result.success)
        self.assertEqual(self.robot.grasps, 1)
        self.assertFalse(self.guard.holding)
        self.assertEqual(self.backend.apply.call_count, 2)

    def test_unknown_release_monitored_even_if_stop_and_first_read_fail(self):
        args = SimpleNamespace(live="mock:1", execute=True, site="mock", target_ml=40)
        def launch(args, base, prompt, *, run_session):
            return run_session(self.backend, self.out, prompt)
        def workflow(task, robot):
            self.guard.payload = self.payload
            self.guard.release_goal = 1.
            raise TimeoutError("opening")
        self.guard.stop.side_effect = RuntimeError("stop not confirmed")
        self.guard.read = Mock(side_effect=[TimeoutError("missing"), self.body])
        with patch("execution.live.launch", side_effect=launch), \
                patch("execution.live.site_config", return_value=self.site), \
                patch("planners.gpt_api.GPTPlanner", return_value=self.planner), \
                patch("tasks.gpt_control.time.sleep", side_effect=[None, KeyboardInterrupt]), \
                patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()), \
                self.assertRaises(KeyboardInterrupt):
            run_gpt(args, self.base, "test", workflow=workflow)
        self.assertEqual(self.guard.read.call_count, 2)
        self.assertIs(self.guard.payload, self.payload)
        self.backend.apply.assert_not_called()
        self.planner.propose.assert_not_called()

    def test_regrasp_requires_release_and_localization_at_staging_point(self):
        self.robot.phase = "grasp"
        self.robot.grasps = 1
        self.robot.slot = [.6, 0., .76]
        context, _ = self.capture(self.out)
        for staging in (None, [.6, .6, .75]):
            self.robot.staging_slot = staging
            with self.subTest(staging=staging), self.assertRaises(Blocked):
                self.robot.apply(context, dict(cmd="close", arm="right"))
        self.backend.apply.assert_not_called()

    def test_reject_forged_release_and_unknown_rim(self):
        self.guard.payload = self.payload
        self.robot.phase = "grasp"
        self.robot.grasps = 1
        c,_ = self.capture(self.out)
        with self.assertRaises(Blocked):
            self.robot.apply(c,dict(cmd="open",arm="right",supported=True))
        self.backend.apply.assert_not_called()
        with self.assertRaises(Blocked):
            verify_placement(self.guard,c,[.6,0],True,[.45,0,.76])
        self.pose = [1.,0.,0.]
        self.pos = np.array([.6,.1,.9])
        self.guard.points = np.array([[0.,0.,.5]])
        with self.assertRaisesRegex(Blocked,"rim"):
            verify_handoff(self.guard,self.capture(self.out)[0])

    def test_stopped_session(self):
        self.robot.stop()
        self.assertFalse(GraspController().run(self.task,self.robot).success)
        self.planner.propose.assert_not_called()

    def test_held_rim_dropout_recovers_without_replaying_hold(self):
        self.guard.payload = self.payload
        self.guard.holding = self.guard.stopped = True
        self.robot.task = self.task
        self.robot.slot = [.6, 0., .76]
        self.pose, self.pos = [1.,0.,0.], np.array([.6,.1,.9])
        original = self.guard.points
        def capture(folder):
            self.guard.points = original[3:] if folder.name == "turn-0000" else original
            return self.capture(folder)
        self.backend.capture.side_effect = capture
        result = self.robot.handoff()
        self.assertTrue(result.success)
        self.assertEqual(result.ready.robot.observation_id, "turn-0001")
        self.backend.apply.assert_not_called()
        self.planner.propose.assert_not_called()
        self.backend.capture.reset_mock()
        self.backend.capture.side_effect = self.capture
        self.guard.points = original[3:]
        with self.assertRaisesRegex(Blocked, "rim"):
            self.robot.verify_held_frame()
        self.assertEqual(self.backend.capture.call_count, 3)
        self.backend.capture.reset_mock()
        self.pos[2] += .04
        with self.assertRaisesRegex(Blocked, "geometry"):
            self.robot.verify_held_frame()
        self.assertEqual(self.backend.capture.call_count, 1)
        self.backend.apply.assert_not_called()
