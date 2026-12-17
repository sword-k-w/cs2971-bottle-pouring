"""Shared samples, task adapters and independent offline entry points."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import unittest

from robot.errors import RobotError
from robot.mock import MockRobot
from robot.trajectory import CartesianPoint, CartesianTrajectory

from controller.adapters.grasp import GraspAdapter
from controller.adapters.stage import StageSession
from controller.examples import robot_grasp, robot_pour, robot_reset
from controller.examples.module_fixtures import TASK, action, prepare_pour, prepare_reset, sample_reader
from controller.examples.pour_example import DemoPour
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.examples.volume_example import DemoReader
from controller.interfaces import RobotSession, TaskSession
from controller.models import MockProvider


class ModuleTests(unittest.TestCase):
    def test_entry_points(self) -> None:
        for run, marker in ((robot_grasp.main, "handoff accepted"), (robot_pour.main, "attempts=2"),
                            (robot_reset.main, "finished")):
            out = StringIO()
            with self.subTest(run=run), redirect_stdout(out):
                run()
                self.assertIn(marker, out.getvalue())

    def test_session_can_only_confirm_runtime_publication(self) -> None:
        g = MockRobot().grasp()
        session = StageSession(g)
        self.assertIsInstance(session, RobotSession)
        self.assertNotIsInstance(session, TaskSession)
        obs = g.get_observation(required=(), timeout_s=1)
        session.publish_observation(obs.observation_id, phase="grasp", handoff_id=None)
        with self.assertRaises(ValueError):
            session.publish_observation("invented", phase="grasp", handoff_id=None)
        self.assertEqual(session.observation_id, obs.observation_id)

    def test_stale_model_reply_never_closes_gripper(self) -> None:
        g = MockRobot().grasp()
        model = MockProvider([{"request_id": "stale", "arm": "left"}])
        result = GraspAdapter(robot_grasp.ExampleGrasp(g, model)).run(TASK, StageSession(g))
        self.assertFalse(result.success)
        self.assertEqual(g.gripper.get_state("left").contact, "NONE")

    def test_one_session_across_modules(self) -> None:
        runtime = MockRobot()
        grasp = runtime.grasp()
        model = MockProvider([{"request_id": "select-1", "arm": "left"}])
        report = GraspAdapter(robot_grasp.ExampleGrasp(grasp, model)).run(TASK, StageSession(grasp))
        ready = report.ready
        assert ready is not None
        view = runtime.handoff(arm=ready.arm, handoff_id=ready.robot.handoff_id,
                               observation_id=ready.robot.observation_id)
        pour = DemoPour().run(TASK, ready, TrajectoryExecutor(view, ready), sample_reader())
        self.assertTrue(pour.success)
        self.assertEqual(pour.attempts, 2)
        reset = runtime.reset()
        self.assertEqual(reset.session_id, grasp.session_id)
        self.assertNotEqual(reset.observation_id, ready.robot.observation_id)
        self.assertTrue(robot_reset.ExampleReset(reset, ready).run(StageSession(reset)).success)
        runtime.finish()
        self.assertEqual(runtime.phase, "finished")

    def test_resume_rereads_before_pouring(self) -> None:
        runtime, pour, ready = prepare_pour()
        previous = TrajectoryExecutor(pour, ready)
        policy = DemoPour()
        failure = policy.run(TASK, ready, previous, DemoReader([{"status": "error"}]))
        self.assertEqual(failure.issue, "reading_unavailable")
        paused = runtime.pause()
        self.assertEqual(paused.handoff_id, ready.robot.handoff_id)
        resumed = runtime.resume()
        with self.assertRaises(RobotError):
            previous.get_state()
        reader = DemoReader([{"status": "ok", "volume_ml": 40}])
        result = policy.resume_from_hold(TASK, ready, TrajectoryExecutor(resumed, ready), reader, failure)
        self.assertTrue(result.success)
        self.assertEqual(result.attempts, 1)

    def test_reset_rejects_wrong_handoff_and_displaced_pose(self) -> None:
        runtime, reset, ready = prepare_reset()
        session = StageSession(reset)
        _, _, other = prepare_reset()
        with self.assertRaises(ValueError):
            robot_reset.ExampleReset(reset, other).run(session)
        pose = reset.arm.get_state("left").tcp_pose
        shifted = replace(pose, position_m=(0.5, 0.15, 0.92))
        path = CartesianTrajectory("left", (CartesianPoint(0, pose), CartesianPoint(1, shifted)))
        reset.arm.execute_trajectory(path, context=action(reset))
        result = robot_reset.ExampleReset(reset, ready).run(session)
        self.assertFalse(result.success)
        self.assertEqual(reset.gripper.get_state("left").contact, "CANDIDATE")
        self.assertEqual(runtime.phase, "reset")
