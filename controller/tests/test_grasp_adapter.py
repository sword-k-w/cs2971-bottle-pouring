"""Offline checks for the Python grasp backend and the post-hold handoff."""

import unittest
from copy import deepcopy
from typing import Any
from unittest.mock import Mock, patch

from controller.adapters.grasp import GraspAdapter
from controller.adapters.mock import build_mock_controller
from controller.adapters.stage import StageSession
from controller.examples.grasp_example import DemoGraspBackend, DemoSession
from controller.interfaces import GraspController, HoldReport
from controller.state_machine import TaskState
from controller.types import Color, GraspResult, Task


class GraspAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = Task("yellow", 35)
        self.robot = DemoSession(session_id="task-1")
        report = DemoGraspBackend().grasp_and_transfer(self.task.color, self.robot)
        assert "error" not in report
        self.report = report
        self.robot.publish_observation("initial", phase="grasp", handoff_id=None)
        self.backend = Mock()
        self.backend.grasp_and_transfer.side_effect = self.transfer
        self.adapter: GraspController = GraspAdapter(self.backend)

    def transfer(self, color: Color, robot: DemoSession) -> HoldReport:
        robot.publish_observation(self.report["request"]["context"]["observation_id"],
                                  phase="grasp", handoff_id=None)
        return self.report

    def test_single_call_preserves_session_and_freezes_measured_values(self) -> None:
        payload = self.report["request"]["context"]["scene"]["payload"]
        payload.update(arm="right", height=0.16, offset=0.06, axis_local=[0, 1, 0])
        self.report["measurements"]["mouth_xyz_m"] = [0.6, 0.1, 1.2]
        result = self.adapter.run(self.task, self.robot)
        self.backend.grasp_and_transfer.assert_called_once_with(color="yellow", robot=self.robot)
        self.assertTrue(result.success)
        self.assertFalse(self.robot.stopped)
        ready = result.ready
        assert ready is not None
        self.assertEqual(ready.robot.session_id, "task-1")
        self.assertEqual(ready.robot.observation_id, self.robot.observation_id)
        self.assertEqual(ready.arm, "right")
        self.assertEqual(ready.bottle.color, "yellow")
        self.assertEqual(ready.bottle.height_m, 0.16)
        self.assertEqual(ready.bottle.grasp_offset_m, 0.06)
        self.assertEqual(ready.cylinder.rim_xyz_m, (0.5, 0, 0.97))
        payload["axis_local"][1] = 0
        self.assertEqual(ready.bottle.axis_local, (0, 1, 0))
        self.assertEqual(ready.bottle.mouth_xyz_m, (0.6, 0.1, 1.2))

    def test_reject_invalid_session_before_backend_call(self) -> None:
        self.robot.session_id = " "
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "session_mismatch")
        self.robot.session_id = "task-1"
        self.robot.mode = "live"
        result = self.adapter.run(self.task, self.robot)
        self.assertEqual(result.error, "mock_session_required")
        self.backend.grasp_and_transfer.assert_not_called()

    def test_backend_failure_is_preserved(self) -> None:
        self.backend.grasp_and_transfer.side_effect = None
        for response, reason in (
            ({"error": "transfer_blocked"}, "transfer_blocked"),
            ({"error": " "}, "invalid_grasp_failure"),
            (None, "invalid_handoff_data"),
        ):
            with self.subTest(response=response):
                self.backend.grasp_and_transfer.return_value = response
                self.assertEqual(self.adapter.run(self.task, self.robot), GraspResult(False, error=reason))

    def test_changed_session_or_unpublished_observation_is_rejected(self) -> None:
        self.backend.grasp_and_transfer.side_effect = None
        self.backend.grasp_and_transfer.return_value = self.report
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "stale_observation")

        def change_session(color: Color, robot: DemoSession) -> HoldReport:
            robot.session_id = self.report["session_id"] = "replaced"
            return self.transfer(color, robot)

        self.backend.grasp_and_transfer.side_effect = change_session
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "session_mismatch")

    def test_hold_must_be_followed_by_a_distinct_request_and_observation(self) -> None:
        req = self.report["request"]
        req["request_id"] = self.report["hold_request_id"]
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "hold_request_mismatch")
        req["request_id"] = "next"
        self.robot.publish_observation("initial", phase="grasp", handoff_id=None)
        self.report["hold_observation_id"] = req["context"]["observation_id"]
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "stale_observation")

    def test_mismatches_and_incomplete_data_never_produce_a_snapshot(self) -> None:
        original = self.report
        for field, value, reason in (
            ("session_id", "other", "handoff_session_mismatch"),
            ("request.environment", "replay", "handoff_session_mismatch"),
            ("request.environment", "live", "handoff_session_mismatch"),
            ("request.previous", None, "invalid_handoff_data"),
            ("request.previous.command.cmd", "sense", "hold_request_mismatch"),
            ("request.previous.command.request_id", "old", "hold_request_mismatch"),
            ("request.previous.executed", False, "hold_not_verified"),
            ("request.previous.result.status", "recorded_only", "hold_not_verified"),
            ("request.previous.result.feedback.holding", 1, "hold_not_verified"),
            ("request.context.target", "blue", "grasp_target_mismatch"),
            ("request.context.arm", "right", "grasp_arm_mismatch"),
            ("request.context.frame", "sim_world", "unexpected_handoff_frame"),
            ("request.context.scene.holding", False, "missing_held_bottle"),
            ("request.context.scene.payload", None, "missing_held_bottle"),
            ("request.context.scene.payload.trial_verified", False, "grip_not_verified"),
            ("request.context.robot_status.motion.is_moving", 0, "base_not_stopped"),
            ("request.context.robot_status.motion.is_navigating", True, "base_not_stopped"),
            ("measurements.observation_id", "old", "measurement_observation_mismatch"),
            ("measurements.bottle_color", "red", "bottle_color_mismatch"),
            ("measurements.grip_verified", False, "grip_not_verified"),
            ("measurements.upright", False, "bottle_not_upright"),
            ("measurements.mouth_xyz_m", [0.5, 0, 0.9], "invalid_hold_geometry"),
            ("measurements.rim_xyz_m", [0, 1], "invalid_handoff_vector"),
        ):
            with self.subTest(field=field):
                self.robot.publish_observation("initial", phase="grasp", handoff_id=None)
                self.report = deepcopy(original)
                parent: Any = self.report
                *path, name = field.split(".")
                for key in path:
                    parent = parent[key]
                parent[name] = value
                self.assertEqual(self.adapter.run(self.task, self.robot), GraspResult(False, error=reason))

    def test_missing_or_invalid_geometry_is_not_inferred(self) -> None:
        payload = self.report["request"]["context"]["scene"]["payload"]
        for key, value in (("arm", "auto"), ("height", float("nan")), ("offset", 0.5),
                           ("axis_local", [0, 0, 0]), ("radius", True)):
            with self.subTest(key=key), patch.dict(payload, {key: value}):
                self.robot.publish_observation("initial", phase="grasp", handoff_id=None)
                self.assertFalse(self.adapter.run(self.task, self.robot).success)
        self.robot.publish_observation("initial", phase="grasp", handoff_id=None)
        fields: Any = self.report["measurements"]
        del fields["rim_xyz_m"]
        self.assertEqual(self.adapter.run(self.task, self.robot).error, "missing_handoff_field:rim_xyz_m")

    def test_supervisor_stops_once_without_pour_or_reset(self) -> None:
        def report_bad_grip(color: Color, robot: StageSession) -> HoldReport:
            obs = robot.view.get_observation(required=(), timeout_s=1)
            self.report["request"]["context"]["observation_id"] = obs.observation_id
            self.report["measurements"]["observation_id"] = obs.observation_id
            return self.report

        for fail in ("grip_not_verified", "feedback_timeout"):
            self.backend.reset_mock()
            controller = build_mock_controller([])
            self.report["session_id"] = controller.robot.session_id
            self.report["measurements"]["grip_verified"] = False
            if fail == "feedback_timeout":
                self.backend.grasp_and_transfer.side_effect = TimeoutError(fail)
            else:
                self.backend.grasp_and_transfer.side_effect = report_bad_grip
            controller.grasp_factory = lambda devices: self.adapter
            with self.subTest(fail=fail), patch.object(controller.robot, "stop") as stop, \
                    patch.object(controller, "executor_factory") as bind, \
                    patch.object(controller, "reset_factory") as reset:
                result = controller.run(self.task, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.GRASPING)
                self.assertEqual(result.error, fail)
                self.assertIsNone(result.ready)
                self.assertIsNone(result.pour)
                self.backend.grasp_and_transfer.assert_called_once_with(color="yellow", robot=controller.robot.stage)
                stop.assert_called_once()
                bind.assert_not_called()
                reset.assert_not_called()
