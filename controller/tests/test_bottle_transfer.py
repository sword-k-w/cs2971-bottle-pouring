"""Original tray positions across staged tasks, including paused and failed runs."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

from controller.adapters.bottle_transfer import BottleTransfer
from controller.adapters.mock import build_mock_controller
from controller.examples.module_fixtures import TASK
from controller.examples.robot_grasp import ExampleGrasp, mock_selection
from controller.examples.robot_reset import ExampleReset
from controller.models import MockProvider
from controller.state_machine import TaskState
from controller.tests.test_live import LiveGrasp, LiveReset, build, upright_round
from grab_and_move import HeldBottle
from grab_and_move.pick_gpt import BottleDetection
from robot.mock import MockRobot
from robot.tests.test_x1_runtime import FakeX1
from robot.types import Arm


def picked(session_id: str, position: str) -> HeldBottle:
    side: Arm = "left" if position.startswith("left") else "right"
    detection = BottleDetection(42, TASK.color, side, (1, 2), None, (1, 3), position)
    return HeldBottle(session_id, TASK.color, side, None, .45, detection)


class BottleTransferTests(unittest.TestCase):
    def setUp(self):
        self.position = "right_far"
        self.record = lambda held: held
        self.reset = Mock(side_effect=lambda devices, ready, held: ExampleReset(devices, ready))
        self.transfer = BottleTransfer(self.backend, self.reset)

    def backend(self, devices):
        grasp = ExampleGrasp(devices, MockProvider([lambda r: dict(mock_selection(r), arm=self.position.split("_")[0])]))
        self.held = self.record(picked(devices.session_id, self.position))
        return Mock(held=self.held, grasp_and_transfer=grasp.grasp_and_transfer)

    def controller(self, *, choice=None, actions=None):
        records = [{"status": "ok", "volume_ml": 40}]
        if choice:
            records.insert(0, {"status": "error", "reason": "camera_disconnected"})
        controller = build_mock_controller(
            records, operator=lambda _: choice,
            runtime=MockRobot(on_dispatch=actions.append if actions is not None else None),
        )
        controller.grasp_factory = self.transfer.grasp_factory
        controller.reset_factory = self.transfer.reset_factory
        return controller

    def test_consecutive_same_color_tasks_use_each_original_position(self):
        for position in ("left_near", "left_far", "right_near", "right_far"):
            with self.subTest(position=position):
                self.position = position
                result = self.controller().run(TASK, initial_volume_ml=0)
                self.assertTrue(result.success, result.error)
                devices, ready, held = self.reset.call_args.args
                self.assertEqual(devices.phase, "reset")
                self.assertIs(ready, result.ready)
                self.assertIs(held, self.held)
                self.assertEqual(held.session_id, result.session_id)
                self.assertEqual(held.initial_detection.position, position)
        self.assertEqual(self.reset.call_count, 4)

    def test_resume_and_early_finish_keep_the_original_pick(self):
        for choice in ("resume", "finish"):
            with self.subTest(choice=choice):
                result = self.controller(choice=choice).run(TASK, initial_volume_ml=0)
                self.assertTrue(result.completed, result.error)
                self.assertEqual(result.goal_reached, choice == "resume")
                self.assertIn(TaskState.PAUSED, [event.state for event in result.events])
                self.assertIs(self.reset.call_args.args[2], self.held)

    def test_missing_or_conflicting_pick_stops_before_pour_or_release(self):
        def detection(**changes):
            return lambda held: replace(held, initial_detection=replace(held.initial_detection, **changes))

        for error, change in (
            ("missing_original_slot", lambda h: None),
            ("missing_original_slot", lambda h: replace(h, initial_detection=None)),
            ("missing_original_slot", detection(position=None)),
            ("original_slot_mismatch", detection(position="unknown")),
            ("held_bottle_mismatch", detection(side="left")),
            ("held_bottle_mismatch", detection(target_color="red")),
            ("held_bottle_mismatch", lambda h: replace(h, color="red")),
            ("held_bottle_mismatch", lambda h: replace(h, arm="left")),
            ("held_bottle_mismatch", lambda h: replace(h, session_id="previous")),
        ):
            with self.subTest(change=change):
                self.record = change
                actions = []
                result = self.controller(actions=actions).run(TASK, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.GRASPING)
                self.assertEqual(result.error, error)
                self.assertEqual([a.phase for a in actions], ["grasp"])
                self.reset.assert_not_called()

    def test_abort_cannot_supply_the_next_task_with_an_old_pick(self):
        first = self.controller(choice="abort").run(TASK, initial_volume_ml=0)
        self.assertEqual(first.events[-1].state, TaskState.ABORTED)
        old = self.held
        self.record = lambda _: old
        second = self.controller().run(TASK, initial_volume_ml=0)
        self.assertEqual(second.error, "held_bottle_mismatch")
        self.reset.assert_not_called()

    def test_pick_does_not_replace_verified_hold_report(self):
        controller = self.controller()
        backend = Mock(held=picked(controller.robot.session_id, self.position))
        backend.grasp_and_transfer.return_value = {"error": "grip_not_verified"}
        self.transfer.make_backend = lambda _: backend
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "grip_not_verified")
        self.assertIsNone(result.ready)
        self.reset.assert_not_called()

    def test_reset_rejects_changed_snapshot_and_duplicate_use(self):
        controller = self.controller()

        def check(devices, ready):
            with self.assertRaisesRegex(ValueError, "session_mismatch"):
                self.transfer.reset_factory(MockRobot().grasp(), ready)
            altered = replace(ready, robot=replace(ready.robot, observation_id="different"))
            with self.assertRaisesRegex(ValueError, "missing_original_slot"):
                self.transfer.reset_factory(devices, altered)
            reset = self.transfer.reset_factory(devices, ready)
            with self.assertRaisesRegex(ValueError, "missing_original_slot"):
                self.transfer.reset_factory(devices, ready)
            return reset

        controller.reset_factory = check
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.reset.assert_called_once()

    def test_fake_x1_live_assembly_receives_pick_after_pour(self):
        def backend(devices):
            held = picked(devices.session_id, "left_near")
            return Mock(held=held, grasp_and_transfer=LiveGrasp(devices).grasp_and_transfer)

        reset = Mock(side_effect=lambda devices, ready, held: LiveReset(devices, ready))
        transfer = BottleTransfer(backend, reset)
        runtime, controller = build(FakeX1(upright_round()), grasp_factory=transfer.grasp_factory,
                                    reset_factory=transfer.reset_factory)
        with runtime:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        reset.assert_called_once()
        self.assertEqual(reset.call_args.args[2], picked(result.session_id, "left_near"))
