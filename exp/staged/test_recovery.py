"""Exercise pause, reread and early return through the staged task controller."""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from controller.examples.module_fixtures import TASK, prepare_pour
from controller.examples.volume_example import DemoReader
from controller.state_machine import TaskState
from robot.mock import MockRobot

from .demo import mock_transfer
from .integration import PausedHoldMonitor, build_controller


def paused_task(side, operator, events):
    class Reader(DemoReader):
        def read(self):
            events.append("read")
            return super().read()

    reader = Reader([
        {"status": "ok", "volume_ml": 25},
        {"status": "unreadable", "reason": "occlusion"},
        {"status": "ok", "volume_ml": 20},  # A decrease triggers intervention.
        {"status": "ok", "volume_ml": 40},
    ])
    runtime = MockRobot(on_dispatch=lambda context: events.append(context.phase))
    transfer = mock_transfer()
    transfer.settings["grasp"]["arm"] = side
    return build_controller(runtime, transfer, reader=reader, operator=operator)


class RecoveryTests(unittest.TestCase):
    def test_check_and_resume_rereads_before_motion_on_either_arm(self):
        for side in ("right", "left"):
            with self.subTest(side=side):
                events = []
                choices = iter(("check", "resume"))

                def operator(previous):
                    self.assertEqual(previous.attempts, 2)
                    events.append(next(choices))
                    return events[-1]

                controller = paused_task(side, operator, events)
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertTrue(result.success, result.error)
                self.assertEqual(result.ready.arm, side)
                self.assertEqual(result.pour.attempts, 2)
                self.assertEqual(result.pour.measured_ml, 40)
                start = events.index("check")
                self.assertEqual(events[start:start+4], ["check", "resume", "read", "reset"])
                self.assertTrue(result.reset.success)

    def test_finish_returns_right_arm_without_another_read_or_pour(self):
        events = []

        def finish(_):
            events.append("finish")
            return "finish"

        result = paused_task("right", finish, events).run(TASK, initial_volume_ml=0)
        self.assertTrue(result.completed, result.error)
        self.assertFalse(result.goal_reached)
        self.assertTrue(result.reset.success)
        self.assertEqual(set(events[events.index("finish")+1:]), {"reset"})

    def test_lost_right_grip_while_paused_blocks_resume_and_reset(self):
        events = []

        def resume(_):
            events.append("resume")
            return "resume"

        controller = paused_task("right", resume, events)
        factory = controller.hold_factory

        def bind(view, ready):
            self.assertFalse(hasattr(view, "create_action_context"))
            state = view.get_state(timeout_s=1)
            grips = dict(state.grippers)
            grips["right"] = replace(grips["right"], contact="NONE")
            grips["left"] = replace(grips["left"], contact="CANDIDATE")
            view.get_state = Mock(side_effect=[state, replace(state, grippers=grips)])
            return factory(view, ready)

        with patch.object(controller, "hold_factory", side_effect=bind):
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(events[-1], "resume")
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(result.error, "unverified_upright_hold")
        self.assertIsNone(result.reset)

    def test_monitor_uses_bottle_axis_and_rejects_tilt_motion_and_stale_binding(self):
        runtime, _, ready = prepare_pour()
        view = runtime.pause()
        state = view.get_state(timeout_s=1)
        monitor = PausedHoldMonitor(view, ready)
        arm = state.arms[ready.arm]
        yaw = replace(arm.tcp_pose, quaternion_xyzw=(0., 0., -.6, -.8))
        rotated = replace(state, arms={**state.arms, ready.arm: replace(arm, tcp_pose=yaw)})
        tilted = replace(yaw, quaternion_xyzw=(.6, 0., 0., .8))
        tipped = replace(state, arms={**state.arms, ready.arm: replace(arm, tcp_pose=tilted)})
        moving = replace(state, base=replace(state.base, is_moving=True))
        with patch.object(view, "get_state", side_effect=[rotated, tipped, moving]):
            self.assertTrue(monitor.get_state().upright)
            self.assertFalse(monitor.get_state().upright)
            with self.assertRaisesRegex(ValueError, "unverified_hold"):
                monitor.get_state()
        stale = replace(ready, robot=replace(ready.robot, handoff_id="old"))
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            PausedHoldMonitor(view, stale).get_state()
