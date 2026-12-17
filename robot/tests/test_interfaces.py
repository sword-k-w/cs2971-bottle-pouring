"""Check the public capability surface without assuming a working backend."""

from inspect import signature
from typing import get_type_hints
import unittest

from robot.interfaces import (
    ArmControl, ArmReader, ArmRobot, BaseControl, BaseReader, GripperControl, GripperReader,
    HeadControl, HeadReader, LiftControl, LiftReader, Robot, RobotRuntime, RobotView,
)


class InterfaceTests(unittest.TestCase):
    def test_phase_views_expose_only_the_expected_device_methods(self) -> None:
        devices = (
            ("arm", ArmReader, ArmControl, "execute_trajectory"),
            ("gripper", GripperReader, GripperControl, "open"),
            ("head", HeadReader, HeadControl, "move_to"),
            ("lift", LiftReader, LiftControl, "move_to"),
            ("base", BaseReader, BaseControl, "move"),
        )
        for name, reader, control, command in devices:
            self.assertTrue(hasattr(reader, "get_state"))
            self.assertFalse(hasattr(reader, command))
            self.assertTrue(hasattr(control, command))
            for view in (RobotView, ArmRobot, Robot):
                with self.subTest(view=view, name=name):
                    prop = getattr(view, name)
                    self.assertIsNone(prop.fset)
                    can_move = view is Robot or (view is ArmRobot and name == "arm")
                    self.assertIs(get_type_hints(prop.fget)["return"], control if can_move else reader)

    def test_session_management_is_separate(self) -> None:
        for view in (RobotView, ArmRobot, Robot):
            self.assertFalse(hasattr(view, "transfer"))
            self.assertFalse(hasattr(view, "publish_observation"))
            self.assertTrue(hasattr(view, "stop"))
        self.assertFalse(hasattr(RobotView, "create_action_context"))
        self.assertTrue(hasattr(ArmRobot, "create_action_context"))
        self.assertFalse(hasattr(RobotRuntime, "arm"))

    def test_motion_requires_explicit_context(self) -> None:
        for command in (
            ArmControl.validate_trajectory, ArmControl.execute_trajectory,
            GripperControl.open, GripperControl.close, LiftControl.move_to,
            BaseControl.move, BaseControl.rotate, HeadControl.move_to,
        ):
            with self.subTest(command=command):
                parameter = signature(command).parameters["context"]
                self.assertEqual(parameter.kind, parameter.KEYWORD_ONLY)
                self.assertEqual(parameter.default, parameter.empty)
