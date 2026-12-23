"""标准路线的阶段交接检查。"""

from math import radians
from unittest import TestCase

from grab_and_move.route_execution import verify_end, verify_start
from grab_and_move.routes import BaseGoal, load_standard_route
from robot.errors import RobotError


class StageStartTests(TestCase):
    def test_stage_handoffs_accept_previous_end_limits(self):
        for name in ("to_tray_2", "return_home"):
            stages = load_standard_route(name).stages
            for i, stage in enumerate(stages, 1):
                distance = .03 if i in (1, 3) else .02
                yaw = radians(1 if i % 2 else 3)
                with self.subTest(route=name, stage=i):
                    verify_end(i, stage, distance, yaw)
                    with self.assertRaises(RobotError):
                        verify_end(i, stage, distance+.0001, 0.)
                    with self.assertRaises(RobotError):
                        verify_end(i, stage, 0., yaw+radians(.01))
                    if i < len(stages):
                        self.assertEqual(stage.goal, stages[i].start)
                        verify_start(BaseGoal(distance, 0., yaw), BaseGoal(0., 0., 0.),
                                     stage_index=i+1)

    def test_stage_start_limits(self):
        origin = BaseGoal(0., 0., 0.)
        for i, distance, deg in ((None, .025, 3), (1, .025, 3), (2, .03, 3),
                                 (3, .02, 3), (4, .03, 1), (5, .02, 3)):
            with self.subTest(stage=i):
                verify_start(BaseGoal(distance, 0., radians(deg)), origin, stage_index=i)
                with self.assertRaises(RobotError):
                    verify_start(BaseGoal(distance+.0001, 0., 0.), origin, stage_index=i)
                with self.assertRaises(RobotError):
                    verify_start(BaseGoal(0., 0., radians(-deg-.01)), origin, stage_index=i)

    def test_only_drive_starts_accept_up_to_three_centimeters(self):
        origin = BaseGoal(0., 0., 0.)
        for index in (2, 4):
            for distance in (.0277, .03):
                verify_start(BaseGoal(distance, 0., 0.), origin, stage_index=index)
        for index in (None, 1, 3, 5):
            with self.subTest(index=index), self.assertRaisesRegex(RobotError, "起点不符"):
                verify_start(BaseGoal(.0277, 0., 0.), origin, stage_index=index)
        for pose in (BaseGoal(.0301, 0., 0.), BaseGoal(0., 0., radians(3.1))):
            with self.subTest(pose=pose), self.assertRaisesRegex(RobotError, "起点不符"):
                verify_start(pose, origin, stage_index=2)
