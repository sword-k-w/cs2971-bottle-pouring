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
                distance = .05 if i == 1 else .03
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
        for i, distance, deg in ((None, .025, 3), (1, .05, 3), (2, .05, 3),
                                 (3, .03, 3), (4, .03, 1), (5, .03, 3)):
            with self.subTest(stage=i):
                verify_start(BaseGoal(distance, 0., radians(deg)), origin, stage_index=i)
                with self.assertRaises(RobotError):
                    verify_start(BaseGoal(distance+.0001, 0., 0.), origin, stage_index=i)
                with self.assertRaises(RobotError):
                    verify_start(BaseGoal(0., 0., radians(-deg-.01)), origin, stage_index=i)

    def test_first_turn_limits_at_real_map_coordinates(self):
        for name in ("to_tray_2", "return_home"):
            first, second, *_ = load_standard_route(name).stages
            for distance in (.05, .0501):
                with self.subTest(route=name, distance=distance):
                    start = BaseGoal(first.start.x_m + distance, first.start.y_m, first.start.yaw_rad)
                    end = BaseGoal(first.goal.x_m + distance, first.goal.y_m, first.goal.yaw_rad)
                    if distance == .05:
                        verify_start(start, first.start, stage_index=1)
                        verify_end(1, first, end.distance(first.goal), 0.)
                        verify_start(end, second.start, stage_index=2)
                    else:
                        with self.assertRaises(RobotError):
                            verify_start(start, first.start, stage_index=1)
                        with self.assertRaises(RobotError):
                            verify_end(1, first, end.distance(first.goal), 0.)
                        with self.assertRaises(RobotError):
                            verify_start(end, second.start, stage_index=2)

    def test_standalone_turn_still_rejects_four_centimeters(self):
        turn = load_standard_route("to_tray_2").stages[0]
        with self.assertRaises(RobotError):
            verify_end(1, turn, .04, 0., standard_route=False)
