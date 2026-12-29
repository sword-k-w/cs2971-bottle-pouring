"""Offline replay and recorder tests. No real SDK channel or robot."""
import json
from io import StringIO
from dataclasses import replace
from math import cos, pi, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from grab_and_move import HeldBottle, move_base
from grab_and_move.routes import load_route, waypoints
from grab_and_move.tools import record_route
from grab_and_move.test.live_move import main
from grab_and_move.tools.record_route import read_pose
from robot.errors import RobotError, StopUnconfirmed
from robot.fixtures import sample_feedback
from robot.mock import MockRobot
from robot.tests.test_x1_runtime import FakeX1, build, make_round
from robot.x1_sdk import X1SdkConnection


class RouteTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.save("to_tray_2", [[0., 5., 6., pi/2], [.1, 5., 6.1, pi/2], [.2, 5., 6.2, pi/2]])
        self.save("return_home", [[0., 1., 1., 0.], [.1, .92, 1., 0.], [.2, .84, 1., 0.]])

    def save(self, route, samples):
        path = self.directory / f"{route}.json"
        path.write_text(json.dumps(dict(route=route, version=1, samples=samples)))

    def test_independent_routes_and_rotated_start(self):
        state = sample_feedback("s")
        robot = MockRobot(replace(state, base=replace(state.base, odometry=(2., 3., pi)))).grasp()
        move_base(robot, "to_tray_2", directory=self.directory)
        self.assertAlmostEqual(robot.base.get_state().odometry[0], 1.8)
        move_base(robot, "return_home", directory=self.directory)
        self.assertAlmostEqual(robot.base.get_state().odometry[0], 1.96)
        self.assertAlmostEqual(robot.base.get_state().odometry[1], 3.)

    def test_continuous_curve_and_turn_across_pi(self):
        samples = [[i/10, -sin(i/10), cos(i/10)-1, radians(179) + i/10] for i in range(8)]
        samples.append([.8, *samples[-1][1:3], samples[-1][3] + .2 - 2*pi])
        path = waypoints(samples)
        self.assertGreater(len(path), 4)
        self.assertAlmostEqual(path[-1].yaw_rad, .9)
        self.assertEqual(path[-1].distance(path[-2]), 0.)

    def test_no_dispatch_on_bad_data_or_grip(self):
        dispatched = Mock()
        robot = MockRobot(sample_feedback("s"), on_dispatch=dispatched).grasp()
        with self.assertRaises(RobotError):
            move_base(robot, "to_tray_2", held=HeldBottle("s", "blue", "left", (0, 0, 0), .2),
                      directory=self.directory)
        for sample in ([.1, 10, 0, 0], [.1, float("nan"), 0, 0], [1., .1, 0, 0], [0., .1, 0, 0]):
            self.save("to_tray_2", [[0, 0, 0, 0], sample])
            with self.assertRaises(ValueError):
                move_base(robot, "to_tray_2", directory=self.directory)
        dispatched.assert_not_called()

    def test_held_bottle_allows_opening_drift_with_contact(self):
        state = sample_feedback("s", holding="left")
        robot = MockRobot(state).grasp()
        held = HeldBottle("s", "blue", "left", (0, 0, 0), .54)
        self.assertEqual(state.grippers["left"].opening_rad, .2)
        move_base(robot, "to_tray_2", held=held, directory=self.directory)
        self.assertAlmostEqual(robot.base.get_state().odometry[0], .2)

    def test_preview_never_connects(self):
        with patch("grab_and_move.test.live_move.PoseConnection") as connect, patch("builtins.print"):
            main(["return_home", "--dir", str(self.directory), "--server", "offline"])
            connect.assert_not_called()

    def test_odometry_reader_only_calls_getter(self):
        chassis = Mock()
        p = chassis.get_odometry.return_value.pose.pose
        p.position = SimpleNamespace(x=1., y=-1.)
        p.orientation = SimpleNamespace(x=0., y=0., z=sin(.3), w=cos(.3))
        x, y, yaw = read_pose(chassis)
        self.assertEqual((x, y), (1., -1.))
        self.assertAlmostEqual(yaw, .6)
        self.assertEqual(len(chassis.method_calls), 1)

    def test_record_and_load_without_control_or_overwrite(self):
        dest = self.directory / "second_run"
        args = ["to_tray_2", "--dir", str(dest), "--server", "offline"]
        samples = [[0., 1., 2., 0.], [.1, 1.06, 2., 0.], [.2, 1.12, 2., 0.]]
        with patch.dict("sys.modules", {"grpc": MagicMock()}), patch("builtins.print"), \
                patch.object(record_route, "capture", return_value=samples) as read:
            record_route.main(args)
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                record_route.main(args)
            read.assert_called_once()
        self.assertAlmostEqual(load_route("to_tray_2", dest)[-1].x_m, .12)

    def test_continuous_capture_with_only_start_and_end_input(self):
        sdk = Mock()
        channel = object()
        chassis = sdk.ChassisControllerStub.return_value
        status = sdk.RobotStatusStub.return_value
        status.get_robot_status.return_value.json = json.dumps(
            {"motion": {"is_moving": False, "is_navigating": False}})
        sdk_readings = []
        for x in (0., 0., .08, .15):
            pose = SimpleNamespace(position=SimpleNamespace(x=x, y=0.),
                                   orientation=SimpleNamespace(x=0., y=0., z=0., w=1.))
            sdk_readings.append(SimpleNamespace(pose=SimpleNamespace(pose=pose)))
        chassis.get_odometry.side_effect = sdk_readings
        with patch.dict("sys.modules", {"x2robot": SimpleNamespace(sdk=sdk), "x2robot.sdk": sdk}), \
                patch("sys.stdin", StringIO("\n\n")), patch("sys.stdout", StringIO()), \
                patch.object(record_route.select, "select", side_effect=[([], [], []), ([1], [], [])]), \
                patch.object(record_route, "monotonic", side_effect=[0., .1, .2]):
            samples = record_route.capture(channel)
        self.assertEqual([s[1] for s in samples], [0., .08, .15])
        self.assertEqual(len(chassis.method_calls), 4)
        self.assertEqual(len(status.method_calls), 2)

    def test_supervised_navigation_until_stopped(self):
        raw = make_round()
        connection = FakeX1(raw)
        poses = iter([.54, .62, .70, .70, .70])
        active = False

        def start(points, timeout):
            nonlocal active
            self.assertAlmostEqual(points[-1][0], .2)
            active = True

        def feedback(timeout, devices=None):
            if active:
                x = next(poses, .7)
                raw["odom"]["msg"]["pose"]["pose"]["position"]["x"] = x
                raw["start"]["msg"]["motion"].update(is_navigating=x < .7, is_moving=x < .7)
            return raw

        connection.start_route = Mock(side_effect=start)
        connection.read_state = feedback
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            move_base(runtime.grasp(), "to_tray_2", directory=self.directory)
            self.assertEqual(runtime.phase, "grasp")
        connection.start_route.assert_called_once()

    def test_sdk_sends_one_odometry_chunk(self):
        sdk = Mock()
        sdk.ChassisPosition = sdk.ChassisPositionList = SimpleNamespace
        client = X1SdkConnection("offline", sdk=sdk, grpc=Mock(), x2robot=Mock())
        client._token = "fake"
        chassis = Mock()
        client._stubs["chassis"] = chassis
        send = chassis.send_relative_pose_based_robot_to_navigation
        for call in (chassis.set_trajectory_coord_system_mode, chassis.reset_navigation_chunk_id, send):
            call.return_value.is_success = True
        points = load_route("return_home", self.directory)
        client.start_route(tuple((p.x_m, p.y_m, p.yaw_rad) for p in points), 1.)
        send.assert_called_once()
        chunk = send.call_args.args[0]
        self.assertEqual(chunk.chunk_id, 0)
        self.assertAlmostEqual(chunk.positions[-1].x, -.16)
