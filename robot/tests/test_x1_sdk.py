"""Offline SDK-wrapper tests over fake vendor modules. No SDK, hardware or sockets.

The fakes pin OUR mapping: which SDK calls each connection method makes and
how failures surface. Real behavior stays a real-machine verification item.
"""

import dataclasses
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robot.errors import ConsoleReadError, RobotError, RobotTimeout, TransientReadError
from robot.x1_sdk import _STATUS_POLL_TRIES, X1SdkConnection


@dataclasses.dataclass
class FakeHeader:
    frame_id: str = "camera_frame"
    stamp: object = None


@dataclasses.dataclass
class FakeStamp:
    sec: int = 0
    nanosec: int = 0


@dataclasses.dataclass
class FakeImage:
    data: bytes = b"\x00" * 20
    format: str = "rgb"
    header: FakeHeader = dataclasses.field(default_factory=FakeHeader)


@dataclasses.dataclass
class FakeExecutionResult:
    is_success: bool = True


@dataclasses.dataclass
class FakeJointStates:
    name: list = dataclasses.field(default_factory=lambda: ["left_arm_joint1"])
    position: list = dataclasses.field(default_factory=lambda: [0.0])


@dataclasses.dataclass
class FakeLiftPosition:
    position: float = 0.78


@dataclasses.dataclass
class FakeHeadPoseMsg:
    pitch: float = 0.0
    yaw: float = 0.0


@dataclasses.dataclass
class FakeOdom:
    pose: dict = dataclasses.field(default_factory=dict)


class FakeStub:
    def __init__(self, tag: str, calls: list) -> None:
        self.tag = tag
        self.calls = calls
        self.replies: dict[str, object] = {}

    def reply(self, method: str, value: object) -> None:
        self.replies[method] = value

    def __getattr__(self, method: str):
        def call(*args, timeout=None):
            self.calls.append((self.tag, method, args, timeout))
            reply = self.replies.get(method)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return call


class FakeSdk(SimpleNamespace):
    """Message constructors and stubs with the vendor names, scripted replies."""

    def __init__(self, calls: list) -> None:
        self.calls = calls
        self.JointPositions = lambda positions: ("JointPositions", positions)
        self.GripperPosition = lambda position: ("GripperPosition", position)
        self.LiftPosition = lambda position: ("LiftPosition", position)
        self.HeadPose = lambda pitch, yaw: ("HeadPose", pitch, yaw)
        self.RobotModeParam = lambda mode: ("RobotModeParam", mode)
        self.ManipulatorControlModeParam = lambda mode: ("ManipulatorControlModeParam", mode)
        self.ChassisControlModeParam = lambda mode: ("ChassisControlModeParam", mode)
        self.ChassisPosition = lambda x, y, yaw: ("ChassisPosition", x, y, yaw)
        self.GetRobotStatusRequest = lambda fields: ("GetRobotStatusRequest", fields)
        self.RobotModelType = lambda value: SimpleNamespace(name=value)
        self.RobotWorkMode = SimpleNamespace(SDK="SDK")
        self.ManipulatorControlMode = SimpleNamespace(MANIPULATOR_JOINT_POSITIONS="joint")
        self.ChassisControlMode = SimpleNamespace(RELATIVE="relative")
        self.stub_calls: dict[str, list] = {}
        for name in ("SystemStub", "RobotStatusStub", "StateStub", "LiftControllerStub",
                     "HeadControllerStub", "ChassisControllerStub", "LeftArmControllerStub",
                     "RightArmControllerStub", "LeftGripperControllerStub",
                     "RightGripperControllerStub", "RobotControlStub", "HeadCameraStub",
                     "LeftArmCameraStub", "RightArmCameraStub"):
            setattr(self, name, lambda channel, tag=name: FakeStub(
                tag, self.stub_calls.setdefault(tag, [])))


class FakeArray:
    def __init__(self, shape, dtype="uint8") -> None:
        self.shape = shape
        self.dtype = dtype

    def astype(self, dtype):
        return FakeArray(self.shape, dtype)

    def __truediv__(self, value):
        return FakeArray(self.shape, self.dtype)

    def tobytes(self):
        size = 1 if self.dtype == "uint8" else 4
        total = size
        for dim in self.shape:
            total *= dim
        return bytes(total)


class FakeCv2(SimpleNamespace):
    IMREAD_UNCHANGED = -1
    IMREAD_COLOR = 1
    COLOR_BGR2RGB = 2
    IMREAD_ANYCOLOR = 4

    def __init__(self) -> None:
        self.imdecode = Mock(side_effect=lambda arr, flag: FakeArray(
            (2, 2) if flag == -1 else (2, 2, 3)))
        self.cvtColor = Mock(return_value=FakeArray((2, 2, 3)))


class FakeNumpy(SimpleNamespace):
    uint8 = "uint8"
    float32 = "float32"

    def frombuffer(self, data, dtype):
        return FakeArray((2, 2))


class FakeGrpc(SimpleNamespace):
    def __init__(self, calls: list) -> None:
        self.calls = calls

    def insecure_channel(self, endpoint, options=None):
        self.calls.append(("grpc", "insecure_channel", endpoint, options))
        return SimpleNamespace(close=Mock())


class FakeX2Robot(SimpleNamespace):
    def __init__(self, calls: list) -> None:
        self.calls = calls
        self.connect = Mock(return_value=SimpleNamespace())


def status_reply():
    return SimpleNamespace(json='{"safety": {"emergency_stop_active": false}}')


def build(calls, *, console=None):
    sdk = FakeSdk(calls)
    grpc = FakeGrpc(calls)
    x2robot = FakeX2Robot(calls)
    return X1SdkConnection("192.168.31.125:50051", console=console, sdk=sdk, grpc=grpc,
                           x2robot=x2robot, cv2=FakeCv2(), numpy=FakeNumpy(),
                           clock=lambda: 100.0, sleep=lambda _: None), sdk, grpc


class SdkConnectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: list = []
        self.connection, self.sdk, self.grpc = build(self.calls)

    def test_connect_builds_channel_stubs_and_robot(self) -> None:
        sdk = self.sdk
        system = sdk.SystemStub(None)
        system.reply("get_model_type", SimpleNamespace(model_type="EX001"))
        sdk.SystemStub = lambda channel: system
        self.connection.connect(5.0)
        self.assertEqual(len([c for c in self.calls if c[0] == "grpc"]), 1)
        self.assertEqual([c[1] for c in self.sdk.stub_calls["SystemStub"]],
                         ["get_model_type"])
        self.assertIsNotNone(self.connection._robot)

    def test_connect_rejects_unexpected_model(self) -> None:
        system = self.sdk.SystemStub(None)
        system.reply("get_model_type", SimpleNamespace(model_type="OTHER"))
        self.sdk.SystemStub = lambda channel: system
        with self.assertRaisesRegex(RobotError, "unexpected_model"):
            self.connection.connect(5.0)

    def test_lift_pair_shares_one_timeout_between_both_getters(self) -> None:
        state, lift = Mock(), Mock()
        self.connection._stubs = {"state": state, "lift": lift}
        clock = Mock(return_value=100.)
        self.connection._clock = clock

        def read_joints(timeout):
            clock.return_value += .25
            return FakeJointStates()

        state.get_all_joint_states.side_effect = read_joints
        lift.get_lift_position.return_value = FakeLiftPosition()
        pair = self.connection.read_lift_pair(.5)
        self.assertEqual(set(pair), {"joints", "lift"})
        self.assertEqual(pair["joints"]["ms"], 250.)
        lift.get_lift_position.assert_called_once_with(timeout=.25)
        with self.assertRaisesRegex(RobotTimeout, "lift_pair_timeout"):
            self.connection.read_lift_pair(.2)
        lift.get_lift_position.assert_called_once()

    def _archive_stubs(self):
        stubs = {}
        for tag in ("RobotStatusStub", "StateStub", "LiftControllerStub",
                    "HeadControllerStub", "ChassisControllerStub"):
            stubs[tag] = getattr(self.sdk, tag)(None)
        status = stubs["RobotStatusStub"]
        status.reply("get_robot_status", status_reply())
        stubs["StateStub"].reply("get_all_joint_states", FakeJointStates())
        stubs["HeadControllerStub"].reply("get_pose", FakeHeadPoseMsg())
        stubs["LiftControllerStub"].reply("get_lift_position", FakeLiftPosition())
        stubs["ChassisControllerStub"].reply("get_odometry", FakeOdom())
        self.connection._stubs = {
            "status": status, "state": stubs["StateStub"],
            "lift": stubs["LiftControllerStub"], "head": stubs["HeadControllerStub"],
            "chassis": stubs["ChassisControllerStub"],
        }
        return stubs

    def test_read_state_accepts_start_and_reads_only_requested_devices(self):
        stubs = self._archive_stubs()
        round_data = self.connection.read_state(3.0, devices=("start", "odom"))
        self.assertEqual(set(round_data), {"start", "odom"})
        self.assertFalse(round_data["start"]["msg"]["safety"]["emergency_stop_active"])
        for tag in ("StateStub", "LiftControllerStub", "HeadControllerStub"):
            self.assertEqual([c[1] for c in self.sdk.stub_calls[tag]], [])
        self.assertEqual([c[1] for c in self.sdk.stub_calls["ChassisControllerStub"]],
                         ["get_odometry"])
        self.assertIn("get_robot_status", [c[1] for c in self.sdk.stub_calls["RobotStatusStub"]])

    def test_sdk_status_window_closes_even_on_error(self):
        self._archive_stubs()
        self.assertIsNone(self.connection.last_status_read)

        def fail(*args, **kwargs):
            self.assertEqual(self.connection.last_status_read, (100., None))
            self.connection._clock = lambda: 100.05
            raise TimeoutError

        self.connection._stubs["status"].get_robot_status = fail
        with self.assertRaises(TimeoutError):
            self.connection.read_state(.2, ("start", "odom"))
        self.assertEqual(self.connection.last_status_read, (100., 100.05))

    def test_route_status_serialized_with_sdk_but_stop_and_heartbeat_bypass(self):
        self._archive_stubs()
        conn = self.connection
        conn._token = "test"
        body = {"key": "RobotStatus/GetRobotStatus", "data": {}}
        entered, release = Event(), Event()

        def blocked(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return status_reply()

        conn._stubs["status"].get_robot_status = blocked
        with patch.object(conn, "_console", return_value={}) as send, ThreadPoolExecutor(1) as pool:
            future = pool.submit(conn.read_state, 1., ("start",))
            try:
                self.assertTrue(entered.wait(1))
                with self.assertRaisesRegex(TimeoutError, "RobotStatus query busy"):
                    conn.route_request("rpc", body, .01)
                send.assert_not_called()
                conn.route_request("stop", {}, .25)
                conn.route_request("control/heartbeat", {}, .2)
                self.assertEqual([c.args[0] for c in send.call_args_list], ["stop", "control/heartbeat"])
            finally:
                release.set()
            future.result()
            conn.route_request("rpc", body, .2)
            self.assertEqual(send.call_args.args[0], "rpc")

    def test_status_wait_charged_to_both_budgets_without_reusing_readings(self):
        self._archive_stubs()
        conn = self.connection
        body = {"key": "RobotStatus/GetRobotStatus", "data": {}}
        conn._clock = Mock(side_effect=[100., 100.05])
        with patch.object(conn, "_console", return_value={}) as send:
            conn.route_request("rpc", body, .2)
            self.assertAlmostEqual(send.call_args.kwargs["timeout_s"], .15)
        conn._clock = Mock(side_effect=[101., 101.05] + [101.06]*10)
        read = Mock(return_value=status_reply())
        conn._stubs["status"].get_robot_status = read
        conn.read_state(.2, ("start",))
        self.assertAlmostEqual(read.call_args.kwargs["timeout"], .15)
        with conn._status_lock, self.assertRaises(TimeoutError):
            conn.read_state(.01, ("start",))
        read.assert_called_once()

    def test_console_error_body_is_nonblocking_bounded_and_never_echoed(self):
        for data, category in (
            (b'{"error":"previous read still pending; no duplicate sent","token":"secret"}', "read_pending"),
            (b"DEADLINE_EXCEEDED secret", "deadline_exceeded"),
            (b"<html>secret</html>", "unknown"),
            (BlockingIOError(), "unknown"),
        ):
            with self.subTest(category=category), patch("robot.x1_sdk.HTTPConnection") as http:
                conn = http.return_value
                response = conn.getresponse.return_value
                response.status = 502
                response.read1.side_effect = [data]
                with self.assertRaises(TransientReadError) as caught:
                    self.connection.route_request("rpc", {"key": "RobotStatus/GetRobotStatus", "data": {}}, .14)
                exc = caught.exception
                self.assertIsInstance(exc, ConsoleReadError)
                self.assertEqual((exc.status, exc.category), (502, category))
                self.assertNotIn("secret", str(exc))
                conn.sock.setblocking.assert_called_once_with(False)
                response.read1.assert_called_once_with(2048)
                response.read.assert_not_called()
                conn.request.assert_called_once()
                conn.close.assert_called_once()

    def test_console_command_502_is_not_a_retryable_read(self):
        with patch("robot.x1_sdk.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 502
            with self.assertRaisesRegex(RobotError, "console_stop_failed") as caught:
                self.connection._console("stop", "POST")
            self.assertNotIsInstance(caught.exception, TransientReadError)
            response.read1.assert_not_called()

    def test_read_state_rejects_unknown_devices(self):
        self._archive_stubs()
        with self.assertRaisesRegex(RobotError, "unknown_state_devices:lift_extra"):
            self.connection.read_state(3.0, devices=("start", "odom", "lift_extra"))

    def test_read_state_maps_the_archive_round(self) -> None:
        sdk = self.sdk
        stubs = {}
        for tag in ("SystemStub", "RobotStatusStub", "StateStub", "LiftControllerStub",
                    "HeadControllerStub", "ChassisControllerStub", "LeftArmControllerStub",
                    "RightArmControllerStub", "LeftGripperControllerStub",
                    "RightGripperControllerStub", "RobotControlStub", "HeadCameraStub",
                    "LeftArmCameraStub", "RightArmCameraStub"):
            stubs[tag] = getattr(sdk, tag)(None)
        status = stubs["RobotStatusStub"]
        status.reply("get_robot_status", status_reply())
        stubs["StateStub"].reply("get_all_joint_states", FakeJointStates())
        stubs["HeadControllerStub"].reply("get_pose", FakeHeadPoseMsg())
        stubs["LiftControllerStub"].reply("get_lift_position", FakeLiftPosition())
        stubs["ChassisControllerStub"].reply("get_odometry", FakeOdom())
        self.connection._stubs = {
            "system": stubs["SystemStub"], "status": status, "state": stubs["StateStub"],
            "lift": stubs["LiftControllerStub"], "head": stubs["HeadControllerStub"],
            "chassis": stubs["ChassisControllerStub"],
            "left_arm": stubs["LeftArmControllerStub"],
            "right_arm": stubs["RightArmControllerStub"],
            "left_gripper": stubs["LeftGripperControllerStub"],
            "right_gripper": stubs["RightGripperControllerStub"],
            "robot_control": stubs["RobotControlStub"], "head_camera": stubs["HeadCameraStub"],
            "left_camera": stubs["LeftArmCameraStub"],
            "right_camera": stubs["RightArmCameraStub"],
        }
        round_data = self.connection.read_state(3.0)
        self.assertEqual(set(round_data), {"start", "joints", "head", "lift", "odom"})
        self.assertFalse(round_data["start"]["msg"]["safety"]["emergency_stop_active"])
        self.assertEqual(round_data["joints"]["msg"]["name"], ["left_arm_joint1"])
        self.assertIn("received", round_data["odom"])

    def setup_modes(self) -> None:
        system = self.sdk.SystemStub(None)
        system.reply("get_model_type", SimpleNamespace(model_type="EX001"))
        system.reply("set_work_mode", FakeExecutionResult())
        control = self.sdk.RobotControlStub(None)
        control.reply("set_manipulator_control_mode", FakeExecutionResult())
        self.sdk.SystemStub = lambda channel: system
        self.sdk.RobotControlStub = lambda channel: control

    def test_acquire_lease_and_work_mode(self) -> None:
        console: list = []
        self.setup_modes()
        self.connection.connect(5.0)

        def fake_console(path, method, token, body=None):
            console.append((path, method, token, body))
            if path == "status":
                return {"connected": True, "owned": False, "estopped": False,
                        "fault": None, "recovery_only": False, "drive": {"active": False},
                        "job": {"state": "succeeded"}}
            return {"token": "t1"} if path == "control/acquire" else {"ok": True}

        self.connection._console_client = fake_console
        self.connection.acquire(5.0)
        self.assertEqual([p for p, _, _, _ in console], ["status", "control/acquire"])
        self.assertEqual(self.connection._token, "t1")
        self.connection.heartbeat(5.0)
        self.assertEqual(console[-1], ("control/heartbeat", "POST", "t1", None))
        self.connection.release(5.0)
        self.assertEqual(console[-1], ("control/release", "POST", "t1", None))
        self.assertIsNone(self.connection._token)

    def test_acquire_rolls_back_the_lease_on_mode_failure(self) -> None:
        console: list = []
        system = self.sdk.SystemStub(None)
        system.reply("get_model_type", SimpleNamespace(model_type="EX001"))
        system.reply("set_work_mode", FakeExecutionResult(is_success=False))
        self.sdk.SystemStub = lambda channel: system
        self.connection.connect(5.0)
        def fake_console(path, method, token, body=None):
            console.append((path, method, token, body))
            if path == "status":
                return {"connected": True, "owned": False, "estopped": False,
                        "fault": None, "recovery_only": False, "drive": {"active": False},
                        "job": {"state": "succeeded"}}
            return {"token": "t1"} if path == "control/acquire" else {"ok": True}

        self.connection._console_client = fake_console
        with self.assertRaisesRegex(RobotError, "work_mode_switch"):
            self.connection.acquire(5.0)
        self.assertEqual([p for p, _, _, _ in console], ["status", "control/acquire",
                                                                    "control/release"])

    def test_acquire_retries_failed_console_post(self) -> None:
        console: list = []
        self.setup_modes()
        self.connection.connect(5.0)
        attempts = [0]

        def fake_console(path, method, token, body=None):
            console.append(path)
            if path == "status":
                return {"connected": True, "owned": False, "estopped": False,
                        "fault": None, "recovery_only": False, "drive": {"active": False},
                        "job": {"state": "succeeded"}}
            if path == "control/acquire":
                if attempts[0] == 0:
                    attempts[0] += 1
                    raise RobotError("console_control_acquire_failed")
                return {"token": "t1"}
            return {"ok": True}

        self.connection._console_client = fake_console
        self.connection.acquire(5.0)
        self.assertEqual(console, ["status", "control/acquire", "control/acquire"])
        self.assertEqual(self.connection._token, "t1")

    def test_acquire_refuses_unavailable_console(self) -> None:
        console: list = []

        def fake_console(path, method, token, body=None):
            console.append(path)
            return {"connected": False, "owned": False, "estopped": True, "fault": None}

        self.connection._console_client = fake_console
        with self.assertRaisesRegex(RobotError, "console_unavailable connected=False, estopped=True"):
            self.connection.acquire(5.0)
        self.assertEqual(console, ["status"] * (1 + _STATUS_POLL_TRIES))

    def test_acquire_retries_stale_console_status(self) -> None:
        console: list = []
        self.setup_modes()
        self.connection.connect(5.0)

        def fake_console(path, method, token, body=None):
            console.append(path)
            if path == "status":
                # The first GET after an idle gap returns the stale flag; the
                # second reports the real link state.
                return {"connected": len(console) > 1, "owned": False, "estopped": False,
                        "fault": None, "recovery_only": False, "drive": {"active": False},
                        "job": {"state": "succeeded"}}
            return {"token": "t1"} if path == "control/acquire" else {"ok": True}

        self.connection._console_client = fake_console
        self.connection.acquire(5.0)
        self.assertEqual(console, ["status", "status", "control/acquire"])

    def test_recover_falls_back_to_whole_robot_enable(self) -> None:
        console: list = []
        estopped = {"estopped": True}

        def fake_console(path, method, token, body=None):
            console.append((path, body))
            if path == "control/acquire":
                return {"token": "recovery-token"}
            if path == "status":
                return dict(estopped)
            if path == "recover":
                raise RobotError("console_recover_failed")
            if path == "motors/recover":
                estopped["estopped"] = False
            return {"ok": True}

        self.connection._console_client = fake_console
        self.connection.recover(5.0)
        self.assertEqual([p for p, _ in console],
                         ["control/acquire", "recover", "status", "motors/recover",
                          "status", "control/release"])
        self.assertEqual(console[3][1], {"confirmed_scope": "whole_robot"})

    def test_stop_maps_to_deduplicated_console_stop(self) -> None:
        console: list = []

        def fake_console(path, method, token, body=None):
            console.append(path)
            return {"ok": True}

        self.connection._console_client = fake_console
        self.assertTrue(self.connection.stop("left_arm", 3.0))
        self.assertTrue(self.connection.stop("head", 3.0))
        self.assertTrue(self.connection.stop("lift", 3.0))
        # Seven-device collection triggers exactly one stop-motion request.
        self.assertEqual(console, ["stop"])

    def test_stop_is_sent_again_on_each_new_lease(self) -> None:
        stops = []

        def console(path, method, token, body=None):
            if path == "status":
                return {"connected": True, "owned": False, "estopped": False}
            if path == "control/acquire":
                return {"token": "lease"}
            if path == "stop":
                stops.append(token)
            return {"ok": True}

        self.setup_modes()
        self.connection._console_client = console
        for _ in range(2):
            self.connection.connect(3.0)
            self.connection.acquire(3.0)
            self.assertTrue(self.connection.stop("base", 3.0))
            self.assertTrue(self.connection.stop("head", 3.0))
            self.connection.release(3.0)
            self.connection.close(3.0)
        self.assertEqual(stops, ["lease", "lease"])

    def test_failed_stop_does_not_suppress_retry(self) -> None:
        console = Mock(side_effect=[RobotError("failed"), {"ok": True}])
        self.connection._console_client = console
        with self.assertRaises(RobotError):
            self.connection.stop("base", 3.0)
        self.assertTrue(self.connection.stop("head", 3.0))
        self.assertEqual(console.call_count, 2)

    def test_emergency_maps_to_console_estop(self) -> None:
        console: list = []

        def fake_console(path, method, token, body=None):
            console.append(path)
            return {"ok": True}

        self.connection._console_client = fake_console
        self.connection.emergency(3.0)
        self.assertEqual(console, ["estop"])

    def test_commands_map_to_sdk_calls(self) -> None:
        sdk = self.sdk
        stubs = {}
        for tag, key in (("LeftArmControllerStub", "left_arm"),
                         ("RightArmControllerStub", "right_arm"),
                         ("LeftGripperControllerStub", "left_gripper"),
                         ("RightGripperControllerStub", "right_gripper"),
                         ("LiftControllerStub", "lift"), ("HeadControllerStub", "head"),
                         ("ChassisControllerStub", "chassis")):
            stub = getattr(sdk, tag)(None)
            stubs[key] = stub
        stubs["left_arm"].reply("set_joint_positions", FakeExecutionResult())
        stubs["left_gripper"].reply("set_position", FakeExecutionResult())
        stubs["lift"].reply("set_lift_position", FakeExecutionResult())
        stubs["head"].reply("set_pose", FakeExecutionResult())
        stubs["chassis"].reply("set_control_mode", FakeExecutionResult())
        stubs["chassis"].reply("move_to_relative_position", FakeExecutionResult())
        self.connection._stubs = stubs
        self.connection.move_joint("left", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), 3.0)
        self.connection.set_gripper("left", 0.3, 3.0)
        self.connection.set_lift(0.9, 3.0)
        self.connection.set_head(0.1, -0.2, 3.0)
        self.connection.move_base(0.5, 0.1, 3.0)
        methods = [c[1] for c in stubs["left_arm"].calls]
        self.assertEqual(methods, ["set_joint_positions"])
        self.assertEqual(stubs["lift"].calls[0][1], "set_lift_position")
        self.assertEqual(stubs["head"].calls[0][1], "set_pose")
        self.assertEqual([c[1] for c in stubs["chassis"].calls],
                         ["set_control_mode", "move_to_relative_position"])

    def test_command_rejection_raises(self) -> None:
        sdk = self.sdk
        arm = sdk.LeftArmControllerStub(None)
        arm.reply("set_joint_positions", FakeExecutionResult(is_success=False))
        self.connection._stubs["left_arm"] = arm
        with self.assertRaisesRegex(RobotError, "joint_command_rejected"):
            self.connection.move_joint("left", (0, 0, 0, 0, 0, 0), 3.0)

    def test_base_mode_switch_uses_the_same_deadline_as_motion(self) -> None:
        chassis = Mock()
        self.connection._stubs["chassis"] = chassis
        self.connection._clock = Mock(side_effect=[100.0, 103.0, 104.0, 105.0])
        with self.assertRaisesRegex(RobotError, "deadline"):
            self.connection.move_base(0.5, 0, 3.0)
        chassis.move_to_relative_position.assert_not_called()
        self.connection.move_base(0.5, 0, 3.0)
        self.assertEqual(chassis.move_to_relative_position.call_args.kwargs["timeout"], 2.0)

    def test_stop_during_mode_switch_blocks_base_motion(self) -> None:
        chassis = Mock()
        self.connection._stubs["chassis"] = chassis
        self.connection._console_client = Mock(return_value={"ok": True})
        chassis.set_control_mode.side_effect = lambda *a, **kw: self.connection.stop("base", 1.0)
        with self.assertRaisesRegex(RobotError, "action_interrupted"):
            self.connection.move_base(0.5, 0, 3.0)
        chassis.move_to_relative_position.assert_not_called()

    def test_unconfirmed_stop_also_blocks_base_motion(self) -> None:
        chassis = Mock()
        self.connection._stubs["chassis"] = chassis
        self.connection._console_client = Mock(side_effect=RobotError("stop_failed"))
        with self.assertRaisesRegex(RobotError, "stop_failed"):
            self.connection.stop("base", 1.0)
        with self.assertRaisesRegex(RobotError, "action_interrupted"):
            self.connection.move_base(0.5, 0, 3.0)
        chassis.set_control_mode.assert_not_called()

    def test_read_frame_rgb_and_depth(self) -> None:
        sdk = self.sdk
        camera = sdk.HeadCameraStub(None)
        header = FakeHeader(frame_id="head_optical",
                            stamp=FakeStamp(sec=1000, nanosec=500000000))
        camera.reply("get_rgb_image", FakeImage(data=b"\xff" * 12,
                                                format="rgb", header=header))
        camera.reply("get_depth_image", FakeImage(data=b"\x00" * 20,
                                                  format="depth", header=FakeHeader()))
        self.connection._stubs["head_camera"] = camera
        rgb = self.connection.read_frame("head_rgb", 3.0)
        self.assertEqual(rgb.encoding, "rgb8")
        self.assertEqual(rgb.time_source, "device")
        self.assertAlmostEqual(rgb.timestamp_s, 1000.5)
        depth = self.connection.read_frame("head_depth", 3.0)
        self.assertEqual(depth.encoding, "depth_f32le_m")
        self.assertEqual(depth.time_source, "host_receive")
        self.assertEqual(depth.shape, (2, 2))

    def test_unknown_frame_source_raises(self) -> None:
        self.connection._stubs["head_camera"] = FakeStub("head_camera", [])
        with self.assertRaisesRegex(RobotError, "unknown_frame_source"):
            self.connection.read_frame("nose_rgb", 3.0)

    def test_close_is_safe_after_partial_setup(self) -> None:
        self.connection.close(3.0)
        self.assertIsNone(self.connection._channel)
        with self.assertRaisesRegex(RobotError, "not_connected"):
            self.connection.read_state(3.0)


if __name__ == "__main__":
    unittest.main()
