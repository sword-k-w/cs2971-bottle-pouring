"""X1Connection over the vendor SDK and the onboard console.

API names come from offline introspection of the installed x2robot 1.1.2 wheel,
the team's read-only snapshot script and the pouring control helpers. Every
behavioral assumption is marked ``[VERIFY]`` and stays a real-machine
verification item; this module is **never executed without real-machine
authorization** and never imports grpc or x2robot until a connection is built.

Mapping summary (see each method):
- connect    -> grpc channel + read-only stubs + x2robot.connect + model check
- read_state -> RobotStatusStub.get_robot_status plus the requested device
                getters (joints, lift, head, odom), converted to the archive
                round format
- read_frame -> HeadCameraStub / arm camera stubs + JPEG/depth decode
- acquire    -> onboard console lease (HTTP) + work mode + joint-position mode
- heartbeat  -> console control/heartbeat with the lease token
- pose jobs  -> console arms and lift-head pages, joints and lift under that same lease
- stop       -> console stop-motion request (/api/stop), deduplicated across
                devices; the vendor emergency stop latches at the firmware and
                is a separate last resort (emergency())
- recover    -> recovery-only console lease + /api/recover, falling back to the
                whole-robot enable /api/motors/recover (verified on site)
- commands   -> set_joint_positions / set_position / set_lift_position /
                set_pose / set_control_mode + move_to_relative_position
- release    -> console control/release; [VERIFY] work-mode hand-back
- close      -> channel and robot teardown, safe after partial setup
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Collection, Mapping
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException, HTTPResponse
from math import isfinite, radians
from socket import socket
from threading import Event, Lock
from time import monotonic, sleep
from typing import Any, Literal

from ._checks import finite, text
from .errors import ConsoleJointConflict, ConsolePose502, ConsoleReadError, RobotError, RobotTimeout
from .feedback import SensorFrame
from .results import Device
from .types import Vector3

ConsoleCall = Callable[[str, str, str | None, dict[str, Any] | None], dict[str, Any]]

# The console only refreshes its SDK-link flag when polled: after an idle gap
# the first /api/status GET returns a stale connected=False and the next one
# reports the real state (verified on the real robot, 2026-12-21). acquire()
# rechecks at most this many times, this many seconds apart.
_STATUS_POLL_TRIES = 5
_STATUS_POLL_S = 1.0
# The console's acquire handler also reads RobotStatus itself and fails with
# "previous read still pending; no duplicate sent" while an earlier status
# read is in flight (seen on the real robot). Retry the POST briefly.
_ACQUIRE_TRIES = 3
_ACQUIRE_RETRY_S = 1.0
# Optional read_state sources beyond the always-required robot status report.
_STATE_DEVICES = {
    "joints": ("state", "get_all_joint_states"),
    "lift": ("lift", "get_lift_position"),
    "head": ("head", "get_pose"),
    "odom": ("chassis", "get_odometry"),
}


def _read_error_category(response: HTTPResponse, sock: socket | None) -> str:
    # This one-shot connection closes immediately. Never wait for an error body
    # during a drive or copy arbitrary server text into the task log.
    if sock is None:
        return "unknown"
    try:
        sock.setblocking(False)
        data = (response.read1(2048) or b"").lower()
    except (HTTPException, OSError, ValueError):
        return "unknown"
    for marker, category in (
        (b"previous read still pending", "read_pending"),
        (b"deadline_exceeded", "deadline_exceeded"),
        (b"deadline exceeded", "deadline_exceeded"),
        (b"resource_exhausted", "resource_exhausted"),
        (b"connection refused", "connection_refused"),
        (b"unavailable", "unavailable"),
        (b"timed out", "timeout"),
        (b"timeout", "timeout"),
    ):
        if marker in data:
            return category
    return "unknown"


def _as_json(msg: Any) -> dict[str, Any]:
    """Convert one SDK reply into the dict shape the offline adapter parses."""
    if dataclasses.is_dataclass(msg):
        return dataclasses.asdict(msg)  # type: ignore[arg-type]
    if isinstance(msg, Mapping):
        return dict(msg)
    raise RobotError("unexpected_sdk_message")


class X1SdkConnection:
    """Live X1Connection. Build only on the real host, under authorization."""

    def __init__(self, server: str, *, console_port: int = 8088, console: ConsoleCall | None = None,
                 sdk: Any = None, grpc: Any = None, x2robot: Any = None, cv2: Any = None,
                 numpy: Any = None, clock: Callable[[], float] = monotonic,
                 sleep: Callable[[float], None] = sleep,
                 clock_id: str = "x1") -> None:
        text(server, "server")
        if type(console_port) is not int or console_port <= 0:
            raise ValueError("Expected a console port")
        self._endpoint = server.replace("x2://", "").rstrip("/")
        self._console_host = self._endpoint.split(":")[0]
        self._console_port = console_port
        self._console_client = console
        self._clock_id = clock_id
        self._clock = clock
        self._sleep = sleep
        self._sdk, self._grpc, self._x2robot = sdk, grpc, x2robot
        self._cv2, self._numpy = cv2, numpy
        self._channel: Any = None
        self._stubs: dict[str, Any] = {}
        self._robot: Any = None
        self._token: str | None = None
        self._stop_lock = Lock()
        self._stop_requested = Event()
        self._stop_sent = False
        self._status_lock = Lock()
        self.last_status_read: tuple[float, float | None] | None = None

    # -- session -----------------------------------------------------------

    def connect(self, timeout_s: float) -> None:
        sdk, grpc = self._load_modules()
        self._channel = grpc.insecure_channel(self._endpoint, options=(
            ("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0),
            ("grpc.max_receive_message_length", 16 * 1024 * 1024),
        ))
        channel = self._channel
        self._stubs = {
            "system": sdk.SystemStub(channel),
            "status": sdk.RobotStatusStub(channel),
            "state": sdk.StateStub(channel),
            "lift": sdk.LiftControllerStub(channel),
            "head": sdk.HeadControllerStub(channel),
            "chassis": sdk.ChassisControllerStub(channel),
            "left_arm": sdk.LeftArmControllerStub(channel),
            "right_arm": sdk.RightArmControllerStub(channel),
            "left_gripper": sdk.LeftGripperControllerStub(channel),
            "right_gripper": sdk.RightGripperControllerStub(channel),
            "robot_control": sdk.RobotControlStub(channel),
            "head_camera": sdk.HeadCameraStub(channel),
            "left_camera": sdk.LeftArmCameraStub(channel),
            "right_camera": sdk.RightArmCameraStub(channel),
        }
        robot = self._x2robot.connect(f"x2://{self._endpoint}")
        model = sdk.RobotModelType(self._stubs["system"].get_model_type(timeout=timeout_s).model_type).name
        if model != "EX001":
            raise RobotError("unexpected_model")
        self._robot = robot

    def _load_modules(self) -> tuple[Any, Any]:
        sdk, grpc = self._sdk, self._grpc
        if sdk is None or grpc is None:
            import grpc as grpc_mod  # type: ignore[import-untyped]
            import x2robot.sdk as sdk_mod  # type: ignore[import-not-found]
            sdk = sdk or sdk_mod
            grpc = grpc or grpc_mod
        if self._x2robot is None:
            import x2robot as x2_mod  # type: ignore[import-not-found]
            self._x2robot = x2_mod
        return sdk, grpc

    def close(self, timeout_s: float) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
        robot_close = getattr(self._robot, "close", None) if self._robot is not None else None
        if callable(robot_close):
            robot_close()
        self._robot = None
        self._stubs = {}
        self._token = None

    # -- feedback ----------------------------------------------------------

    def _reading(self, getter: Any, timeout_s: float) -> dict[str, Any]:
        started = self._clock()
        msg = getter(timeout=timeout_s)
        received = self._clock()
        return {"start": started, "received": received,
                "ms": round((received - started) * 1000, 2), "msg": _as_json(msg)}

    def read_lift_pair(self, timeout_s: float) -> dict[str, dict[str, Any]]:
        """Read the two lift sources back to back under one remaining I/O budget."""
        if not self._stubs:
            raise RobotError("not_connected")
        end = self._clock() + timeout_s
        joints = self._reading(self._stubs["state"].get_all_joint_states, timeout_s)
        remaining = end - self._clock()
        if remaining <= 0:
            raise RobotTimeout("lift_pair_timeout")
        lift = self._reading(self._stubs["lift"].get_lift_position, remaining)
        if self._clock() >= end:
            raise RobotTimeout("lift_pair_timeout")
        return {"joints": joints, "lift": lift}

    @contextmanager
    def _status_budget(self, timeout_s: float):
        """Serialize SDK supervision and the route's console RobotStatus RPC.

        Both require a new reading. Queueing consumes the caller's existing
        budget. Never put stop, heartbeat or motion writes behind this lock.
        """
        started = self._clock()
        if not self._status_lock.acquire(timeout=timeout_s):
            raise TimeoutError("RobotStatus query busy")
        try:
            remaining = timeout_s - (self._clock() - started)
            if remaining <= 0:
                raise TimeoutError("RobotStatus query busy")
            yield remaining
        finally:
            self._status_lock.release()

    def read_state(self, timeout_s: float,
                   devices: Collection[str] | None = None) -> Mapping[str, Mapping]:
        sdk, _ = self._load_modules()
        stubs = self._stubs
        if not stubs:
            raise RobotError("not_connected")
        if devices is None:
            devices = tuple(_STATE_DEVICES)
        unknown = set(devices) - set(_STATE_DEVICES) - {"start"}
        if unknown:
            raise RobotError(f"unknown_state_devices:{','.join(sorted(unknown))}")
        with self._status_budget(timeout_s) as remaining:
            started = self._clock()
            self.last_status_read = (started, None)
            try:
                reply = stubs["status"].get_robot_status(sdk.GetRobotStatusRequest(fields=[]), timeout=remaining)
            finally:
                self.last_status_read = (started, self._clock())
        status = json.loads(reply.json)
        # The robot status report is always required; the caller selects the
        # remaining devices so chassis-only rounds stay light.
        round_data: dict[str, Mapping] = {
            "start": {"start": self._clock(), "received": self._clock(), "ms": 0.0,
                      "msg": status},
        }
        for name in devices:
            if name == "start":
                continue  # always read above; listing it only marks it fresh
            stub_key, method = _STATE_DEVICES[name]
            round_data[name] = self._reading(getattr(stubs[stub_key], method), timeout_s)
        return round_data

    def read_frame(self, source: str, timeout_s: float) -> SensorFrame:
        stubs = self._stubs
        if not stubs:
            raise RobotError("not_connected")
        getters = {
            "head_rgb": ("head_camera", "get_rgb_image"),
            "head_depth": ("head_camera", "get_depth_image"),
            "left_wrist_rgb": ("left_camera", "get_raw_image"),
            "right_wrist_rgb": ("right_camera", "get_raw_image"),
        }
        entry = getters.get(source)
        if entry is None:
            raise RobotError("unknown_frame_source")
        stub_key, method = entry
        stub = stubs.get(stub_key)
        if stub is None:
            raise RobotError("not_connected")
        msg = getattr(stub, method)(timeout=timeout_s)
        cv2, numpy = self._cv2, self._numpy
        if cv2 is None or numpy is None:
            import cv2 as cv2_mod  # type: ignore[import-not-found]
            import numpy as numpy_mod  # type: ignore[import-not-found]
            cv2 = cv2 or cv2_mod
            numpy = numpy or numpy_mod
        data = bytes(msg.data)
        is_depth = "depth" in (getattr(msg, "format", "") or "").lower()
        if is_depth:
            data = data[12:]  # 12-byte vendor header, per the team's decoder
        frame = cv2.imdecode(numpy.frombuffer(data, numpy.uint8),
                             cv2.IMREAD_UNCHANGED if is_depth else cv2.IMREAD_COLOR)
        if frame is None:
            raise RobotError("frame_decode_failed")
        if is_depth:
            # [VERIFY] millimeter-to-meter assumption from the team's decoder.
            packed = (frame.astype(numpy.float32) / 1000.0).tobytes()
            encoding, shape = "depth_f32le_m", tuple(frame.shape[:2])
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            packed = rgb.tobytes()
            encoding, shape = "rgb8", tuple(rgb.shape)
        header = getattr(msg, "header", None)
        stamp = getattr(header, "stamp", None) if header is not None else None
        sec = getattr(stamp, "sec", None)
        time_source: Literal["device", "host_receive"]
        if isinstance(sec, (int, float)) and isfinite(sec):
            timestamp = float(sec) + getattr(stamp, "nanosec", 0) / 1e9
            time_source = "device"
        else:
            timestamp, time_source = self._clock(), "host_receive"
        frame_id = getattr(header, "frame_id", None) or source
        return SensorFrame(source, frame_id, timestamp, time_source, self._clock_id,
                           encoding, shape, packed)

    # -- ownership ---------------------------------------------------------

    def acquire(self, timeout_s: float) -> None:
        status = self._console("status", "GET")
        # Mirror the team's ConsoleLease.available() preconditions. The
        # console returns a stale disconnected flag after an idle gap (see
        # _STATUS_POLL_TRIES), so recheck before trusting connected=False.
        for _ in range(_STATUS_POLL_TRIES):
            if status.get("connected") is True:
                break
            self._sleep(_STATUS_POLL_S)
            status = self._console("status", "GET")
        blocked = []
        for field, required in (("connected", True), ("owned", False), ("estopped", False)):
            if status.get(field) is not required:
                value = status.get(field)
                blocked.append(f"{field}={value if type(value) is bool else 'unknown'}")
        blocked.extend(key for key in ("fault", "recovery_only") if status.get(key))
        if (status.get("drive") or {}).get("active"):
            blocked.append("drive.active")
        job = (status.get("job") or {}).get("state")
        if job in ("pending", "running"):
            blocked.append(f"job={job}")
        if blocked:
            raise RobotError("console_unavailable " + ", ".join(blocked))
        result: dict[str, Any] = {}
        for attempt in range(_ACQUIRE_TRIES):
            try:
                result = self._console("control/acquire", "POST")
                break
            except RobotError:
                if attempt + 1 >= _ACQUIRE_TRIES:
                    raise
                self._sleep(_ACQUIRE_RETRY_S)
        token = result.get("token")
        if not token or not isinstance(token, str):
            raise RobotError("console_lease_denied")
        try:
            if result.get("recovery_only"):
                raise RobotError("console_recovery_only")
            sdk, _ = self._load_modules()
            mode = self._stubs["system"].set_work_mode(
                sdk.RobotModeParam(mode=sdk.RobotWorkMode.SDK), timeout=timeout_s)
            self._check(mode, "work_mode_switch")
            manipulator = self._stubs["robot_control"].set_manipulator_control_mode(
                sdk.ManipulatorControlModeParam(
                    mode=sdk.ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS),
                timeout=timeout_s)
            self._check(manipulator, "joint_mode_switch")
        except BaseException:
            self._console("control/release", "POST", token)
            raise
        # A stop ends one supervised lease. Reconnecting the same wrapper
        # must not carry that lease's deduplication into the next task.
        with self._stop_lock:
            self._token = token
            self._stop_requested = Event()
            self._stop_sent = False

    def acquire_route(self, timeout_s: float) -> None:
        """Reclaim only the console after a stationary handoff. Never repeat a POST."""
        if self._token is not None or self._stop_requested.is_set():
            raise RobotError("invalid_route_acquisition")
        result = self._console("control/acquire", "POST", timeout_s=timeout_s)
        token = result.get("token")
        if not isinstance(token, str) or not token:
            raise RobotError("console_lease_denied")
        self._token = token
        if result.get("recovery_only") or self._stop_requested.is_set():
            raise RobotError("route_lease_unavailable")

    def release_route(self, timeout_s: float) -> None:
        token = self._console_token()
        try:
            self._console("control/release", "POST", token, timeout_s=timeout_s)
        finally:
            # A lost acknowledgement must not trigger a duplicate release during teardown.
            self._token = None

    def route_request(self, path: str, body: dict | None, timeout_s: float) -> dict:
        """No arbitrary RPC, direct driving, work-mode changes or access to lease tokens."""
        key = body.get("key") if path == "rpc" and body else None
        if path in ("status", "status?page=arms", "status?page=lift-head") and body is None:
            pass
        elif key in ("RobotStatus/GetRobotStatus", "ChassisController/GetOdometry", "Navigation/GetMapList"):
            if body != {"key": key, "data": {}}:
                raise RobotError("invalid_route_query")
            if key == "RobotStatus/GetRobotStatus":
                with self._status_budget(timeout_s) as remaining:
                    return self._console("rpc", "POST", self._token, body=body, timeout_s=remaining)
        elif key == "Navigation/StartLocalization" and body is not None:
            self._console_token()
            data = body.get("data", {})
            if not data.get("map_name") or data.get("use_init_pose") is not False or len(data) != 2:
                raise RobotError("invalid_localization_request")
        elif path in ("control/heartbeat", "stop") and body == {}:
            self._console_token()
        else:
            raise RobotError("unsupported_route_request")
        return self._console(path, "GET" if body is None else "POST", self._token,
                             body=body, timeout_s=timeout_s)

    def heartbeat(self, timeout_s: float) -> None:
        self._console("control/heartbeat", "POST", self._token)

    def recover(self, timeout_s: float) -> None:
        """Clear a latched emergency stop under a recovery-only console lease.

        Verified on the real robot: the SDK-level recovery RPC is rejected by
        the firmware; the console's whole-robot enable (motors/recover with an
        explicit scope confirmation) restores the controllers instead.
        """
        result = self._console("control/acquire", "POST")
        token = result.get("token")
        if not token or not isinstance(token, str):
            raise RobotError("console_lease_denied")
        self._token = token
        try:
            try:
                self._console("recover", "POST", token)
            except RobotError:
                pass  # firmware-level rejection; the whole-robot flow below restores
            if self._console_estopped():
                self._console("motors/recover", "POST", token,
                              body={"confirmed_scope": "whole_robot"})
            if self._console_estopped():
                raise RobotError("recovery_incomplete")
        finally:
            self._console("control/release", "POST", token)
            self._token = None

    def _console_estopped(self) -> bool:
        try:
            status = self._console("status", "GET")
        except RobotError:
            return True
        return status.get("estopped") is True

    def release(self, timeout_s: float) -> None:
        if self._token is not None:
            self._console("control/release", "POST", self._token)
            self._token = None
        # [VERIFY] no work-mode hand-back call is confirmed yet.

    # -- commands ----------------------------------------------------------

    def stop(self, device: Device, timeout_s: float) -> bool:
        # The console's regular stop-motion request. The vendor emergency stop
        # latches at the firmware level and needs the whole-robot enable flow,
        # so it stays a separate last resort (see emergency()).
        requested = self._stop_requested
        requested.set()
        with self._stop_lock:
            if requested is not self._stop_requested:
                return False  # A delayed worker cannot act on a newer lease.
            if self._stop_sent:
                return True
            self._console("stop", "POST", self._token, timeout_s=timeout_s)
            self._stop_sent = True
            return True

    def emergency(self, timeout_s: float) -> None:
        """Vendor emergency stop via the console. Latches until on-site recovery."""
        self._stop_requested.set()
        self._console("estop", "POST", self._token, timeout_s=timeout_s)

    def _console_token(self) -> str:
        token = self._token
        if not token or self._stop_requested.is_set():
            raise RobotError("inactive_console_lease")
        return token

    def arm_status(self, timeout_s: float) -> dict[str, Any]:
        return self._console("status?page=arms", "GET", self._console_token(), timeout_s=timeout_s)

    def lift_status(self, timeout_s: float) -> dict[str, Any]:
        return self._console("status?page=lift-head", "GET", self._console_token(), timeout_s=timeout_s)

    def chassis_status(self, timeout_s: float) -> dict[str, Any]:
        return self._console("status?page=chassis", "GET", self._console_token(), timeout_s=timeout_s)

    def arm_joint_states(self, side: str, timeout_s: float) -> Any:
        self._console_token()
        if side not in ("left", "right"):
            raise RobotError("invalid_pose_side")
        return self._stubs[side+"_arm"].get_joint_states(timeout=timeout_s)

    def camera_reply(self, method: str, timeout_s: float) -> dict[str, Any]:
        if method not in ("HeadCamera/GetRGBImage", "HeadCamera/GetDepthImage",
                          "LeftArmCamera/GetRawImage", "RightArmCamera/GetRawImage"):
            raise RobotError("unknown_camera_method")
        return self._console("rpc", "POST", self._console_token(),
                             {"key": method, "data": {}}, timeout_s=timeout_s)

    def submit_pose(self, side: str, xyz: tuple[float, ...], rpy: tuple[float, ...],
                    timeout_s: float) -> dict[str, Any]:
        body = {"side": side, "frame": side + "_arm_neutral", "execution": "single_arm_ik",
                "xyz": list(xyz), "rpy": list(rpy), "speed": .025, "angular_speed": radians(10)}
        return self._console("pose", "POST", self._console_token(), body, timeout_s=timeout_s)

    def submit_gripper(self, side: str, target: float, speed: float,
                       timeout_s: float) -> dict[str, Any]:
        return self._console("gripper", "POST", self._console_token(),
                             {"side": side, "target": target, "speed": speed}, timeout_s=timeout_s)

    def submit_joints(self, side: str, positions: tuple[float, ...], speed: float,
                      timeout_s: float) -> dict[str, Any]:
        """Submit once. Only an explicit conflict is safe to handle as a refusal."""
        body = {"side": side, "targets": [list(positions)], "speed": speed}
        return self._console("joints", "POST", self._console_token(), body, timeout_s=timeout_s)

    def submit_joint_home(self, side: str, timeout_s: float) -> dict[str, Any]:
        # The console's single-arm home action uses the plural "sides" field.
        body = {"sides": [side], "targets": [[0.0] * 6], "speed": radians(5)}
        return self._console("joints", "POST", self._console_token(), body, timeout_s=timeout_s)

    def submit_lift(self, height_m: float, timeout_s: float) -> dict[str, Any]:
        body = {"target": height_m, "speed": 0.05}
        return self._console("lift", "POST", self._console_token(), body, timeout_s=timeout_s)

    def move_joint(self, side: str, positions: tuple[float, ...], timeout_s: float) -> None:
        sdk, _ = self._load_modules()
        arm = self._stubs["left_arm" if side == "left" else "right_arm"]
        result = arm.set_joint_positions(sdk.JointPositions(positions=list(positions)),
                                         timeout=timeout_s)
        self._check(result, "joint_command_rejected")

    def set_gripper(self, side: str, opening_rad: float, timeout_s: float) -> None:
        # [VERIFY] the SDK position range (0..4.5) and its unit against the
        # public opening_rad.
        finite(opening_rad, "opening_rad")
        sdk, _ = self._load_modules()
        gripper = self._stubs["left_gripper" if side == "left" else "right_gripper"]
        result = gripper.set_position(sdk.GripperPosition(position=opening_rad), timeout=timeout_s)
        self._check(result, "gripper_command_rejected")

    def set_lift(self, height_m: float, timeout_s: float) -> None:
        finite(height_m, "height_m")
        sdk, _ = self._load_modules()
        result = self._stubs["lift"].set_lift_position(sdk.LiftPosition(position=height_m),
                                                       timeout=timeout_s)
        self._check(result, "lift_command_rejected")

    def set_head(self, yaw_rad: float, pitch_rad: float, timeout_s: float) -> None:
        # Verified on the real robot: the SDK head pose takes radians.
        finite(yaw_rad, "yaw_rad")
        finite(pitch_rad, "pitch_rad")
        sdk, _ = self._load_modules()
        result = self._stubs["head"].set_pose(
            sdk.HeadPose(pitch=pitch_rad, yaw=yaw_rad), timeout=timeout_s)
        self._check(result, "head_command_rejected")

    def velocity_base(self, kind: Literal["sdk", "console"], *, check: Callable[[], None]):
        """Bind one experimental transport to this lease, without changing modes.

        The supervising action must check its session/deadline, planner state,
        payload and safety feedback. No transport is selected automatically.
        """
        from .base_velocity import ConsoleVelocityBase, SdkVelocityBase

        token = self._token

        def authorized():
            check()
            with self._stop_lock:
                if not token or token != self._token or self._stop_sent:
                    raise RobotError("velocity_without_control")

        def request(path, body, timeout):
            if not token or token != self._token:
                raise RobotError("velocity_lease_changed")
            return self._console(path, "GET" if body is None else "POST", token,
                                 body=body, timeout_s=timeout)

        authorized()
        if kind == "console":
            return ConsoleVelocityBase(request, authorized, clock=self._clock)
        if kind == "sdk":
            sdk, _ = self._load_modules()
            return SdkVelocityBase(request, authorized, chassis=self._stubs["chassis"],
                                   sdk=sdk, clock=self._clock)
        raise ValueError("Unknown velocity transport")

    def start_route(self, points: tuple[Vector3, ...], timeout_s: float) -> None:
        """Submit a whole demonstration as one robot-relative odometry chunk."""
        sdk, _ = self._load_modules()
        chassis = self._stubs["chassis"]
        if not points or any(len(p) != 3 or not all(map(isfinite, p)) for p in points):
            raise ValueError("invalid_route")
        mode = sdk.CoordinateSystemModeParam(coordinate_system_mode=sdk.CoordinateSystemMode.ODOMETRY)
        path = sdk.ChassisPositionList(chunk_id=0, positions=[
            sdk.ChassisPosition(x=x, y=y, yaw=yaw) for x, y, yaw in points
        ])
        deadline = self._clock() + timeout_s
        for call, args in (
            (chassis.set_trajectory_coord_system_mode, (mode,)),
            (chassis.reset_navigation_chunk_id, ()),
            (chassis.send_relative_pose_based_robot_to_navigation, (path,)),
        ):
            # Never hold the independent stop lock while waiting on an SDK RPC.
            with self._stop_lock:
                if self._stop_sent or not self._token:
                    raise RobotError("route_without_control")
            remaining = deadline - self._clock()
            if remaining <= 0 or call(*args, timeout=remaining).is_success is not True:
                raise RobotError("route_rejected")

    def move_base(self, distance_m: float, angle_rad: float, timeout_s: float) -> None:
        finite(distance_m, "distance_m")
        finite(angle_rad, "angle_rad")
        stop_requested = self._stop_requested
        if stop_requested.is_set():
            raise RobotError("action_interrupted")
        deadline = self._clock() + timeout_s
        sdk, _ = self._load_modules()
        mode = self._stubs["chassis"].set_control_mode(
            sdk.ChassisControlModeParam(mode=sdk.ChassisControlMode.RELATIVE), timeout=timeout_s)
        self._check(mode, "chassis_mode_rejected")
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise RobotTimeout("deadline")
        # A stop request cancels this move even if the console has yet to reply.
        if stop_requested.is_set() or stop_requested is not self._stop_requested:
            raise RobotError("action_interrupted")
        result = self._stubs["chassis"].move_to_relative_position(
            sdk.ChassisPosition(x=distance_m, y=0.0, yaw=angle_rad), timeout=remaining)
        self._check(result, "base_command_rejected")

    # -- internals ---------------------------------------------------------

    def _check(self, result: Any, code: str) -> None:
        if result is False or getattr(result, "is_success", True) is False:
            raise RobotError(code)

    def _console(self, path: str, method: str, token: str | None = None,
                 body: dict[str, Any] | None = None, *, timeout_s: float = 5) -> dict[str, Any]:
        if self._console_client is not None:
            return self._console_client(path, method, token, body)
        connection = HTTPConnection(self._console_host, self._console_port, timeout=timeout_s)
        try:
            headers = {}
            if token:
                headers["x-control-token"] = token
            if method == "POST":
                headers["Content-Type"] = "application/json"
            payload = json.dumps(body).encode() if body is not None else \
                (b"{}" if method == "POST" else None)
            connection.request(method, "/api/" + path, body=payload, headers=headers)
            sock = connection.sock  # getresponse may detach a Connection: close socket.
            response = connection.getresponse()
            if path == "joints" and response.status == 409:
                raise ConsoleJointConflict("console_joints_conflict")
            if path == "pose" and method == "POST" and response.status == 502:
                raise ConsolePose502()
            pose_request = path in ("joints", "lift", "pose", "gripper", "status?page=arms",
                                    "status?page=lift-head", "status?page=chassis")
            if response.status in (502, 503, 504) and (
                (method == "GET" and path.startswith("status")) or
                (path == "rpc" and body and body.get("key") in (
                    "RobotStatus/GetRobotStatus", "ChassisController/GetOdometry", "Navigation/GetMapList"))
            ):
                raise ConsoleReadError(path, response.status, _read_error_category(response, sock))
            if response.status != 200 and not (pose_request and 200 <= response.status < 300):
                raise RobotError(f"console_{path.replace('/', '_')}_failed")
            result = json.loads(response.read())
            if not isinstance(result, dict) or result.get("error") or result.get("ok") is False:
                raise RobotError(f"console_{path.replace('/', '_')}_rejected")
            return result
        finally:
            connection.close()
