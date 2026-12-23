"""X1Connection over the vendor SDK and the onboard console.

API names come from offline introspection of the installed x2robot 1.1.2 wheel,
the team's read-only snapshot script and the pouring control helpers. Every
behavioral assumption is marked ``[VERIFY]`` and stays a real-machine
verification item; this module is **never executed without real-machine
authorization** and never imports grpc or x2robot until a connection is built.

Mapping summary (see each method):
- connect    -> grpc channel + read-only stubs + x2robot.connect + model check
- read_state -> RobotStatusStub.get_robot_status, StateStub.get_all_joint_states,
                head/lift/chassis getters, converted to the archive round format
- read_frame -> HeadCameraStub / arm camera stubs + JPEG/depth decode
- acquire    -> onboard console lease (HTTP) + work mode + joint-position mode
- heartbeat  -> console control/heartbeat with the lease token
- stop       -> console stop-motion request (/api/stop), deduplicated across
                devices; the vendor emergency stop latches at the firmware and
                is a separate last resort (emergency())
- recover    -> recovery-only console lease + /api/recover, falling back to the
                whole-robot enable /api/motors/recover (verified on site)
- commands   -> console /api/joints for speed-controlled targets,
                set_joint_positions / set_position / set_lift_position /
                set_pose / set_control_mode + move_to_relative_position
- release    -> console control/release; [VERIFY] work-mode hand-back
- close      -> channel and robot teardown, safe after partial setup
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from http.client import HTTPConnection
from math import degrees, isfinite, radians
from threading import Lock
from time import monotonic
from typing import Any, Literal

from ._checks import finite, text, vector
from .errors import RobotError
from .feedback import SensorFrame
from .results import Device
from .types import Vector3

ConsoleCall = Callable[[str, str, str | None, dict[str, Any] | None], dict[str, Any]]
_JOINT_TRACE = logging.getLogger("robot.joints")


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
        self._sdk, self._grpc, self._x2robot = sdk, grpc, x2robot
        self._cv2, self._numpy = cv2, numpy
        self._channel: Any = None
        self._stubs: dict[str, Any] = {}
        self._robot: Any = None
        self._token: str | None = None
        self._stop_lock = Lock()
        self._stop_sent = False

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

    def read_state(self, timeout_s: float) -> Mapping[str, Mapping]:
        sdk, _ = self._load_modules()
        stubs = self._stubs
        if not stubs:
            raise RobotError("not_connected")

        def call(name: str, getter: Any, args: tuple = ()) -> dict[str, Any]:
            started = self._clock()
            msg = getter(*args, timeout=timeout_s)
            return {"start": started, "received": self._clock(),
                    "ms": round((self._clock() - started) * 1000, 2), "msg": _as_json(msg)}

        status = json.loads(stubs["status"].get_robot_status(
            sdk.GetRobotStatusRequest(fields=[]), timeout=timeout_s).json)
        return {
            "start": {"start": self._clock(), "received": self._clock(), "ms": 0.0,
                      "msg": status},
            "joints": call("joints", stubs["state"].get_all_joint_states),
            "head": call("head", stubs["head"].get_pose),
            "lift": call("lift", stubs["lift"].get_lift_position),
            "odom": call("odom", stubs["chassis"].get_odometry),
        }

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
        # Mirror the team's ConsoleLease.available() preconditions.
        if (status.get("connected") is not True or status.get("owned") is not False
                or status.get("estopped") is not False or status.get("fault")
                or status.get("recovery_only")
                or (status.get("drive") or {}).get("active")
                or (status.get("job") or {}).get("state") in ("pending", "running")):
            raise RobotError("console_unavailable")
        result = self._console("control/acquire", "POST")
        token = result.get("token")
        if not token or not isinstance(token, str):
            raise RobotError("console_lease_denied")
        sdk, _ = self._load_modules()
        try:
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
        self._token = token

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
        with self._stop_lock:
            if self._stop_sent:
                return True
            self._console("stop", "POST", self._token)
            self._stop_sent = True
            return True

    def emergency(self, timeout_s: float) -> None:
        """Vendor emergency stop via the console. Latches until on-site recovery."""
        self._console("estop", "POST", self._token)

    def _joint_status(self, timeout_s: float) -> dict[str, Any]:
        status = self._console("status", "GET", self._token, timeout_s=timeout_s)
        if (status.get("mine") is not True or status.get("estopped") is not False
                or status.get("connected") is not True
                or status.get("fault") or status.get("recovery_only")
                or (status.get("drive") or {}).get("active")):
            raise RobotError("console_control_unavailable")
        return status.get("job") or {}

    def start_joint_job(self, side: str, positions: tuple[float, ...], speed_rad_s: float,
                        timeout_s: float) -> str:
        """Mirror the console's applyJoints. Never retry an ambiguous submission."""
        vector(positions, 6, "positions")
        finite(speed_rad_s, "speed_rad_s")
        if side not in ("left", "right") or not radians(.2) <= speed_rad_s <= radians(17):
            raise RobotError("invalid_joint_job")
        deadline = self._clock() + timeout_s
        previous = self._joint_status(timeout_s)
        if previous.get("state") in ("pending", "running"):
            raise RobotError("console_job_busy")
        with self._stop_lock:
            remaining = deadline - self._clock()
            if not self._token or self._stop_sent or remaining <= 0:
                raise RobotError("console_joint_submission_aborted")
        _JOINT_TRACE.debug("[发送] %s /api/joints 目标°=[%s] 速度=%.1f°/s", side,
                           ", ".join(f"{degrees(q):.3f}" for q in positions), degrees(speed_rad_s))
        reply = self._console("joints", "POST", self._token, body={
            "side": side, "targets": [list(positions)], "speed": speed_rad_s,
        }, timeout_s=remaining)
        job = reply.get("job", reply)
        job_id = reply.get("job_id") or (job.get("id") if isinstance(job, dict) else job)
        # Some console versions only acknowledge submission. Bind to a new job
        # under this exclusive lease, never the previous job's success.
        remaining = deadline - self._clock()
        if not job_id and remaining > 0:
            job = self._joint_status(remaining)
            if job.get("kind") == "joints":
                job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id or job_id == previous.get("id"):
            raise RobotError("console_joint_job_unconfirmed")
        return job_id

    def joint_job_done(self, job_id: str, timeout_s: float) -> bool:
        job = self._joint_status(timeout_s)
        if job.get("id") != job_id or job.get("kind") != "joints":
            raise RobotError("console_joint_job_changed")
        state = job.get("state")
        _JOINT_TRACE.debug("[控制台] 任务=%s 状态=%s 进度=%s", job_id, state, job.get("progress"))
        if state not in ("pending", "running", "succeeded") or job.get("error"):
            _JOINT_TRACE.debug("[控制台] 任务异常 %s", job.get("error"))
            raise RobotError(f"console_joint_job_{state}")
        return state == "succeeded"

    def move_joint(self, side: str, positions: tuple[float, ...], timeout_s: float) -> None:
        sdk, _ = self._load_modules()
        arm = self._stubs["left_arm" if side == "left" else "right_arm"]
        command = sdk.JointPositions(positions=list(positions))
        if _JOINT_TRACE.isEnabledFor(logging.DEBUG):
            _JOINT_TRACE.debug("[发送] %s 目标°=[%s] SDK超时=%.3fs", side,
                               ", ".join(f"{degrees(q):.3f}" for q in positions), timeout_s)
        try:
            result = arm.set_joint_positions(command, timeout=timeout_s)
        except Exception as exc:
            _JOINT_TRACE.debug("[SDK] %s 调用异常 %s %s", side, type(exc).__name__, exc)
            raise
        if _JOINT_TRACE.isEnabledFor(logging.DEBUG):
            _JOINT_TRACE.debug("[SDK] %s is_success=%s error_code=%s error_message=%r", side,
                               getattr(result, "is_success", None), getattr(result, "error_code", None),
                               getattr(result, "error_message", None))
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
        sdk, _ = self._load_modules()
        mode = self._stubs["chassis"].set_control_mode(
            sdk.ChassisControlModeParam(mode=sdk.ChassisControlMode.RELATIVE), timeout=timeout_s)
        self._check(mode, "chassis_mode_rejected")
        result = self._stubs["chassis"].move_to_relative_position(
            sdk.ChassisPosition(x=distance_m, y=0.0, yaw=angle_rad), timeout=timeout_s)
        self._check(result, "base_command_rejected")

    # -- internals ---------------------------------------------------------

    def _check(self, result: Any, code: str) -> None:
        if result is False or getattr(result, "is_success", True) is False:
            raise RobotError(code)

    def _console(self, path: str, method: str, token: str | None = None,
                 body: dict[str, Any] | None = None, *, timeout_s: float = 5.) -> dict[str, Any]:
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
            response = connection.getresponse()
            if response.status != 200 and not (path == "joints" and response.status in (201, 202)):
                raise RobotError(f"console_{path.replace('/', '_')}_failed")
            result = json.loads(response.read())
            if result.get("error") or result.get("ok") is False:
                raise RobotError(f"console_{path.replace('/', '_')}_rejected")
            return result
        finally:
            connection.close()
