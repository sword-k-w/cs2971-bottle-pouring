"""Read-only X1 observations for VLA inference. Does not acquire control or send motion."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from math import asin, atan2, hypot, isfinite
from types import SimpleNamespace
from typing import Any

from controller.models.vla import CAMERAS, WallOssError, validate_observation


def _timestamp(message: Any) -> float:
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    if (stamp is None or type(getattr(stamp, "sec", None)) is not int or type(getattr(stamp, "nanosec", None)) is not int
            or not 0 <= stamp.nanosec < 1_000_000_000):
        raise WallOssError("Missing or invalid X1 device timestamp")
    seconds = stamp.sec + stamp.nanosec / 1e9
    if not isfinite(seconds) or seconds <= 0:
        raise WallOssError("Invalid X1 device timestamp")
    return seconds


def _arm_state(side: str, stamped: Any, grip: Any) -> dict[str, Any]:
    if stamped.header.frame_id != f"{side}_arm_neutral":
        raise WallOssError(f"Unexpected {side} end-effector frame")
    pose = stamped.pose
    if pose is None or pose.position is None or pose.orientation is None:
        raise WallOssError(f"Missing {side} end pose")
    p, q = pose.position, pose.orientation
    norm = hypot(q.x, q.y, q.z, q.w)
    if not 0.999 <= norm <= 1.001:
        raise WallOssError(f"Invalid {side} end-effector quaternion")
    x, y, z, w = (v / norm for v in (q.x, q.y, q.z, q.w))
    return {
        "position": [p.x, p.y, p.z],
        "rotation_rpy": [
            atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
            asin(max(-1.0, min(1.0, 2*(w*y-z*x)))),
            atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
        ],
        "gripper": grip.position,
    }


def capture_observation(robot: Any, *, max_skew_s: float = 0.1, attempts: int = 3,
                        timeout_s: float = 5.0) -> dict[str, Any]:
    """Sample a borrowed SDK connection. Retry complete rounds on timestamp skew only."""
    if (not isfinite(max_skew_s) or max_skew_s <= 0 or type(attempts) is not int
            or attempts < 1 or not isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("Invalid X1 capture limits")
    readers = {
        "front": robot.head_camera.get_rgb_image,
        "left_wrist": robot.left_arm_camera.get_raw_image,
        "right_wrist": robot.right_arm_camera.get_raw_image,
        "left_ee": robot.left_arm.get_end_pose,
        "right_ee": robot.right_arm.get_end_pose,
        "left_grip": robot.left_gripper.get_position,
        "right_grip": robot.right_gripper.get_position,
    }
    with ThreadPoolExecutor(max_workers=len(readers)) as pool:
        for _ in range(attempts):
            pending = {k: pool.submit(read, timeout=timeout_s) for k, read in readers.items()}
            messages = {k: future.result() for k, future in pending.items()}
            times = {k: _timestamp(msg) for k, msg in messages.items()}
            skew = max(times.values()) - min(times.values())
            if skew <= max_skew_s:
                break
        else:
            raise WallOssError(f"X1 observation spans {skew:.3f}s, limit {max_skew_s:.3f}s")
    observation = validate_observation({
        "images": {k: bytes(messages[k].data) for k in CAMERAS},
        "state": {f"{s}_ee": _arm_state(s, messages[f"{s}_ee"], messages[f"{s}_grip"])
                  for s in ("left", "right")},
    })
    observation["images"] = {k: base64.b64encode(v).decode("ascii")
                             for k, v in observation["images"].items()}
    observation["timestamps_s"] = times
    return observation


def capture_from_server(server: str) -> dict[str, Any]:
    """Standalone capture with read-only gRPC stubs and a scoped channel."""
    import grpc
    from x2robot import sdk

    try:
        return _capture_grpc(server, grpc, sdk)
    except grpc.RpcError as exc:
        raise WallOssError(f"X1 capture failed ({exc.code().name})") from None


def _capture_grpc(server: str, grpc: Any, sdk: Any) -> dict[str, Any]:
    with grpc.insecure_channel(server, options=(
        ("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0),
        ("grpc.max_receive_message_length", 16 * 1024 * 1024),
    )) as channel:
        model = sdk.SystemStub(channel).get_model_type(timeout=5).model_type
        if sdk.RobotModelType(model).name != "EX001":
            raise WallOssError("Expected X1 Pro EX001")
        return capture_observation(SimpleNamespace(
            head_camera=sdk.HeadCameraStub(channel),
            left_arm_camera=sdk.LeftArmCameraStub(channel),
            right_arm_camera=sdk.RightArmCameraStub(channel),
            left_arm=sdk.LeftArmControllerStub(channel),
            right_arm=sdk.RightArmControllerStub(channel),
            left_gripper=sdk.LeftGripperControllerStub(channel),
            right_gripper=sdk.RightGripperControllerStub(channel),
        ))
