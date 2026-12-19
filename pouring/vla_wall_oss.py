"""WALL-OSS public API adapter for bounded pour-pose corrections."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from math import isfinite, sqrt
from typing import Any, Protocol

from .integration import AlignmentRequest, VlaMotionBackend


class WallOssError(RuntimeError):
    """The WALL-OSS request or returned action chunk is unusable."""


class WallOssPredictor(Protocol):
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class WallOssApiClient:
    """One-request synchronous client for the public WALL-OSS MessagePack API."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = "wss://maas-api.x2robot.com/v1/vla",
        timeout_s: float = 60.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("missing WALL_OSS_API_KEY")
        if not endpoint.startswith(("ws://", "wss://")):
            raise ValueError("WALL-OSS endpoint must be WebSocket")
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid WALL-OSS timeout")
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            import msgpack
            import msgpack_numpy
            from websockets.sync.client import connect
        except ImportError as exc:
            raise WallOssError(
                "install websockets>=15,<18 msgpack>=1,<2 msgpack-numpy>=0.4.8,<0.5"
            ) from exc

        def pack(value: Any) -> bytes:
            return msgpack.packb(value, use_bin_type=True, default=msgpack_numpy.encode)

        def unpack(frame: Any) -> dict[str, Any]:
            if not isinstance(frame, bytes):
                raise WallOssError("expected binary MessagePack frame")
            value = msgpack.unpackb(
                frame, raw=False, object_hook=msgpack_numpy.decode
            )
            if not isinstance(value, dict):
                raise WallOssError("WALL-OSS response must be an object")
            return value

        try:
            with connect(
                self.endpoint,
                additional_headers={"Authorization": "Bearer " + self.api_key},
                proxy=None,
                open_timeout=min(30.0, self.timeout_s),
                close_timeout=2,
                max_size=64 * 1024 * 1024,
                ping_interval=None,
                compression=None,
            ) as ws:
                metadata = unpack(ws.recv(timeout=self.timeout_s))
                if "error" in metadata:
                    raise WallOssError(_remote_error(metadata))
                ws.send(pack(payload))
                response = unpack(ws.recv(timeout=self.timeout_s))
        except WallOssError:
            raise
        except Exception as exc:
            raise WallOssError(f"WALL-OSS transport failed: {exc}") from exc
        if "error" in response:
            raise WallOssError(_remote_error(response))
        return response


class WallOssVlaBackend(VlaMotionBackend):
    """Capture, infer, constrain and execute one upright VLA adjustment."""

    def __init__(
        self,
        predictor: WallOssPredictor,
        observe: Callable[[], dict[str, Any]],
        execute: Callable[[dict[str, Any]], bool],
        *,
        embodiment: str = "quanta_x1_pro/gripper-g",
        execute_steps: int = 6,
    ) -> None:
        if not embodiment.startswith("quanta_x1_pro"):
            raise ValueError("expected a Quanta X1 Pro embodiment")
        if not 1 <= execute_steps <= 32:
            raise ValueError("execute_steps must be in 1..32")
        self.predictor = predictor
        self.observe = observe
        self.execute = execute
        self.embodiment = embodiment
        self.execute_steps = execute_steps

    def adjust_pour_pose(self, *, request: AlignmentRequest) -> bool:
        payload = deepcopy(self.observe())
        self._prepare_payload(payload, request)
        response = self.predictor.predict(payload)
        constrained = self._constrain(response, payload, request)
        return self.execute(constrained) is True

    def _prepare_payload(
        self, payload: dict[str, Any], request: AlignmentRequest,
    ) -> None:
        payload["embodiment"] = self.embodiment
        payload["normalization"] = "provided"
        payload["instruction"] = request.instruction
        payload["return_body"] = {
            "car_pose": False,
            "head_pose": False,
            "lift": False,
        }
        observation = payload.get("observation")
        if not isinstance(observation, dict):
            raise WallOssError("missing observation")
        images = observation.get("images")
        state = observation.get("state")
        if not isinstance(images, dict) or any(
            not images.get(name) for name in ("front", "left_wrist", "right_wrist")
        ):
            raise WallOssError("three JPEG camera images are required")
        if not isinstance(state, dict):
            raise WallOssError("missing arm state")
        for arm in ("left_ee", "right_ee"):
            self._validate_state(state.get(arm), arm)

    def _constrain(
        self,
        response: dict[str, Any],
        payload: dict[str, Any],
        request: AlignmentRequest,
    ) -> dict[str, Any]:
        if response.get("embodiment") != self.embodiment:
            raise WallOssError("embodiment mismatch")
        actions = response.get("actions")
        if not isinstance(actions, dict):
            raise WallOssError("missing actions")
        state = payload["observation"]["state"]
        holding = "left_ee" if request.ready.arm == "left" else "right_ee"
        output: dict[str, Any] = {"embodiment": self.embodiment, "actions": {}}
        limit_m = request.max_translation_mm / 1000.0
        for arm in ("left_ee", "right_ee"):
            block = actions.get(arm)
            if not isinstance(block, dict):
                raise WallOssError(f"missing actions.{arm}")
            positions = self._frames(block.get("position"), 3, f"{arm}.position")
            self._frames(block.get("rotation_rpy"), 3, f"{arm}.rotation_rpy")
            self._frames(block.get("gripper"), 1, f"{arm}.gripper")
            current = state[arm]
            base_position = [float(value) for value in current["position"]]
            if arm == holding:
                safe_positions = [
                    _clamp_position(base_position, frame, limit_m)
                    for frame in positions[:self.execute_steps]
                ]
            else:
                safe_positions = [list(base_position) for _ in range(self.execute_steps)]
            output["actions"][arm] = {
                "position": safe_positions,
                "rotation_rpy": [
                    list(map(float, current["rotation_rpy"]))
                    for _ in range(self.execute_steps)
                ],
                "gripper": [float(current["gripper"])] * self.execute_steps,
            }
        return output

    @staticmethod
    def _validate_state(value: Any, name: str) -> None:
        if not isinstance(value, dict):
            raise WallOssError(f"missing state.{name}")
        for key, size in (("position", 3), ("rotation_rpy", 3)):
            vector = value.get(key)
            if (not isinstance(vector, (list, tuple)) or len(vector) != size
                    or not all(_finite_number(item) for item in vector)):
                raise WallOssError(f"invalid state.{name}.{key}")
        if not _finite_number(value.get("gripper")):
            raise WallOssError(f"invalid state.{name}.gripper")

    def _frames(self, value: Any, width: int, name: str) -> list[list[float]]:
        if not isinstance(value, (list, tuple)) or len(value) < self.execute_steps:
            raise WallOssError(f"invalid actions.{name}")
        frames: list[list[float]] = []
        for frame in value:
            vector = [frame] if width == 1 else frame
            if (not isinstance(vector, (list, tuple)) or len(vector) != width
                    or not all(_finite_number(item) for item in vector)):
                raise WallOssError(f"invalid actions.{name}")
            frames.append([float(item) for item in vector])
        return frames


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _clamp_position(origin: list[float], target: list[float], limit_m: float) -> list[float]:
    delta = [float(target[index]) - origin[index] for index in range(3)]
    distance = sqrt(sum(value * value for value in delta))
    if distance <= limit_m or distance == 0:
        return [float(value) for value in target]
    scale = limit_m / distance
    return [origin[index] + delta[index] * scale for index in range(3)]


def _remote_error(response: dict[str, Any]) -> str:
    error = response.get("error")
    if isinstance(error, dict):
        return f"{error.get('code', error.get('type', 'remote_error'))}: {error.get('message', '')}"
    return str(error)
