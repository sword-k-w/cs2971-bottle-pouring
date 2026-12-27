"""WALL-OSS public API adapter for bounded pour-pose corrections."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable
from copy import deepcopy
from math import isfinite, sqrt
from typing import Any, Protocol

from controller.models.vla import Prediction, WallOssError
from controller.models.wall_oss import (
    EMBODIMENT,
    ENDPOINT,
    MODEL_VERSION,
    WallOssClient,
)

from .integration import AlignmentRequest, VlaMotionBackend


class WallOssPredictor(Protocol):
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class WallOssApiClient:
    """Keep the original payload-based interface for pouring callers."""

    def __init__(self, api_key: str, *, endpoint: str = ENDPOINT, timeout_s: float = 60.0,
                 model_version: str = MODEL_VERSION) -> None:
        self._client = WallOssClient(api_key, endpoint=endpoint, timeout_s=timeout_s,
                                     model_version=model_version)

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._client.predict(
            observation=payload["observation"], instruction=payload["instruction"],
            embodiment=payload.get("embodiment", EMBODIMENT),
        ).as_dict()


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
        trace_path: Path | None = None,
    ) -> None:
        if not embodiment.startswith("quanta_x1_pro"):
            raise ValueError("expected a Quanta X1 Pro embodiment")
        if not 1 <= execute_steps <= 32:
            raise ValueError("execute_steps must be in 1..32")
        self.trace_path = trace_path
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
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as trace:
                trace.write(json.dumps({
                    "instruction": request.instruction, "embodiment": self.embodiment,
                    "holding_arm": request.ready.arm, "response": response,
                    "constrained": constrained,
                }, ensure_ascii=False) + "\n")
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
        prediction = Prediction.parse(response, self.embodiment)
        if prediction.valid_rows < self.execute_steps:
            raise WallOssError("Insufficient valid WALL-OSS frames")
        state = payload["observation"]["state"]
        holding = "left_ee" if request.ready.arm == "left" else "right_ee"
        output: dict[str, Any] = {"embodiment": self.embodiment, "actions": {}}
        limit_m = request.max_translation_mm / 1000.0
        for arm, block in (("left_ee", prediction.left_arm), ("right_ee", prediction.right_arm)):
            current = state[arm]
            base_position = [float(value) for value in current["position"]]
            if arm == holding:
                safe_positions = [
                    _clamp_position(base_position, frame, limit_m)
                    for frame in block.positions[:self.execute_steps]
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


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _clamp_position(origin: list[float], target: tuple[float, float, float], limit_m: float) -> list[float]:
    delta = [float(target[index]) - origin[index] for index in range(3)]
    distance = sqrt(sum(value * value for value in delta))
    if distance <= limit_m or distance == 0:
        return [float(value) for value in target]
    scale = limit_m / distance
    return [origin[index] + delta[index] * scale for index in range(3)]
