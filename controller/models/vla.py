"""Dual-arm observations and absolute end-effector predictions. No SDK or motion."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from typing import Any

from .base import ModelError

CAMERAS = ("front", "left_wrist", "right_wrist")
ARMS = ("left_ee", "right_ee")
Vector = tuple[float, float, float]


class WallOssError(ModelError):
    """An observation, request or prediction cannot be used."""


def number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise WallOssError(f"Expected finite {name}")
    return float(value)


def vector(value: Any, name: str) -> Vector:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise WallOssError(f"Expected three values for {name}")
    x, y, z = (number(v, name) for v in value)
    return x, y, z


def jpeg_bytes(value: object) -> bytes:
    """Accept binary or Base64 JPEG, including X1 camera zero padding after EOI."""
    if isinstance(value, str):
        try:
            value = base64.b64decode(value.removeprefix("data:image/jpeg;base64,"), validate=True)
        except ValueError as exc:
            raise WallOssError("Invalid Base64 camera image") from exc
    if not isinstance(value, bytes):
        raise WallOssError("Expected JPEG bytes or Base64")
    data = value.rstrip(b"\0")
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise WallOssError("Invalid JPEG camera image")
    try:
        from PIL import Image
    except ImportError as exc:
        raise WallOssError("Install controller/models/requirements-wall-oss.txt") from exc
    try:
        with Image.open(BytesIO(data), formats=("JPEG",)) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise WallOssError("Cannot decode JPEG camera image") from exc
    return data


def validate_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """Return a fresh wire observation containing only three cameras and both arms."""
    if not isinstance(observation, dict):
        raise WallOssError("Missing observation")
    images, state = observation.get("images"), observation.get("state")
    if not isinstance(images, dict) or not isinstance(state, dict):
        raise WallOssError("Expected observation.images and observation.state")
    arms = {}
    for name in ARMS:
        arm = state.get(name)
        if not isinstance(arm, dict):
            raise WallOssError(f"Missing state.{name}")
        arms[name] = {
            "position": list(vector(arm.get("position"), f"{name}.position")),
            "rotation_rpy": list(vector(arm.get("rotation_rpy"), f"{name}.rotation_rpy")),
            "gripper": number(arm.get("gripper"), f"{name}.gripper"),
        }
    return {"images": {key: jpeg_bytes(images.get(key)) for key in CAMERAS}, "state": arms}


@dataclass(frozen=True)
class ArmActions:
    positions: tuple[Vector, ...]
    rotations: tuple[Vector, ...]
    grippers: tuple[float, ...]

    @classmethod
    def parse(cls, block: Any, name: str) -> ArmActions:
        if not isinstance(block, dict):
            raise WallOssError(f"Missing actions.{name}")
        pos, rot, grip = (block.get(k) for k in ("position", "rotation_rpy", "gripper"))
        if (not isinstance(pos, (list, tuple)) or not isinstance(rot, (list, tuple))
                or not isinstance(grip, (list, tuple))
                or not 1 <= len(pos) <= 32 or len(pos) != len(rot) or len(pos) != len(grip)):
            raise WallOssError(f"Invalid frame counts for {name}")
        return cls(tuple(vector(v, f"{name}.position") for v in pos),
                   tuple(vector(v, f"{name}.rotation_rpy") for v in rot),
                   tuple(number(v, f"{name}.gripper") for v in grip))

    def as_dict(self) -> dict[str, Any]:
        return {"position": list(map(list, self.positions)),
                "rotation_rpy": list(map(list, self.rotations)), "gripper": list(self.grippers)}


@dataclass(frozen=True)
class Prediction:
    """Only valid rows are exposed. Targets are in metres and radians, not deltas."""

    embodiment: str
    left_arm: ArmActions
    right_arm: ArmActions

    @property
    def valid_rows(self) -> int:
        return len(self.left_arm.positions)

    @classmethod
    def parse(cls, response: dict[str, Any], embodiment: str) -> Prediction:
        if not isinstance(response, dict) or response.get("embodiment") != embodiment:
            raise WallOssError("WALL-OSS embodiment mismatch")
        actions = response.get("actions")
        if not isinstance(actions, dict) or set(actions) != set(ARMS):
            raise WallOssError("Expected only left_ee and right_ee actions")
        left, right = (ArmActions.parse(actions[k], k) for k in ARMS)
        total = len(left.positions)
        valid = response.get("valid_rows", total)
        if type(valid) is not int or not 1 <= valid <= total or len(right.positions) != total:
            raise WallOssError("Invalid WALL-OSS action count")

        def trim(a: ArmActions) -> ArmActions:
            return ArmActions(a.positions[:valid], a.rotations[:valid], a.grippers[:valid])

        return cls(embodiment, trim(left), trim(right))

    def as_dict(self) -> dict[str, Any]:
        return {"embodiment": self.embodiment, "valid_rows": self.valid_rows,
                "actions": {"left_ee": self.left_arm.as_dict(), "right_ee": self.right_arm.as_dict()}}
