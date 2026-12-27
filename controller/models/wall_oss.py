"""Synchronous WALL-OSS client. One observation per request, no action execution."""

from __future__ import annotations

import os
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from .vla import Prediction, WallOssError, validate_observation

ENDPOINT = "wss://maas-api.x2robot.com/v1/vla"
MODEL_VERSION = "wall-oss-1.0"
EMBODIMENT = "quanta_x1_pro/gripper-g"
GRIPPER_MAX = {EMBODIMENT: 1.52, "quanta_x1_pro/gripper-h": 4.6}
KEY_FILE = Path(__file__).resolve().parents[1] / ".wall-oss-key"


def load_api_key() -> str:
    """Prefer the process setting. Never read a key from the working directory."""
    if "WALL_OSS_API_KEY" in os.environ:
        return os.environ["WALL_OSS_API_KEY"]
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise ValueError("Missing WALL_OSS_API_KEY or controller/.wall-oss-key") from None


def _decode_array(obj: dict[Any, Any]) -> Any:
    # msgpack-numpy also supports pickled object arrays. Only numeric data is needed.
    if b"nd" not in obj:
        return obj
    import msgpack_numpy
    import numpy as np

    dtype = obj.get(b"type")
    if (obj.get(b"kind", b"") != b"" or not isinstance(dtype, str)
            or np.dtype(dtype).kind not in "fiu" or not isinstance(obj.get(b"data"), bytes)):
        raise WallOssError("Unsupported WALL-OSS array")
    return msgpack_numpy.decode(obj).tolist()


class WallOssClient:
    def __init__(self, api_key: str, *, endpoint: str = ENDPOINT, model_version: str = MODEL_VERSION,
                 timeout_s: float = 60.0) -> None:
        if not isinstance(api_key, str) or not api_key.strip() or any(c.isspace() for c in api_key.strip()):
            raise ValueError("Invalid or missing WALL_OSS_API_KEY")
        url = urlsplit(endpoint)
        if not url.hostname or url.username is not None or not (
            url.scheme == "wss" or url.scheme == "ws" and url.hostname in ("127.0.0.1", "::1", "localhost")
        ):
            raise ValueError("WALL-OSS requires wss or a local test server")
        if not model_version or any(c.isspace() for c in model_version):
            raise ValueError("Invalid WALL-OSS model version")
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid WALL-OSS timeout")
        self._key = api_key.strip()
        self.endpoint = endpoint
        self.model_version = model_version
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls, **options: Any) -> WallOssClient:
        return cls(load_api_key(), **options)

    def predict(self, observation: dict[str, Any], instruction: str, *,
                embodiment: str = EMBODIMENT) -> Prediction:
        if embodiment not in GRIPPER_MAX:
            raise WallOssError("Unsupported X1 Pro gripper")
        if not isinstance(instruction, str) or not instruction.strip():
            raise WallOssError("Missing WALL-OSS instruction")
        clean = validate_observation(observation)
        limit = GRIPPER_MAX[embodiment]
        for arm in clean["state"].values():
            # X1 encoders may run slightly past either stop. Keep raw feedback in the snapshot.
            if not -0.02 <= arm["gripper"] <= limit + 0.02:
                raise WallOssError("Gripper outside expected range for embodiment")
            arm["gripper"] = min(limit, max(0.0, arm["gripper"]))
        response = self._request({
            "embodiment": embodiment, "normalization": "provided",
            "instruction": instruction, "observation": clean,
            "return_body": {"car_pose": False, "head_pose": False, "lift": False},
        })
        return Prediction.parse(response, embodiment)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            import msgpack
            from websockets.exceptions import InvalidStatus, WebSocketException
            from websockets.sync.client import connect
        except ImportError as exc:
            raise WallOssError("Install controller/models/requirements-wall-oss.txt") from exc

        deadline = monotonic() + self.timeout_s

        def remaining() -> float:
            seconds = deadline - monotonic()
            if seconds <= 0:
                raise TimeoutError
            return seconds

        def receive(ws: Any) -> dict[str, Any]:
            frame = ws.recv(timeout=remaining())
            if not isinstance(frame, bytes):
                raise WallOssError("Expected binary MessagePack frame")
            value = msgpack.unpackb(frame, raw=False, object_hook=_decode_array)
            if not isinstance(value, dict):
                raise WallOssError("Expected a WALL-OSS object")
            if "error" in value:
                error = value["error"]
                code = error.get("code") if isinstance(error, dict) else None
                code = str(code or "remote_error").replace(self._key, "[redacted]")[:80]
                raise WallOssError(f"WALL-OSS error {code}")
            return value

        try:
            with connect(
                self.endpoint, proxy=None, compression=None, ping_interval=None,
                additional_headers={"Authorization": "Bearer " + self._key,
                                    "model-version": self.model_version},
                open_timeout=min(30.0, remaining()), close_timeout=1, max_size=4 * 1024 * 1024,
            ) as ws:
                metadata = receive(ws)
                if "actions" in metadata or not any(
                    key in metadata for key in ("action_horizon", "model", "model_version")
                ):
                    raise WallOssError("Invalid WALL-OSS handshake")
                remaining()
                ws.send(msgpack.packb(payload, use_bin_type=True))
                response = receive(ws)
                if "valid_rows" in metadata:
                    response.setdefault("valid_rows", metadata["valid_rows"])
                return response
        except WallOssError:
            raise
        except InvalidStatus as exc:
            raise WallOssError(f"WALL-OSS HTTP {exc.response.status_code}") from None
        except TimeoutError:
            raise WallOssError("WALL-OSS timed out") from None
        except (OSError, WebSocketException, ValueError, TypeError, KeyError, OverflowError, msgpack.UnpackException) as exc:
            raise WallOssError(f"WALL-OSS request failed ({type(exc).__name__})") from None
