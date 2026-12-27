"""Capture X1 observations, request WALL-OSS predictions or inspect saved actions."""

from __future__ import annotations

import argparse
import json
import sys
from math import degrees, dist, remainder, tau
from pathlib import Path
from typing import Any

from .adapters.x1_observation import capture_from_server
from .models.vla import ARMS, Prediction, WallOssError, number, vector
from .models.wall_oss import EMBODIMENT, GRIPPER_MAX, MODEL_VERSION, WallOssClient


def preview(prediction: Prediction, state: dict[str, Any]) -> str:
    """Display changes relative to the observation, without sending any commands."""
    lines = [f"{prediction.valid_rows} valid rows, 0 executed"]
    for name, arm in zip(ARMS, (prediction.left_arm, prediction.right_arm), strict=True):
        initial = state[name]
        xyz = vector(initial["position"], "initial position")
        rpy = vector(initial["rotation_rpy"], "initial rotation")
        jaw = number(initial["gripper"], "initial gripper")
        lines.append(f"{name}   row     dx     dy     dz   dist (mm)    dR     dP     dY (deg)   grip Δ(rad)")
        for i, (pos, rot, grip) in enumerate(zip(arm.positions, arm.rotations, arm.grippers, strict=True)):
            delta = [1000 * (p - start) for p, start in zip(pos, xyz, strict=True)]
            angles = [degrees(remainder(r - start, tau)) for r, start in zip(rot, rpy, strict=True)]
            lines.append(f"          {i:3d} " + " ".join(f"{d:6.1f}" for d in delta)
                         + f" {1000 * dist(xyz, pos):7.1f}     "
                         + " ".join(f"{a:6.1f}" for a in angles) + f"        {grip - jaw:+.4f}")
    return "\n".join(lines)


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Expected JSON object")
    return data


def _save(path: Path, item: dict[str, Any]) -> None:
    data = json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(f"Saved {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Read the X1 only. No cloud request.")
    capture.add_argument("--server", required=True, help="X1 SDK HOST:PORT")
    capture.add_argument("--output", type=Path, required=True)
    infer = commands.add_parser("infer", help="Upload saved images and arm state. May incur charges.")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--instruction", required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--model-version", default=MODEL_VERSION)
    infer.add_argument("--embodiment", choices=tuple(GRIPPER_MAX), default=EMBODIMENT)
    show = commands.add_parser("preview", help="Inspect a saved prediction offline.")
    show.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preview":
            saved = _read(args.input)
            if saved["embodiment"] not in GRIPPER_MAX:
                raise ValueError("Unsupported embodiment")
            prediction = Prediction.parse(saved, saved["embodiment"])
            print(preview(prediction, saved["initial_state"]))
            return 0
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        if args.command == "capture":
            observation = capture_from_server(args.server)
            _save(args.output, observation)
        else:
            observation = _read(args.input)
            client = WallOssClient.from_env(model_version=args.model_version)
            prediction = client.predict(observation, args.instruction, embodiment=args.embodiment)
            _save(args.output, {
                **prediction.as_dict(), "instruction": args.instruction,
                "model_version": args.model_version, "initial_state": observation["state"],
                "executed_rows": 0,
            })
            print(preview(prediction, observation["state"]))
    except ImportError as exc:
        print(f"Missing dependency: {exc.name}", file=sys.stderr)
        return 1
    except (WallOssError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"WALL-OSS: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
