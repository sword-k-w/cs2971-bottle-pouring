"""Two recorded-only grasp planning turns. No SDK, motion or robot connection."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from controller.models import (
    CodexProvider, InvalidModelOutput, MockProvider, ModelError, ModelProvider, ModelTimeout,
    model_session,
)

IMAGE = Path(__file__).resolve().parents[2] / "arena" / "arena.jpg"
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "request_id": {"type": "string"},
        "cmd": {"type": "string", "enum": ["observe", "sense"]},
    },
    "required": ["request_id", "cmd"],
    "additionalProperties": False,
}


def propose(model: ModelProvider, session_id: str, request: dict[str, Any],
            image: Path, tag: str) -> dict[str, str]:
    """Use the current request ID, not the model session ID, to match a reply."""
    prompt = (
        "这是离线抓取观测示例。只建议一条指令，observe 刷新画面，sense 获取传感器读数。"
        "原样返回本轮 request_id。上一轮仅记录的请求不代表动作已执行。\n"
        + json.dumps(request, ensure_ascii=False, allow_nan=False)
    )
    reply = model.request(session_id, prompt, [image], ACTION_SCHEMA, timeout_s=30)
    if reply["request_id"] != request["request_id"]:
        raise InvalidModelOutput("stale_request_id")
    return {"request_id": request["request_id"], "cmd": reply["cmd"], "tag": tag}


def run_demo(model: ModelProvider) -> None:
    # Both turns reuse one static picture and its observation ID. Only the requests change.
    context = {"target": "blue", "arm": "auto", "observation_id": "arena-photo",
               "scene": {"holding": False, "payload": None}}
    previous = None
    with model_session(model) as sid:
        for turn in (1, 2):
            request = {"request_id": f"demo-{turn}", "context": context, "previous": previous}
            command = propose(model, sid, request, IMAGE, tag=f"view_{turn}")
            previous = {"command": command, "result": {"status": "recorded_only"}, "executed": False}
            print(json.dumps(previous), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--endpoint", help="Connect to a local Codex App Server")
    source.add_argument("--mock-fault", choices=["timeout", "invalid", "stale"])
    args = parser.parse_args(argv)
    model: ModelProvider
    try:
        if args.endpoint:
            model = CodexProvider(args.endpoint, ephemeral=True)
        else:
            second: dict[str, str] | ModelError = {"request_id": "demo-2", "cmd": "sense"}
            if args.mock_fault == "timeout":
                second = ModelTimeout("mock_timeout")
            elif args.mock_fault == "invalid":
                second = {"request_id": "demo-2", "cmd": "unknown"}
            elif args.mock_fault == "stale":
                second = {"request_id": "demo-1", "cmd": "sense"}
            model = MockProvider([{"request_id": "demo-1", "cmd": "observe"}, second])
        run_demo(model)
    except (ModelError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
