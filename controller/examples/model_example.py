"""Inspect a sample observation without issuing robot commands. Defaults to a mock."""

import argparse
import json
from pathlib import Path
import sys

from controller.models import CodexProvider, MockProvider, ModelError, ModelProvider, model_session

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", help="Attach to a dedicated local Codex App Server")
    parser.add_argument("--session-id", help="Resume a saved Codex thread")
    parser.add_argument("--model", help="Override the server's default model")
    parser.add_argument("--image", type=Path, help="Include this local observation")
    parser.add_argument("--schema", action="store_true", help="Require the example JSON Schema")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    args = parser.parse_args(argv)
    if not args.endpoint and (args.session_id or args.model):
        parser.error("--session-id and --model require --endpoint")
    provider: ModelProvider
    try:
        if args.endpoint:
            provider = CodexProvider(args.endpoint, model=args.model)
        else:
            provider = MockProvider([{"summary": "模拟观测，目标为蓝色瓶子。"}])
        prompt = "目标为蓝色瓶子。用一句话概括已知信息，只返回含 summary 字符串的 JSON 对象。"
        images = [args.image] if args.image else []
        with model_session(provider, args.session_id) as sid:
            print(f"session_id={sid}", file=sys.stderr, flush=True)
            answer = provider.request(sid, prompt, images, SUMMARY_SCHEMA if args.schema else None,
                                      timeout_s=args.timeout_s)
            print(json.dumps(answer, ensure_ascii=False))
    except (ModelError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
