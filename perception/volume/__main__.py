import argparse
import json
import sys
from getpass import getpass
from pathlib import Path

from . import METHODS, read_volume


def _gpt_client(token_stdin):
    from openai import OpenAI

    if token_stdin:
        token = sys.stdin.readline().strip()
    elif sys.stdin.isatty():
        token = getpass("ChatGPT plan access token: ").strip()
    else:
        raise ValueError("Use --token-stdin to supply a token on standard input.")
    if not token:
        raise ValueError("An authorized ChatGPT plan access token is required.")
    return OpenAI(api_key=token, base_url="https://api.openai.com/v1", timeout=30.0, max_retries=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read a 50 mL cylinder from a still image.")
    commands = parser.add_subparsers(dest="command", required=True)

    reader = commands.add_parser("read", help="Read one photo.")
    reader.add_argument("image", type=Path)
    reader.add_argument("--method", choices=METHODS, default="cv",
                        help="Reading method (default: cv).")
    reader.add_argument("--debug-image", type=Path, help="Write a cv debug overlay.")

    evaluator = commands.add_parser("evaluate", help="Compare methods using a labeled CSV.")
    evaluator.add_argument("manifest", type=Path)
    evaluator.add_argument("--methods", nargs="+", choices=METHODS, default=["cv"])

    for command in (reader, evaluator):
        command.add_argument("--token-stdin", action="store_true",
                             help="Read the explicitly supplied GPT token from stdin.")
        command.add_argument("--base-url", help="API base URL for the api method (overrides API_BASE_URL).")
        command.add_argument("--model", help="Model ID for the api method (overrides API_MODEL).")
        command.add_argument("--api-key-env", default=None,
                             help="Environment variable name for the api method key (default: VOLUME_API_KEY).")
    args = parser.parse_args(argv)
    try:
        methods = [args.method] if args.command == "read" else args.methods
        if args.token_stdin and "gpt" not in methods:
            parser.error("--token-stdin is only used with the gpt method.")
        if (args.base_url is not None or args.model is not None or args.api_key_env is not None) and "api" not in methods:
            parser.error("--base-url, --model, and --api-key-env are only used with the api method.")
        client = _gpt_client(args.token_stdin) if "gpt" in methods else None
        api_client = None
        resolved_model = None
        if "api" in methods:
            from .api_reader import API_KEY_ENV, create_api_client, resolve_api_config

            _, resolved_model = resolve_api_config(base_url=args.base_url, model=args.model)
            api_client = create_api_client(
                base_url=args.base_url,
                api_key_env=args.api_key_env or API_KEY_ENV,
            )
        if args.command == "read":
            if args.method == "api":
                result = read_volume(args.image, args.method, client=api_client,
                                     model=resolved_model, debug_image=args.debug_image)
            else:
                result = read_volume(args.image, args.method, client=client,
                                     debug_image=args.debug_image)
            output = result.as_record()
        else:
            from .evaluate import evaluate

            output = evaluate(args.manifest, methods,
                              client=client, api_client=api_client, model=resolved_model)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"volume: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
