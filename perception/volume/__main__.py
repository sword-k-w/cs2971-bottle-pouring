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
    calibrator = commands.add_parser("calibrate", help="Create a calibration interactively.")
    calibrator.add_argument("image", type=Path)
    calibrator.add_argument("--output", type=Path, required=True, metavar="JSON")

    blue = commands.add_parser("calibrate-blue", help="Add five blue-liquid mark templates.")
    cylinder = commands.add_parser("calibrate-cylinder", help="Calibrate center, left and right full-height tick templates.")
    for command in (blue, cylinder):
        command.add_argument("image", type=Path)
        command.add_argument("--calibration", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)

    reader = commands.add_parser("read", help="Read one photo.")
    reader.add_argument("image", type=Path)
    reader.add_argument("--method", choices=METHODS, required=True)
    reader.add_argument("--debug-image", type=Path, help="Write a local CV overlay.")
    evaluator = commands.add_parser("evaluate", help="Compare methods using a labeled CSV.")
    evaluator.add_argument("manifest", type=Path)
    evaluator.add_argument("--methods", nargs="+", choices=METHODS, default=["fixed", "template"])
    for command in (reader, evaluator):
        command.add_argument("--calibration", type=Path, metavar="JSON", help="Required for local CV.")
        command.add_argument("--token-stdin", action="store_true",
                             help="Read the explicitly supplied GPT token from stdin.")
    args = parser.parse_args(argv)
    try:
        if args.command in ("calibrate-blue", "calibrate-cylinder"):
            from .calibration import calibrate_blue, calibrate_cylinder

            add_reference = calibrate_blue if args.command == "calibrate-blue" else calibrate_cylinder
            add_reference(args.image, args.calibration, args.output)
            print(f"Saved {args.output}")
            return 0
        if args.command == "calibrate":
            from .calibration import calibrate

            calibrate(args.image, args.output)
            print(f"Saved {args.output}")
            return 0
        methods = [args.method] if args.command == "read" else args.methods
        if any(m != "gpt" for m in methods) and args.calibration is None:
            parser.error("--calibration is required for fixed and template.")
        if args.token_stdin and "gpt" not in methods:
            parser.error("--token-stdin is only used with the gpt method.")
        client = _gpt_client(args.token_stdin) if "gpt" in methods else None
        if args.command == "read":
            result = read_volume(args.image, args.method, calibration=args.calibration,
                                 client=client, debug_image=args.debug_image)
            output = result.as_record()
        else:
            from .evaluate import evaluate

            output = evaluate(args.manifest, methods, calibration=args.calibration, client=client)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"volume: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
