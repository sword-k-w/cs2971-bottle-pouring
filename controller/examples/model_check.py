"""Two-turn integration check against an existing local model service, without robot I/O."""

import argparse
import json
from pathlib import Path
import secrets
import sys
from time import monotonic

from controller.models import CodexProvider, ModelError, ModelProvider, model_session

ARENA = Path(__file__).resolve().parents[2] / "arena" / "arena.jpg"
SCENE = {
    "type": "object",
    "properties": {
        "bottle_count": {"type": "integer"},
        "colors_left_to_right": {"type": "array", "items": {"type": "string"}},
        "front_tray_object": {"type": "string"},
    },
    "required": ["bottle_count", "colors_left_to_right", "front_tray_object"],
    "additionalProperties": False,
}
RECALL = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "leftmost_color": {"type": "string"}},
    "required": ["code", "leftmost_color"],
    "additionalProperties": False,
}


def check(model: ModelProvider) -> bool:
    code = secrets.token_hex(6)
    prompt = (
        "仅根据这张照片回答。桌面上装有彩色液体的托盘里有几个瓶子？"
        "按瓶子中心在图像中的横坐标从左到右列出各自液体的基本颜色，使用小写英文。"
        "靠近相机的白色托盘里主要是什么实验器材？使用英文名称。"
        f"请记住校验码 {code}，本轮不要输出校验码。"
    )
    with model_session(model) as sid:
        start = monotonic()
        scene = model.request(sid, prompt, [ARENA], SCENE)
        print(json.dumps({"scene": scene, "elapsed_s": round(monotonic() - start, 2)}), flush=True)
        start = monotonic()
        recall = model.request(
            sid, "请回忆上一轮给出的校验码和图片里横坐标最小的瓶子液体颜色。颜色用小写英文。",
            output_schema=RECALL,
        )
        remembered = recall["code"] == code
        print(json.dumps({"code_match": remembered, "leftmost_color": recall["leftmost_color"],
                          "elapsed_s": round(monotonic() - start, 2)}), flush=True)
    return (scene["bottle_count"] == 4
            and scene["colors_left_to_right"] == ["green", "blue", "yellow", "red"]
            and scene["front_tray_object"].lower() in ("graduated cylinder", "measuring cylinder")
            and remembered and recall["leftmost_color"] == "green")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model")
    args = parser.parse_args()
    try:
        passed = check(CodexProvider(args.endpoint, model=args.model, ephemeral=True))
    except (ModelError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("PASS" if passed else "CHECK OUTPUT")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
