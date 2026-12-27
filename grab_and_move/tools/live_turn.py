"""网页手动原地旋转，脚本只读记录，按地面标记标定左右转角。"""

import argparse
from datetime import datetime
import json
from math import degrees, dist, isfinite
from pathlib import Path
import sys

from grab_and_move.routes import angle
from grab_and_move.tools import RUNS
from grab_and_move.tools.record_route import capture_from_server

TURN_DIR = RUNS / "turn"
LABEL = {"left": "左转（逆时针）", "right": "右转（顺时针）"}


def analyze(samples, direction, turns, offset_deg):
    """沿指定方向为正。offset_deg 表示地面实测相对整圈多转的角度。"""
    if len(samples) < 2:
        raise ValueError("采样不足")
    sign = {"left": 1, "right": -1}[direction]
    total = peak = max_reverse = 0.
    for a, b in zip(samples, samples[1:]):
        dt = b[0] - a[0]
        if not 0 < dt <= .5:
            raise ValueError("采样间隔异常")
        delta = angle(b[3] - a[3])
        if not (abs(delta) <= .08 + 3*dt and dist(a[1:3], b[1:3]) <= .03 + 1.5*dt):
            raise ValueError("里程计跳变")
        total += sign * degrees(delta)
        peak = max(peak, total)
        max_reverse = max(max_reverse, peak - total)

    if total <= 0:
        raise ValueError("未检测到指定方向的净转动")
    if max_reverse > 5:
        raise ValueError("检测到超过 5° 的反向转动，请分方向单独测量")
    result = dict(odom_deg=total, max_reverse_deg=max_reverse,
                  end_displacement_cm=100*dist(samples[0][1:3], samples[-1][1:3]))
    if offset_deg is None:
        return result
    reference = 360*turns + offset_deg
    if abs(total - reference) >= 180:
        raise ValueError(f"里程计累计 {total:.2f}°，与实测相差至少半圈，请核对圈数")
    error = total - reference
    result.update(reference_deg=reference, error_deg=error, error_per_turn_deg=error/turns,
                  scale=reference/total)
    return result


def ground_offset(turns):
    while True:
        value = input(f"按地面标记确认 {turns} 圈，正好输入 0，多转填正度数，少转填负度数，"
                      "不确定直接回车跳过 > ").strip()
        if not value:
            return None
        try:
            offset = float(value)
            if isfinite(offset) and abs(offset) < 180:
                return offset
        except ValueError:
            pass
        print("请填写绝对值小于 180 的角度，圈数不符请跳过。")


def record(args, direction):
    now = datetime.now().astimezone()
    path = args.log_dir / f"{now:%Y%m%d_%H%M%S_%f}_{direction}_{args.turns}turns.json"
    print(f"\n{LABEL[direction]}，连续 {args.turns} 圈。请用地面标记数圈，停稳后回终端。", flush=True)
    samples = capture_from_server(args.server)
    data = dict(time=now.isoformat(), direction=direction, turns=args.turns,
                columns=["time_s", "x_m", "y_m", "yaw_rad"], samples=samples,
                offset_deg=None, result=None, error=None)
    try:
        data["offset_deg"] = ground_offset(args.turns)
        data["result"] = analyze(samples, direction, args.turns, data["offset_deg"])
    except ValueError as exc:
        data["error"] = str(exc)
    finally:
        with path.open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False)
        print(f"已保存 {path}", flush=True)

    r = data["result"]
    if not r:
        print(f"跳过标定，{data['error']}")
        return
    print(f"{LABEL[direction]} 里程计累计 {r['odom_deg']:.2f}°，首尾位移 {r['end_displacement_cm']:.2f} cm")
    if "scale" in r:
        print(f"地面参考 {r['reference_deg']:.2f}°，累计误差 {r['error_deg']:+.2f}°，"
              f"平均每圈 {r['error_per_turn_deg']:+.2f}°，参考系数 {r['scale']:.6f}")
    else:
        print("未确认地面参考，仅保存里程计数据。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("direction", choices=("left", "right", "both"), nargs="?", default="both")
    parser.add_argument("--turns", type=int, default=3, help="每个方向的整圈数，默认 3")
    parser.add_argument("--server", required=True, help="只读 SDK 地址 HOST:PORT")
    parser.add_argument("--log-dir", type=Path, default=TURN_DIR)
    args = parser.parse_args(argv)
    if args.turns < 1:
        parser.error("--turns 必须为正整数")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    print("请在网页控制台手动驾驶。脚本不会启动或停止底盘。")
    for direction in (("left", "right") if args.direction == "both" else (args.direction,)):
        record(args, direction)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("已中断，底盘仍由网页控制，请现场确认停稳。")
    except Exception as exc:
        sys.exit(f"记录失败，请通过网页确认停稳。{exc}")
