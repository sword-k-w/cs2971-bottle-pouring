"""通过 8088 控制台单测倒液姿态。默认只读。"""

import argparse
import logging
import sys

from grab_and_move.pour_console import PourConsole
from grab_and_move.prepare_pour import pour_targets, joint_degrees, prepare_pour_pose


def _report(status, held=None):
    for side, target in pour_targets(held).items():
        grip = status["readings"][side + "_grip"]["position"]
        print(f"{side} 夹爪开度 {grip:.3f} rad")
        print("关节        目标°       实测°       误差°")
        for i, (q, goal) in enumerate(zip(joint_degrees(status, side), target, strict=True), 1):
            print(f"{side:5} J{i} {goal:9.2f} {q:10.3f} {q - goal:+10.3f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", required=True, help="控制台 HOST 或 HOST:8088，兼容 HOST:50051")
    parser.add_argument("--console-port", type=int, help="覆盖控制台端口")
    execute = parser.add_mutually_exclusive_group()
    execute.add_argument("--execute-empty", action="store_true",
                         help="确认双爪空载、底盘停稳、路径无障碍且有人值守急停")
    execute.add_argument("--execute-held", choices=("left", "right"),
                         help="确认指定侧夹稳、另一爪空载、底盘停稳、路径无障碍且有人值守急停")
    args = parser.parse_args(argv)
    log = logging.getLogger("grab_and_move.prepare_pour")
    previous = log.level, log.propagate
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        console = PourConsole(args.server, args.console_port)
        print(f"HTTP 控制台 {console.host}:{console.port}")
        if not args.execute_empty and not args.execute_held:
            print("只读检查，未申请控制权")
            _report(console.ready())
            return 0
        mode = f"人工持瓶（{args.execute_held}）" if args.execute_held else "空爪"
        print(f"{mode}真机测试。持瓶臂优先，空爪时左臂优先，各 5°/s，不自动回原位。", flush=True)
        _report(console.ready(), args.execute_held)
        prepare_pour_pose(console, held=args.execute_held, empty_grippers_confirmed=args.execute_empty,
                          wait_for_success=True)
        print("双臂控制台任务进度均已达到 100%，均已确认 succeeded。到位精度由交接时复核。")
        return 0
    except KeyboardInterrupt:
        print("测试中断，请现场确认机器人已停稳。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"测试失败，{type(exc).__name__} {exc}。请现场核实停稳和夹持。", file=sys.stderr)
        return 1
    finally:
        log.removeHandler(handler)
        log.setLevel(previous[0])
        log.propagate = previous[1]
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
