"""通过 HTTP 控制台分项测试准备移动和移动结束。默认只读，不驾驶底盘。"""

import argparse
import logging
import sys

from grab_and_move import finish_move, prepare_move
from grab_and_move.console_feedback import finite_number, fresh_stamp
from grab_and_move.pour_console import PourConsole
from grab_and_move.prepare_pour import joint_degrees
from robot.errors import RobotError


def _report(status):
    readings = status["readings"]
    fresh_stamp(status, "lift")
    height = readings["lift"].get("position")
    if not finite_number(height):
        raise RobotError("升降高度无效")
    print(f"机身高度 {height * 100:.2f} cm，控制权已占用 {status.get('owned')}")
    fresh_stamp(status, "health")
    health = readings["health"]
    motion = health["motion"]
    print(f"运动中 {motion.get('is_moving')}，导航中 {motion.get('is_navigating')}，"
          f"持物 {health['execution'].get('is_holding_object')}")
    try:
        fresh_stamp(status, "mode")
        mode = readings["mode"]["mode"]
        print("机械臂模式", {0: "末端位姿", 1: "关节位置", 2: "重力补偿"}.get(mode, mode))
    except (RobotError, KeyError):
        print("机械臂模式暂不可用")
    for side, label in (("right", "右臂"), ("left", "左臂")):
        try:
            if status.get("arm_poll_paused"):
                raise RobotError("控制台暂停关节采样")
            angles = joint_degrees(status, side)
            print(f"{label} J1–J6 (°) " + " ".join(f"{q:+.2f}" for q in angles))
        except (RobotError, KeyError, ValueError, TypeError) as exc:
            print(f"{label}关节读数暂不可用，{exc}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", nargs="?", choices=("prepare", "finish"),
                        help="prepare 升至 50 cm 后先右臂再左臂回零，finish 仅降至 40 cm")
    parser.add_argument("--server", required=True, help="控制台 HOST 或 HOST:8088，兼容 HOST:50051")
    parser.add_argument("--console-port", type=int, help="覆盖控制台端口")
    execute = parser.add_mutually_exclusive_group()
    execute.add_argument("--execute-empty", action="store_true",
                         help="执行动作，确认双爪空载、底盘停稳、路径净空且有人值守急停")
    execute.add_argument("--execute-held", choices=("left", "right"),
                         help="执行动作，确认指定侧夹稳、另一爪空载、底盘停稳、路径净空且有人值守急停")
    args = parser.parse_args(argv)
    run = args.execute_empty or args.execute_held is not None
    if run and not args.action:
        parser.error("执行时必须指定 prepare 或 finish")

    stage = "读取控制台状态"
    try:
        console = PourConsole(args.server, args.console_port)
        print(f"HTTP 控制台 {console.host}:{console.port}")
        print("执行前检查" if run else "只读检查，未申请控制权")
        # 仅降机身时不必等机械臂遥测恢复。
        optional = () if run and args.action == "finish" else ("mode", "right_joints", "left_joints")
        _report(console.ready(required=("lift", "health"), optional=optional))
        if not run:
            return 0

        load = "双爪空载" if args.execute_empty else f"{args.execute_held} 持瓶"
        if args.action == "prepare":
            stage = "准备移动"
            print(f"{load}，升至 50 cm → 右臂回零 → 左臂回零", flush=True)
            prepare_move(console, held=args.execute_held)
        else:
            stage = "移动结束"
            print(f"{load}，仅降至 40 cm", flush=True)
            finish_move(console, held=args.execute_held)
        print(f"「{stage}」控制台任务成功，已释放控制权。")
        stage = "任务完成后读取状态"
        _report(console.ready(required=("lift", "health"), optional=optional))
        if args.action == "prepare":
            print("关节角仅供核对，请现场确认双臂已回零并停稳。")
        return 0
    except KeyboardInterrupt:
        print(f"{stage}时中断，请现场确认停稳和夹持。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{stage}失败，{type(exc).__name__} {exc}。请现场核实后再操作。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    raise SystemExit(main())
