"""底盘回放测试。默认离线预览路线，指定 --execute-empty 才执行真机空爪回放。"""

import argparse
from math import radians
from pathlib import Path
import sys

from grab_and_move.move import move_base
from grab_and_move.routes import ROUTES, ODOMETRY_DIR
from grab_and_move.tools import RUNS
from grab_and_move.tools.move_log import MoveLog, preview_route
from robot.errors import RobotError, StopUnconfirmed
from robot.mock import MockRobot
from robot.supervision import SupervisionLimits, SupervisionPolicy
from robot.x1_offline import (
    AdapterLimits, REFERENCE_GRIPPER_RANGE, REFERENCE_JOINT_LOWER, REFERENCE_JOINT_UPPER,
    reference_pinch_pose,
)
from robot.x1_runtime import X1Runtime, X1RuntimeConfig
from robot.x1_sdk import X1SdkConnection


TOLERANCE_DEG = 0.5
# EX001 的部件健康映射沿用 robot/README.md。仅核对关节角，不使用参考 TCP 定位。
ADAPTER = AdapterLimits(
    sync_tolerance_s=0.5, max_age_s=1., joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
    accepted_missing_health=("lift",),
    benign_component_faults=("body", "left_gripper", "right_gripper"),
)
LIMITS = SupervisionLimits(
    heartbeat_s=1., lease_timeout_s=4., sample_s=0.2, feedback_timeout_s=1.,
    stop_timeout_s=2., io_timeout_s=1.,
)


class PoseConnection(X1SdkConnection):
    def read_state(self, timeout_s, devices=None):
        data = super().read_state(timeout_s, devices)
        status = data["start"]["msg"]
        safety = status.get("safety") or {}
        if (safety.get("emergency_stop_active") is not False or safety.get("fault_alerts")
                or (status.get("health") or {}).get("active_error_count") != 0):
            raise RobotError("急停、故障告警或健康状态未确认")
        return data


def _no_ik(*args):
    raise RobotError("底盘回放不使用逆运动学")


def joint_runtime(connection: X1SdkConnection) -> X1Runtime:
    """Build the supervised X1 test runtime without Cartesian motion."""
    return X1Runtime(
        connection, pinch_pose=reference_pinch_pose, ik=_no_ik,
        adapter_limits=ADAPTER, supervision_limits=LIMITS,
        policy=SupervisionPolicy(measured_only=True),
        config=X1RuntimeConfig(calibration_id="joint-only", arrival_tolerance_rad=radians(TOLERANCE_DEG),
                               closed_opening_rad=0.),
    )


def main(argv=None):
    # 兼容此前的手动录制命令。录制工具不接受回放开关。
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--manual" in argv:
        from grab_and_move.tools import record_demo

        argv.remove("--manual")
        return record_demo.main(argv)

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("--dir", type=Path, default=ODOMETRY_DIR, help="示教路线目录")
    parser.add_argument("--server", help="X1 SDK 地址 HOST:PORT")
    parser.add_argument("--console-port", type=int, default=8088)
    parser.add_argument("--round", type=int, help="轮次编号")
    parser.add_argument("--log-dir", type=Path, default=RUNS, help="本组实验记录目录")
    parser.add_argument("--measure", action="store_true", help="结束后手动录入地面标记偏差")
    parser.add_argument("--execute-empty", action="store_true",
                        help="确认空爪、起点朝向正确、路线已清空且有人值守急停，执行真机回放")
    args = parser.parse_args(argv)
    if args.execute_empty and not args.server:
        parser.error("真机测试需要 --server HOST:PORT")
    if args.round is not None and args.round < 1:
        parser.error("--round 必须为正整数")
    route = args.route
    try:
        end = preview_route(route, args.dir)
    except FileNotFoundError as exc:
        parser.error(f"回放需要示教文件 {exc.filename}，请先录制路线或用 --dir 指定示教目录")
    if not args.execute_empty:
        move_base(MockRobot().grasp(), route, directory=args.dir)
        print("离线模拟完成，未连接真机。")
        return
    log = MoveLog(args.log_dir, args.round, route, end)
    try:
        connection = PoseConnection(args.server, console_port=args.console_port)
        with joint_runtime(connection) as runtime:
            move_base(runtime.grasp(), route, directory=args.dir, on_sample=log.sample)
            log.data["reached"] = True
            print("里程计到位检查通过。", flush=True)
    except StopUnconfirmed:
        log.save("退出时未确认整机停稳")
        print("未确认整机停稳，请先在现场核实。", file=sys.stderr)
        if args.measure and log.data["reached"]:
            log.measure()
        raise
    except (Exception, KeyboardInterrupt) as exc:
        log.save(f"{type(exc).__name__} {exc}")
        raise
    else:
        log.save()
        if args.measure:
            log.measure()


if __name__ == "__main__":
    try:
        main()
    except StopUnconfirmed:
        print("退出时未确认整机停稳，请现场核实。", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit("测试中断，请现场确认已停稳。")
    except Exception as exc:
        sys.exit(f"测试失败，{exc}")
