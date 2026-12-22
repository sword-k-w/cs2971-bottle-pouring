"""网页手动驾驶时只读录制单段或多轮示范，支持同步记录地图位姿。"""

import argparse
from pathlib import Path
import sys

from grab_and_move.routes import ROUTES, ODOMETRY_DIR
from grab_and_move.tools.move_log import MANUAL_RUNS, MAP_RUNS, MoveLog, preview_route, report
from grab_and_move.tools.record_route import capture_from_server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("route", choices=ROUTES, nargs="?")
    parser.add_argument("--dir", type=Path, default=ODOMETRY_DIR, help="示教路线目录，手动驾驶时可无示教文件")
    parser.add_argument("--server", required=True, help="X1 SDK 地址 HOST:PORT")
    parser.add_argument("--round", type=int, help="轮次编号，连续录制时为起始轮次")
    parser.add_argument("--rounds", type=int, help="连续手动录制的往返次数，逐段按回车开始和结束")
    parser.add_argument("--with-map", action="store_true", help="手动录制时同时记录地图位姿和里程计")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--log-dir", type=Path, help="本组实验记录目录")
    output.add_argument("--demo-dir", type=Path, help="手动双坐标示教，按轮次另存通过校验的路线")
    parser.add_argument("--measure", action="store_true", help="结束后手动录入地面标记偏差")
    args = parser.parse_args(argv)
    if args.demo_dir:
        if not (args.rounds or args.round):
            parser.error("--demo-dir 需要指定 --rounds 或 --round")
        args.with_map = True
        args.log_dir = args.demo_dir
    if (args.round is not None and args.round < 1) or (args.rounds is not None and args.rounds < 1):
        parser.error("--round 和 --rounds 必须为正整数")
    if bool(args.route) == bool(args.rounds):
        parser.error("请指定单段路线，或使用 --rounds 连续录制往返")
    if not args.log_dir:
        args.log_dir = MAP_RUNS if args.with_map else MANUAL_RUNS
    if args.rounds:
        first = args.round or 1
        saved = 0
        for number in range(first, first + args.rounds):
            for route in ROUTES:
                if run_leg(args, route, number):
                    saved += 1
        report(args.log_dir, manual=True, with_map=args.with_map)
        if args.demo_dir:
            print(f"本次通过示教校验 {saved}/{2*args.rounds} 段。")
    else:
        run_leg(args, args.route, args.round)


def run_leg(args, route, number):
    direction = "去程 1 → 2" if route == "to_tray_2" else "回程 2 → 1"
    print(f"\n轮次 {number or '-'}  {direction}  {'odom + map' if args.with_map else 'odom'}", flush=True)
    target = None
    if args.demo_dir:
        path = args.demo_dir / f"round_{number}" / f"{route}.json"
        if path.exists():
            sys.exit(f"{path} 已存在，未覆盖。请指定其他示教目录或从未录制的路段续录。")
    else:
        try:
            target = preview_route(route, args.dir)
        except FileNotFoundError:
            print(f"{route} 未找到示教文件，继续记录，跳过单段到位判断。", flush=True)
    log = MoveLog(args.log_dir, number, route, target)
    record_manual(args, log)
    if args.demo_dir:
        try:
            log.export_demo(path)
        except ValueError as exc:
            print(f"第 {number} 轮 {route} 未通过示教校验，已保留原始记录。{exc}", flush=True)
            return False
    return True


def record_manual(args, log):
    print("请保持网页控制台接管。Python 只记录，不会启动或停止底盘。", flush=True)
    try:
        if args.with_map:
            samples = capture_from_server(args.server, with_map=True)
        else:
            samples = capture_from_server(args.server)
    except (EOFError, KeyboardInterrupt):
        sys.exit("已取消记录，请通过网页控制台停车。")
    except Exception as exc:
        sys.exit(f"只读采集失败，请通过网页控制台确认停车。{exc}")
    log.save_manual(samples, with_map=args.with_map)
    if args.measure:
        log.measure()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已取消记录，请通过网页控制台停车。")
    except Exception as exc:
        sys.exit(f"录制失败，{exc}")
