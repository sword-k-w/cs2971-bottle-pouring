"""底盘 A/B 验证。默认离线，启动定位、只读检查与空爪运动为独立操作。"""

import argparse
from contextlib import contextmanager
from datetime import datetime
from functools import partial
import json
from math import ceil, cos, degrees, hypot, radians, sin
from pathlib import Path
from statistics import median
import sys
from time import monotonic

from grab_and_move.routes import BaseGoal, ROUTES, Stage, angle, load_standard_route
from grab_and_move.test.console_replay import ReplayConsole
from grab_and_move.test.route_recovery import read_checkpoint, recover_feedback
from grab_and_move.tools import RUNS
from grab_and_move.tools.move_log import read_ground_error
from grab_and_move.route_execution import follow_stages, point, verify_start, wait_period
from robot.base_velocity import ConsoleVelocityBase, SdkVelocityBase, VelocityGuard, _parse_pose
from robot.errors import RobotError

BACKENDS = ("sdk", "console")
TRIALS = ("zero", "turn", "drive", *ROUTES)


@contextmanager
def transport(console, kind, check, *, server, log=None):
    """只共享 HTTP 租约与安全检查。SDK 测试仅建立底盘通道，不初始化双臂。"""
    def request(path, body, timeout):
        start = monotonic()
        try:
            result = console._call(path, body, timeout_s=timeout)
        except Exception as exc:
            if log is not None:
                log.setdefault("request_errors", []).append(dict(
                    path=path, elapsed_ms=1000*(monotonic()-start), error=str(exc)))
            raise
        if log is not None and path in ("drive/enable", "drive/disable"):
            log.setdefault("mode_ms", {})[path] = 1000*(monotonic()-start)
        return result

    if kind == "console":
        yield ConsoleVelocityBase(request, check)
    elif kind == "sdk":
        import grpc
        import x2robot.sdk as sdk

        with grpc.insecure_channel(server.removeprefix("x2://"),
                                   options=(("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0))) as ch:
            yield SdkVelocityBase(request, check, chassis=sdk.ChassisControllerStub(ch), sdk=sdk)
    else:
        raise ValueError(kind)


def start_localization(console):
    """仅经控制台服务启动标准路线的定位，释放控制权后验证位姿流。"""
    name = load_standard_route("to_tray_2").map_name
    state = console.ready()
    if state.get("owned") is not False or (state.get("drive") or {}).get("enabled") is not False:
        raise RobotError("请先退出速度遥控并让当前会话释放控制权")
    maps = console.rpc("Navigation/GetMapList", timeout_s=3.)
    if (maps.get("header", {}).get("is_success") is not True
            or not isinstance(maps.get("map_list"), list)):
        raise RobotError("无法确认机器人上的地图列表")
    if name not in maps["map_list"]:
        raise RobotError(f"机器人中没有地图 {name}")
    console.stationary()
    result = None
    attempted = False
    try:
        with console.control(motion=False):
            console.stationary()
            attempted = True
            try:
                result = console.rpc("Navigation/StartLocalization", timeout_s=8.,
                                     map_name=name, use_init_pose=False)
            except OSError as exc:
                print(f"启动定位应答未收到，{exc}。未重发，将只读检查位姿流。", file=sys.stderr)
    except TimeoutError as exc:
        if not attempted:
            raise RobotError(f"尚未发送定位请求，{exc}") from exc
        # A slow release may hide a successful or timed-out StartLocalization.
        print(f"释放控制权应答超时，{exc}。正在只读核实。", file=sys.stderr)
        try:
            released = console.ready().get("owned") is False
        except (OSError, RobotError):
            released = False
        if not released:
            raise RobotError("控制权释放未确认，请核实控制台状态，勿重复启动定位") from exc
    if result is not None and result.get("is_success") is not True:
        raise RobotError(f"启动定位未成功，{result.get('error_message') or '请检查定位状态'}")

    print(f"已释放控制权，等待 {name} 地图位姿更新。", flush=True)
    deadline = monotonic()+12.
    last = valid = 0
    reason = "未收到连续位姿"
    while monotonic() < deadline:
        t = monotonic()
        try:
            raw = console.rpc("ChassisController/GetPoseStream")
            p = _parse_pose(raw, console.status()["time"], last)
        except (OSError, RobotError, KeyError) as exc:
            valid = 0
            reason = str(exc)
        else:
            last = p.stamp_ns
            valid += 1
            if valid == 3:
                print(f"连续收到 3 帧有效 map 位姿，当前 ({p.x_m:.3f} m, {p.y_m:.3f} m, "
                      f"{degrees(p.yaw_rad):.1f}°)。可用 --check 对比两个通道。")
                if result is None:
                    raise RobotError(f"定位流已可用，但启动应答缺失，无法确认当前地图为 {name}。请勿重复启动")
                return
        wait_period(t)
    raise RobotError(f"未确认位姿流持续更新，{reason}。请稍后运行 --check")


def probe(console, base, log, count=30):
    """仅采样，无租约、无模式切换。坏帧单独计数，不将其复用于运动。"""
    console.ready()
    last = 0
    for _ in range(count):
        t = monotonic()
        row = {"t": t-log["start"]}
        phase = "GetPoseStream"
        try:
            raw = base._read()
            row["pose_ms"] = 1000*(monotonic()-t)
            phase = "控制台状态"
            now = console._call("status", timeout_s=.2)["time"]
            phase = "地图位姿校验"
            p = _parse_pose(raw, now, last)
            if monotonic()-t >= .2:
                raise RobotError("slow_map_feedback")
            last = p.stamp_ns
            row.update(pose=point(p), stamp_ns=last, age_ms=1000*now-last/1e6)
        except Exception as exc:
            row["failed_at"] = phase
            row["timeout"] = isinstance(exc, TimeoutError) or "DEADLINE_EXCEEDED" in str(exc)
            row["error"] = f"{type(exc).__name__} {exc}"
        row["read_ms"] = 1000*(monotonic()-t)
        log["samples"].append(row)
        wait_period(t)
    bad = [s for s in log["samples"] if "error" in s]
    if bad:
        if len(bad) == count and all(s["failed_at"] == "GetPoseStream" and s["timeout"] for s in bad):
            raise RobotError(f"GetPoseStream 全部 {count} 次超时，未收到地图位姿。"
                             "请确认 tray_map_01 定位已开启，未启动时可单独运行 --start-localization，"
                             "待定位稳定后重试 --check。")
        first = bad[0]
        reason = "超时" if first["timeout"] else first["error"]
        raise RobotError(f"{len(bad)}/{count} 帧无效，首个错误发生在{first['failed_at']}，{reason}")


class Guard(VelocityGuard):
    def __init__(self, console):
        self.next_heartbeat = 0.
        self.console = console
        super().__init__(stop=lambda: console._call("stop", {}, timeout_s=.25),
                         read_motion=self._motion, clock=monotonic)

    def _motion(self):
        if monotonic() >= self.next_heartbeat:
            self.console._call("control/heartbeat", {}, timeout_s=.2)
            self.next_heartbeat = monotonic()+1.
        return self.console.motion_flags()


def stages_for(trial, origin):
    if trial in ROUTES:
        return load_standard_route(trial).stages
    x, y, a = point(origin)
    if trial == "turn":
        goal = BaseGoal(x, y, angle(a+radians(12)))
        return (Stage("ROTATE", origin, goal, (), radians(12), 0.),)
    if trial == "drive":
        ref = tuple(BaseGoal(x+d*cos(a), y+d*sin(a), a) for d in (0., .05, .10, .15))
        return (Stage("DRIVE", origin, ref[-1], ref, 0., .15),)
    if trial == "zero":
        return ()
    raise ValueError(trial)


@contextmanager
def trial_control(console, log):
    """保留试验异常，单独记录归还控制权时的异常。故障后只读复核。"""
    acquired = False
    trial_error = None
    try:
        with console.control(lease_timeout_s=5.):
            acquired = True
            try:
                yield
            except BaseException as exc:
                trial_error = exc
                log["trial_error"] = f"{type(exc).__name__} {exc}"
                raise
    except BaseException as exc:
        if not acquired:
            raise
        if exc is not trial_error:
            log["release_error"] = f"{type(exc).__name__} {exc}"
        try:
            status = console.ready()
            log["released"] = status.get("owned") is False
            if not log["released"]:
                raise RobotError("控制台仍被占用或归还状态未知")
            console.stationary()
            log["stopped"] = True
            print("故障后只读复核通过，控制权已释放，底盘已停稳。", file=sys.stderr)
        except Exception as check_error:
            log["recheck_error"] = str(check_error)
            print("故障后复核失败，请立即现场核实。", check_error, file=sys.stderr)
        if trial_error is not None and exc is not trial_error:
            print("释放控制权时另有异常，", exc, file=sys.stderr)
            raise trial_error
        raise
    log["released"] = True


def execute(console, kind, server, log, *, resume=None):
    console.ready()
    console.stationary()
    guard = Guard(console)
    recover = None
    if kind == "sdk" and log["trial"] in ROUTES:
        recover = partial(recover_feedback, console, log)
        log["map_name"] = load_standard_route(log["trial"]).map_name
    with transport(console, kind, guard.check, server=server, log=log) as base:
        # Do not claim control or send a stop when localization is already offline.
        # Keep these samples separate from motion metrics and never use them to drive.
        precheck = log["precheck"] = {"start": log["start"], "samples": []}
        try:
            probe(console, base, precheck, count=3)
            if resume:
                for sample in precheck["samples"]:
                    verify_start(BaseGoal(*sample["pose"]), resume.pose)
        except (OSError, RobotError) as exc:
            raise RobotError(f"接管前定位检查失败，未申请控制权，未发送运动指令。{exc}") from exc
        with trial_control(console, log):
            try:
                with guard:
                    follow_stages(base, guard, lambda origin: stages_for(log["trial"], origin),
                                  log=log, recover=recover, resume=resume)
                    console.stationary()
                    log["stopped"] = True
            except BaseException:
                try:
                    console._call("stop", {}, timeout_s=.25)
                    console.stationary()
                    log["stopped"] = True
                except Exception as exc:
                    log["stop_error"] = str(exc)
                    print("停车未确认，立即在现场核实并准备急停。", file=sys.stderr, flush=True)
                raise


def metrics(log):
    rows = log["samples"]
    good = [r for r in rows if "stamp_ns" in r]
    out = {"samples": len(rows), "valid": len(good)}
    intervals = [b["t"]-a["t"] for a, b in zip(good, good[1:]) if a.get("stage") == b.get("stage")]
    if intervals and sum(intervals) > 0:
        out["hz"] = len(intervals)/sum(intervals)
    for key in ("read_ms", "write_ms"):
        values = sorted(r[key] for r in rows if key in r and not r.get("error"))
        if values:
            out[key+"_p50"] = median(values)
            out[key+"_p95"] = values[ceil(.95*len(values))-1]
    if log["stages"]:
        out["settle_ms"] = max(s["settle_ms"] for s in log["stages"])
        out["distance_cm"] = log["stages"][-1]["distance_cm"]
        out["abs_yaw_deg"] = abs(log["stages"][-1]["yaw_deg"])
        out["duration_s"] = sum(s["duration_s"] for s in log["stages"])
    if log.get("ground_error") is not None:
        x, y, yaw = log["ground_error"]
        out.update(ground_cm=hypot(x, y), ground_deg=abs(yaw))
    return out


def report(logs):
    print("同项成功试验的中位数，耗时单位 ms，缺测用 - 表示")
    print("项目 通道 成功/总数 有效帧/总帧 采样Hz 读取P50/P95 指令P50/P95 最慢停稳 地图cm/° 地面cm/° 用时s")
    for trial in ("check", *TRIALS, *(f"{name}续跑" for name in ROUTES)):
        for backend in BACKENDS:
            group = [r for r in logs if r["trial"]+("续跑" if r.get("resume_from") else "") == trial
                     and r["backend"] == backend]
            if not group:
                continue
            ok = [r["metrics"] for r in group if r["ok"]]
            def value(key):
                values = [m[key] for m in ok if key in m]
                return f"{median(values):.2f}" if values else "-"
            good = sum(r["metrics"]["valid"] for r in group)
            total = sum(r["metrics"]["samples"] for r in group)
            print(trial, backend, f"{len(ok)}/{len(group)}", f"{good}/{total}", value("hz"),
                  value("read_ms_p50")+"/"+value("read_ms_p95"),
                  value("write_ms_p50")+"/"+value("write_ms_p95"),
                  value("settle_ms"), value("distance_cm")+"/"+value("abs_yaw_deg"),
                  value("ground_cm")+"/"+value("ground_deg"), value("duration_s"))


def run(args, kind):
    now = datetime.now().astimezone()
    trial = args.trial or "check"
    log = dict(time=now.isoformat(), backend=kind, trial=trial, server=args.server,
               start=monotonic(), samples=[], stages=[], stopped=None, ok=False)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"compare_{now:%Y%m%d_%H%M%S_%f}_{trial}_{kind}.json"
    # 在任何连接或动作之前确认日志可新建。
    with path.open("x", encoding="utf-8") as f:
        try:
            console = ReplayConsole(args.server, args.console_port)
            if args.check:
                with transport(console, kind, lambda: None, server=args.server) as base:
                    probe(console, base, log)
            else:
                if args.resume_from:
                    log["resume_from"] = str(args.resume_from)
                execute(console, kind, args.server, log, resume=args.checkpoint)
                if args.measure:
                    log["ground_error"] = read_ground_error()
            log["ok"] = True
        except KeyboardInterrupt:
            log["error"] = "用户中断"
            raise
        except Exception as exc:
            log["error"] = f"{type(exc).__name__} {exc}"
            print(kind, log["error"], file=sys.stderr)
        finally:
            log["metrics"] = metrics(log)
            json.dump(log, f, ensure_ascii=False, allow_nan=False, indent=2)
            print("记录", path)
    return log


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", help="HOST:50051，控制台与 SDK 使用相同主机")
    parser.add_argument("--console-port", type=int, default=8088)
    parser.add_argument("--backend", choices=BACKENDS, help="只读时默认依次测两种，执行时必须单选")
    parser.add_argument("--trial", choices=TRIALS, help="零速、左转 12°、前进 15 cm 或指定五阶段路线")
    parser.add_argument("--log-dir", type=Path, default=RUNS/"compare")
    parser.add_argument("--measure", action="store_true", help="执行完成并释放控制权后录入地面偏差")
    parser.add_argument("--resume-from", type=Path, help="从已停稳并释放的 SDK 标准路线故障日志续跑，默认仅离线校验")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start-localization", action="store_true",
                      help="通过控制台服务临时接管，启动 tray_map_01 定位并验证位姿流")
    mode.add_argument("--check", action="store_true", help="每通道只读采样 30 帧，不接管")
    mode.add_argument("--summary", action="store_true", help="离线比较同目录下的试验记录")
    mode.add_argument("--execute-empty", action="store_true", help="申请控制权，仅执行选定的空爪测试")
    args = parser.parse_args(argv)
    args.checkpoint = None
    if args.resume_from:
        if (args.backend != "sdk" or args.trial not in ROUTES or not args.server
                or args.check or args.summary or args.start_localization):
            parser.error("--resume-from 仅用于指定 --server、--backend sdk 和标准路线 --trial 的试验")
        try:
            args.checkpoint = read_checkpoint(args.resume_from, args.server, args.trial)
        except (OSError, ValueError, KeyError, IndexError, TypeError, RobotError) as exc:
            parser.error(f"断点校验失败，{exc}")
        cp = args.checkpoint
        print(f"{args.trial} 将从阶段 {cp.stage} 继续，最后记录位置 "
              f"({cp.pose.x_m:.3f} m, {cp.pose.y_m:.3f} m, {degrees(cp.pose.yaw_rad):.1f}°)")
    if args.measure and not args.execute_empty:
        parser.error("--measure 仅用于 --execute-empty")
    if args.start_localization:
        if not args.server or args.backend or args.trial:
            parser.error("--start-localization 需要 --server，不指定 --backend 或 --trial")
        try:
            start_localization(ReplayConsole(args.server, args.console_port))
        except (RobotError, OSError, ValueError, KeyError) as exc:
            print("定位启动或验证失败，", exc, file=sys.stderr)
            return 1
        return 0
    if args.summary:
        paths = sorted(args.log_dir.glob("compare_*.json"))
        logs = []
        for path in paths:
            try:
                logs.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                print("跳过不完整日志", path, file=sys.stderr)
        if not logs:
            print("暂无对比日志", args.log_dir)
        else:
            report(logs)
        return 0
    if not args.check and not args.execute_empty:
        for name in ROUTES:
            route = load_standard_route(name)
            print(name, route.map_name, len(route.stages), "阶段")
        print("离线校验完成，未连接真机。使用 --check --server HOST:50051 只读对比定位。")
        return 0
    if not args.server:
        parser.error("现场测试需要 --server HOST:50051")
    if args.check and args.trial:
        parser.error("--check 只读，不指定 --trial")
    if args.execute_empty:
        if not args.backend or not args.trial:
            parser.error("执行时必须指定 --backend 和 --trial")
        detail = {"zero": "进入速度模式，持续发送零速 1 s", "turn": "原地左转 12°",
                  "drive": "沿当前朝向前进 15 cm", "to_tray_2": "执行完整去程 1→2",
                  "return_home": "执行完整回程 2→1"}
        if args.trial in ROUTES:
            load_standard_route(args.trial)
        action = f"从阶段 {args.checkpoint.stage} 续跑 {args.trial}" if args.checkpoint else detail[args.trial]
        print(args.server, args.backend, action)
        if args.backend == "sdk" and args.trial in ROUTES:
            print("短暂读数故障时会发零速，复核通过后会自动续跑。需要终止时请按 Ctrl+C。")
        if args.checkpoint:
            print("请确认仍在原中断位置、地图与示教路线未变，将跳过已完成的阶段。")
        print("请确认 tray_map_01 定位正常、起点正确、空爪且双臂收好、内置位置规划已停用、"
              "网页已释放控制权，整个运动范围净空，现场有人值守实体急停。")
        if input("全部满足时输入 GO，其他输入取消：").strip() != "GO":
            print("已取消，未连接真机。")
            return 1
    logs = [run(args, k) for k in ((args.backend,) if args.backend else BACKENDS)]
    report(logs)
    return 0 if all(r["ok"] for r in logs) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("试验中断。如已开始运动，请现场核实停车。")
