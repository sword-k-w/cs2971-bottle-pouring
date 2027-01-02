"""托盘 1 → 托盘 2 → 托盘 1 空爪联测。仅摆出倒液姿态，不抓瓶、不倾倒。"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from time import monotonic, sleep

from grab_and_move import BaseGoal, finish_move, load_standard_route, prepare_move, prepare_pour_pose
from grab_and_move.console_feedback import (MAX_READING_AGE_S, TelemetryUnavailable, finite_number,
                                            fresh_stamp, pose_observer)
from grab_and_move.pick_confirmation import HumanConfirmation
from grab_and_move.pour_console import ModeFeedbackTimeout, ReleaseDenied
from grab_and_move.prepare_pour import POUR_POSE_DEG, RIGHT_POUR_POSE_DEG, pour_targets, joint_degrees
from grab_and_move.route_execution import verify_start
from grab_and_move.test import live_compare
from grab_and_move.test.chassis_console import ChassisConsole
from grab_and_move.test.pick_console import confirm_site_warnings, healthy, site_warnings
from grab_and_move.tools import RUNS
from robot.errors import RobotError, RobotTimeout


CARRY = (("to_tray_2", "移动到托盘 2"),)
OUTBOUND = (
    ("prepare", "准备移动"),
    *CARRY,
    ("finish", "移动结束"),
    ("pour_pose", "准备倾倒"),
)
RETURN = (
    ("prepare", "准备移动"),
    ("return_home", "移动到托盘 1"),
    ("finish", "移动结束"),
)
STEPS = OUTBOUND + RETURN
HOME_DEG = {side: (0.,) * 6 for side in POUR_POSE_DEG}
JOINT_TOL_DEG = 3.


def joint_arrival(status, angles, targets, *, allow_pose=None):
    """Check the last completed joint task and feedback, never an in-flight cancellation."""
    job = status.get("job") or {}
    state = job.get("state")
    progress = job.get("progress")
    cancelled = (targets in (POUR_POSE_DEG, RIGHT_POUR_POSE_DEG) and state == "cancelled"
                 and finite_number(progress) and progress == 1.)
    # Only a new visual session may start after an earlier successful same-arm adjustment.
    pose = (allow_pose in ("left", "right") and targets == pour_targets(allow_pose)
            and job.get("kind") == "pose-"+allow_pose
            and job.get("side") == allow_pose and state == "succeeded"
            and finite_number(progress) and progress == 1.)
    if job.get("error") or not (pose or (job.get("kind") == "joints" and (state == "succeeded" or cancelled))):
        raise RobotError(f"关节任务完成状态无法确认，状态 {state}，进度 {progress}")
    finished = job.get("finished")
    if not finite_number(finished):
        raise RobotError("缺少关节任务完成时间")
    error = max(abs(q - target) for side in targets
                for q, target in zip(angles[side], targets[side], strict=True))
    fresh = all(status["reading_times"][side + "_joints"] >= finished for side in targets)
    return fresh and error <= JOINT_TOL_DEG, error


def _pose_feedback(console, required, mode_server):
    try:
        status = console.ready(required=required)
        return status, status["readings"]["mode"].get("mode")
    except ModeFeedbackTimeout as exc:
        if mode_server is None:
            raise
        console.report(f"{exc}，通过 SDK 只读复核机械臂模式。")

    started = monotonic()
    mode = live_compare.read_manipulator_mode(mode_server)
    if mode != 1:
        raise RobotError(f"SDK 实测机械臂模式 {mode}，续跑要求关节位置模式 1")
    # Discard the entire expired snapshot. A newly available console reading
    # must agree with the SDK before the original pose checks can proceed.
    status = console.ready(required=tuple(key for key in required if key != "mode"))
    if monotonic() - started > MAX_READING_AGE_S:
        raise RobotTimeout("复核姿态期间 SDK 机械臂模式反馈过期")
    try:
        fresh_stamp(status, "mode")
    except TelemetryUnavailable:
        pass
    else:
        current = status["readings"]["mode"]["mode"]
        if type(current) is not int or current != mode:
            raise RobotError("控制台与 SDK 机械臂模式不一致")
    console.report("SDK 已确认机械臂处于关节位置模式 1，未切换模式。")
    return status, mode


def check_pose(console, *, height=None, targets=None, held=None, for_drive=False,
               verified_warnings=None, release_job_id=None, mode_server=None):
    """每次交接都在释放控制权后读取反馈，等待动作结束后的关节采样。"""
    observe = pose_observer(held, logging.getLogger(__name__))
    required = ("health", "lift", "mode", "left_joints", "right_joints")
    if held:
        required += (held + "_grip",)
    warnings = None
    deadline = monotonic() + 5.
    while True:
        status, mode = _pose_feedback(console, required, mode_server)
        observe(status)
        job = status.get("job") or {}
        if status.get("owned") is not False or job.get("state") in ("running", "pending"):
            raise RobotError("控制权未释放或仍有任务")
        readings = status["readings"]
        if type(mode) is not int or mode != 1:
            raise RobotError("请先切换至关节位置模式")
        actual = readings["lift"].get("position")
        if not finite_number(actual) or (height is not None and abs(actual - height) > .005):
            raise RobotError(f"升降高度不符，实测 {actual} m，目标 {height} m")
        angles = {side: joint_degrees(status, side) for side in HOME_DEG}
        if release_job_id is not None:
            # 移动结束只有升降任务，仍须核实双臂保持回零。移动准备可能在右臂回零后失去租约。
            kind = "lift" if targets is None else "joints"
            finished = job.get("finished")
            if (job.get("id") != release_job_id or job.get("kind") != kind
                    or job.get("state") != "succeeded" or job.get("error")
                    or not finite_number(finished) or status.get("mine") is not False):
                raise RobotError("释放异常后无法确认原任务成功结束或控制权已释放")
            if any(status["reading_times"][key] < finished for key in required):
                if monotonic() >= deadline:
                    raise RobotTimeout("释放异常后未收到任务结束后的新姿态反馈")
                sleep(.2)
                continue
            if targets is None and max(abs(q) for arm in angles.values() for q in arm) > JOINT_TOL_DEG:
                raise RobotError("移动结束后双臂未保持回零姿态")
        if targets is None:
            break
        arrived, error = joint_arrival(status, angles, targets)
        if targets in (POUR_POSE_DEG, RIGHT_POUR_POSE_DEG):
            first = warnings is None
            if first:
                warnings = site_warnings(status)
            healthy(status, warnings=warnings)
            if first and warnings:
                if verified_warnings is None:
                    confirm_site_warnings(warnings, HumanConfirmation())
                elif not warnings <= verified_warnings:
                    raise RobotError("未经核实的组件告警")
                deadline = monotonic() + 5.
                continue  # Discard the snapshot taken before the operator's response.
        if arrived:
            break
        if monotonic() >= deadline:
            raise RobotTimeout(f"未确认双臂到位，最大关节偏差 {error:.2f}°")
        sleep(.2)
    console.stationary(for_drive=for_drive)
    if release_job_id is not None:
        last = console.status()
        final_job = last.get("job") or {}
        if (last.get("owned") is not False or last.get("mine") is not False
                or final_job.get("id") != release_job_id or final_job.get("state") != "succeeded"
                or final_job.get("error")):
            raise RobotError("停稳复核期间已被接管或任务已变化")
    print(f"已停稳，机身 {actual*100:.2f} cm，控制权已释放", flush=True)
    result = dict(height_m=actual, joints_deg=angles)
    if targets is not None:
        result.update(job_state=job["state"], max_error_deg=error)
        if job["state"] == "cancelled":
            print(f"上次关节任务 cancelled，进度 100%，停稳后实测最大偏差 {error:.2f}°，按实测到位。", flush=True)
    return result


def preflight(console, server, expected, *, for_drive=False):
    check_pose(console, for_drive=for_drive)
    check_start(console, server, expected)


def check_start(console, server, expected, *, auto_localize=False):
    log = dict(start=monotonic(), samples=[])
    with live_compare.sdk_transport(console, lambda: None, server=server) as base:
        live_compare.route_probe(console, base, log, auto_localize=auto_localize)
    for row in log["samples"]:
        verify_start(BaseGoal(*row["pose"]), expected, stage_index=1)
    print("连续 3 帧地图位姿符合本次路线起点要求。", flush=True)


def _pose_job(console, action, held, carry, step):
    """仅在释放控制权被拒绝时返回待复核的任务编号，不重复执行动作。"""
    try:
        if action == "prepare":
            prepare_move(console, held, carry=carry)
        elif action == "finish":
            finish_move(console, held, carry=carry)
        elif action == "pour_pose":
            prepare_pour_pose(console, held, empty_grippers_confirmed=held is None,
                              wait_for_success=True, carry=carry)
        else:
            raise ValueError("未知的姿态动作")
    except ReleaseDenied as exc:
        recovery = step["release_recovery"] = dict(error=str(exc), job_id=exc.job_id, verified=False)
        if exc.prior is not None:
            recovery["prior"] = f"{type(exc.prior).__name__} {exc.prior}"
            print("释放前异常", recovery["prior"], flush=True)
        if not exc.job_id:
            raise
        print(f"{exc}，只读复核原任务、控制权、负载和目标姿态。", flush=True)
        return exc.job_id
    return None


def _drive(console, server, step, auto_localize, drive_resume):
    step.update(samples=[], stages=[], backend="sdk", server=server)
    if drive_resume:
        step.update(resume_stage=drive_resume.stage, resume_progress_m=drive_resume.progress_m)
    live_compare.execute(console, server, step, auto_localize=auto_localize,
                         resume=drive_resume, manual_resume=drive_resume is not None)
    if not step.get("stopped") or not step.get("released"):
        raise RobotError("未确认底盘停稳与控制权释放")


def run(console, server, log, *, steps=STEPS, held=None, auto_localize=False, drive_resume=None,
        route_session=None, carry=None, verified_warnings=None, progress=None):
    """姿态任务用 console。共享会话可为停稳复核和行驶提供独立的底盘授权。"""
    if drive_resume and (steps not in (CARRY, RETURN[1:]) or held not in ("left", "right")):
        raise ValueError("断点恢复仅允许单爪持瓶去程行驶或回程行驶及移动结束动作")
    offset = len(log["steps"])
    with ExitStack() as reservations:
        route = None
        for number, (action, label) in enumerate(steps, offset+1):
            # Keep the post-lift check and the following drive on one reservation.
            pose_job = action in ("prepare", "finish", "pour_pose")
            if pose_job:
                reservations.close()
                route = None
            if progress is None:
                print(f"[{number}/{offset+len(steps)}] {label}", flush=True)
            else:
                progress(action)
            step = {"trial": action, "start": monotonic(), "ok": False}
            log["steps"].append(step)
            job_id = _pose_job(console, action, held, carry, step) if pose_job else None
            height = .40 if action in ("finish", "pour_pose") else .50
            targets = HOME_DEG if action == "prepare" else None
            if action == "pour_pose":
                targets = pour_targets(held)

            if route is None:
                route = console if route_session is None else reservations.enter_context(route_session(action))
            if not pose_job:
                step["arm"] = held
                _drive(route, server, step, auto_localize, drive_resume)
            step["pose"] = check_pose(route, height=height, targets=targets, held=held,
                                      verified_warnings=verified_warnings, release_job_id=job_id)
            if job_id is not None:
                step["release_recovery"]["verified"] = True
                print("释放异常后复核通过，继续下一阶段，不重发姿态指令。", flush=True)
            step.update(ok=True, duration_s=monotonic() - step["start"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", help="SDK 地址 HOST:50051")
    parser.add_argument("--console-port", type=int, default=8088)
    parser.add_argument("--log-dir", type=Path, default=RUNS/"round_trip")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读核对空爪状态、停稳和起点")
    mode.add_argument("--execute-empty", action="store_true", help="输入 GO 后执行一次空爪往返")
    args = parser.parse_args(argv)
    if (args.check or args.execute_empty) and not args.server:
        parser.error("现场检查或执行需要 --server HOST:50051")
    try:
        out, back = (load_standard_route(name) for name in ("to_tray_2", "return_home"))
        if out.map_name != back.map_name or out.goal != back.start or back.goal != out.start:
            raise RobotError("往返路线地图或端点不一致")
        print(out.map_name, " → ".join(label for _, label in STEPS))
        if not args.execute_empty and not args.check:
            print("路线校验通过，未连接真机。")
            return 0
        console = ChassisConsole(args.server, args.console_port)
        print("只读检查，未申请控制权", flush=True)
        preflight(console, args.server, out.start, for_drive=args.check)
        if args.check:
            return 0
        print("请确认定位地图为 tray_map_01、位于托盘 1 起点、已停用内置位置规划、双爪空载，"
              "升降、双臂及往返路线全程净空，有人值守实体急停。")
        print("将连续执行 7 步。底盘短暂读数故障时可能停车复核后自动续跑。Ctrl+C 中止。")
        if input("满足全部条件后输入 GO，其他输入取消：").strip() != "GO":
            print("已取消，未申请控制权。")
            return 1
        now = datetime.now().astimezone()
        args.log_dir.mkdir(parents=True, exist_ok=True)
        path = args.log_dir / f"round_trip_{now:%Y%m%d_%H%M%S_%f}.json"
        log = dict(time=now.isoformat(), server=args.server, map_name=out.map_name, steps=[], ok=False)
        with path.open("x", encoding="utf-8") as f:
            try:
                # 确认期间可能已移动或丢失定位，首个升降动作前重新校验。
                preflight(console, args.server, out.start)
                run(console, args.server, log)
                log["ok"] = True
            except BaseException as exc:
                log["error"] = f"{type(exc).__name__} {exc}"
                raise
            finally:
                print("联测记录", path)
                json.dump(log, f, ensure_ascii=False, allow_nan=False, indent=2)
        print("7 步完成，已返回托盘 1，机身降至 40 cm。")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("已中断，请现场核实停稳。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"联测中止，{type(exc).__name__} {exc}。请现场核实状态。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    raise SystemExit(main())
