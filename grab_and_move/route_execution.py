"""标准路线和空爪验证共用的逐阶段闭环执行。底盘必须绑定已授权的会话。"""

from dataclasses import dataclass
from math import degrees, radians
from time import monotonic, sleep

from robot.base_velocity import VelocityBase, VelocityGuard, VelocityUpdateTimeout
from robot.errors import MapStreamUnavailable, RobotError, StopUnconfirmed, TransientReadError

from .routes import BaseGoal, angle
from .tracking import (DRIVE_TOL_RAD, MAX_DEVIATION_M, POSITION_TOL_M, ROTATION_TOL_RAD,
                       TrackingError, pose_error, track_drive, track_rotation)

PERIOD = .10
MAX_GAP = .25
FIRST_TURN_TOL_M = .05
# 仅用于标准路线的阶段验收，不改变跟踪器的停车距离和越线判定。
STAGE_POSITION_TOL_M = .03
END_POSITION_TOL_M = (FIRST_TURN_TOL_M,) + (STAGE_POSITION_TOL_M,) * 4
START_TOLERANCES = {
    1: (FIRST_TURN_TOL_M, radians(3)),
    2: (FIRST_TURN_TOL_M, radians(3)),
    3: (STAGE_POSITION_TOL_M, radians(3)),
    4: (STAGE_POSITION_TOL_M, radians(1)),
    5: (STAGE_POSITION_TOL_M, radians(3)),
}


@dataclass(frozen=True)
class Checkpoint:
    stage: int
    pose: BaseGoal
    progress_m: float
    settle_only: bool = False  # 到点零速已应答，尚未完成停稳验收
    stop_anchor: BaseGoal | None = None  # 旧版恢复首帧报移动时，保留此前已复核的停稳位置


class RecoveryPoseGap(RobotError):
    """仅停车复核循环可以丢弃本轮采样后重试。"""

    def __init__(self, gap_ns):
        self.gap_ms = gap_ns / 1e6
        super().__init__(f"恢复检查期间地图位姿断帧，帧间隔 {self.gap_ms:.3f} ms，"
                         f"上限 {MAX_GAP*1000:g} ms")


class ZeroAckLost(StopUnconfirmed):
    """Only a transport failure while sending an explicit SDK zero can enter this path."""

    def __init__(self, source, started, reason):
        self.started = started
        self.record = dict(source=source, elapsed_ms=1000*(monotonic()-started), error=reason)
        super().__init__(f"SDK 零速应答丢失（{source}，{reason}）")


def transport_error_name(exc):
    """gRPC is optional in offline runs. Match the RPC status, not exception text."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return type(exc).__name__
    code = getattr(exc, "code", None)
    reason = getattr(code(), "name", None) if callable(code) else None
    return reason if reason in ("DEADLINE_EXCEEDED", "UNAVAILABLE") else None


def request_zero(base, source):
    """Never classify a rejected command or a nonzero write as a lost zero reply."""
    started = monotonic()
    try:
        base.stop_base()
    except Exception as exc:
        reason = transport_error_name(exc)
        if reason is None:
            raise
        raise ZeroAckLost(source, started, reason) from exc


def as_goal(p):
    return BaseGoal(p.x_m, p.y_m, p.yaw_rad)


def point(p):
    return [p.x_m, p.y_m, p.yaw_rad]


def wait_period(t):
    sleep(max(0., t+PERIOD-monotonic()))


def verify_start(start, expected, *, stage_index=None):
    """标准路线传阶段编号，独立分项试验默认 2.5 cm。"""
    d, a = pose_error(start, expected)
    pos_tol, yaw_tol = START_TOLERANCES.get(stage_index, (.025, radians(3)))
    # 地图坐标相减时，恰好 5 cm 可能表示为 0.050000000000000044 m。
    if d > pos_tol + 1e-12 or abs(a) > yaw_tol:
        raise RobotError(f"起点不符，位置偏差 {100*d:.2f} cm，航向差 {degrees(a):+.2f}°")


def verify_end(index, stage, distance_m, yaw_error_rad, *, standard_route=True):
    """各阶段停稳后，按该阶段的容差验收位置和航向。"""
    if stage is None:
        pos_tol, yaw_tol = .005, radians(.5)
    else:
        turning = stage.kind == "ROTATE"
        pos_tol = END_POSITION_TOL_M[index-1] if standard_route else (.03 if turning else POSITION_TOL_M)
        yaw_tol = ROTATION_TOL_RAD if turning else DRIVE_TOL_RAD
    if distance_m > pos_tol + 1e-12 or abs(yaw_error_rad) > yaw_tol:
        raise RobotError(f"阶段 {index} 停稳后位置或航向超差")


def stable_pose(pose, anchor):
    return anchor.distance(pose) <= .005 and abs(angle(anchor.yaw_rad-pose.yaw_rad)) <= radians(.5)


def wait_stationary(read, timeout=3., *, min_samples=2):
    """在一次观察窗口内确认停稳。read 返回经过校验的位姿和运动标志。"""
    end = monotonic()+timeout
    anchor = None
    while monotonic() < end:
        t = monotonic()
        pose, moving = read()
        now = monotonic()
        if now >= end:
            break
        if moving:
            anchor = None
        elif anchor is None or not stable_pose(pose, anchor):
            anchor, since = pose, now
            consecutive = 1
        else:
            consecutive += 1
            if now-since >= .35 and consecutive >= min_samples:
                return pose
        wait_period(t)
    raise StopUnconfirmed("未确认底盘停稳")


def stationary(base, guard, timeout=3., *, recovering=False):
    """以本轮新采样确认停稳，断点恢复时还要核实帧间隔。"""
    previous_ns = None

    def read():
        nonlocal previous_ns
        moving = guard.health()
        frame = base.get_map_pose()
        pose = as_goal(frame)
        if recovering:
            if previous_ns is not None:
                gap_ns = frame.stamp_ns - previous_ns
                if gap_ns <= 0:
                    raise RobotError("恢复检查期间地图位姿时间戳未递增")
                if gap_ns > MAX_GAP*1e9:
                    raise RecoveryPoseGap(gap_ns)
            previous_ns = frame.stamp_ns
        return pose, moving

    return wait_stationary(read, timeout, min_samples=4 if recovering else 2)


def stage_command(stage, pose, progress):
    """恢复首帧传 None，只按当前地图位姿和本段目标计算速度及进度。"""
    if stage.kind == "ROTATE":
        # 只在停车恢复时排除定位落在其他区域的情况，转动中不检查转向中心。
        if progress is None and pose.distance(stage.goal) > MAX_DEVIATION_M:
            raise RobotError("恢复位置偏离当前转向区域")
        turned = angle(pose.yaw_rad-stage.start.yaw_rad)
        low, high = sorted((0., stage.delta_yaw_rad))
        if not low-radians(3) <= turned <= high+radians(3):
            raise RobotError("转向反向或超出计划转角")
        return track_rotation(pose, stage.goal), 0.
    try:
        return track_drive(pose, stage, progress)
    except TrackingError as exc:
        if progress is not None:
            raise
        raise RobotError(f"恢复位姿无法跟踪当前行驶段，{exc}") from exc


def within_stop_tolerance(pose, stopped):
    d, a = pose_error(pose, stopped)
    return d <= .025 + 1e-12 and abs(a) <= radians(3)


def verify_still(pose, stopped):
    """仅比较本轮确认停稳之后的两次新读数，防止发车前发生跳变。"""
    if not within_stop_tolerance(pose, stopped):
        d, a = pose_error(pose, stopped)
        raise RobotError(f"停稳后位姿跳变，位置变化 {100*d:.2f} cm，航向变化 {degrees(a):+.2f}°")


def map_frame_gap(previous: BaseGoal, current: BaseGoal, gap_ns: int) -> bool:
    """仅时间超限可恢复。断帧再久也不能扩大正常控制周期内的位姿变化上限。"""
    if gap_ns <= 0:
        raise RobotError("行驶中地图位姿时间戳未递增")
    dt = min(gap_ns, MAX_GAP * 1e9) / 1e9
    d, a = pose_error(previous, current)
    if d > .015 + .15*dt or abs(a) > radians(2) + .30*dt:
        raise RobotError(f"行驶中地图位姿跳变，位置变化 {100*d:.2f} cm，航向变化 {degrees(a):+.2f}°")
    return gap_ns > MAX_GAP * 1e9


def run_stage(base, guard, log, index, stage, *, standard_route, recover=None,
              started=None, stopped_pose=None, recover_watchdog=None, wait_resume=None):
    changed = monotonic()
    start = changed if started is None else started
    progress = None if stopped_pose is not None else 0.
    anchor = stopped_pose or (stage.start if stage else None)
    last = None
    while True:
        t = monotonic()
        before = t
        source = "guard.health"
        rejected = None
        try:
            moving = guard.health()
            source = "get_map_pose"
            before = monotonic()
            sample = base.get_map_pose()
            p = as_goal(sample)
            if last is not None:
                gap_ns = sample.stamp_ns - last.stamp_ns
                if map_frame_gap(as_goal(last), p, gap_ns):
                    message = f"行驶中地图位姿断帧，帧间隔 {gap_ns/1e6:.3f} ms，上限 {MAX_GAP*1000:g} ms"
                    if not standard_route or recover is None:
                        raise RobotError(message)
                    # 断帧没有对应的速度指令，不能占用最后一条已应答采样的位置。
                    rejected = dict(map_gap_ms=gap_ns/1e6, pose=point(p), stamp_ns=sample.stamp_ns)
                    raise TransientReadError(message)
        except (TransientReadError, MapStreamUnavailable) as exc:
            elapsed_ms = 1000*(monotonic()-before)
            try:
                if last is None or stage is None:
                    raise
                if recover_watchdog:
                    request_zero(base, "feedback")
                else:
                    base.stop_base()
                guard.disarm()
            finally:
                if log is not None:
                    log.setdefault("feedback_errors", []).append({
                        "stage": index, "t": before-log["start"], "source": source,
                        "elapsed_ms": elapsed_ms, "error": str(exc), **(rejected or {})})
            if recover is None or not isinstance(exc, TransientReadError):
                raise
            anchor = recover(base, guard, Checkpoint(index, as_goal(last), progress), exc)
            progress = None
            changed, last = monotonic(), None
            wait_period(changed)
            continue
        if (last is None and progress is None and standard_route and wait_resume is not None
                and (moving or not within_stop_tolerance(p, anchor))):
            # 已有零速应答。复核样本不属于运动指令，保留原停稳锚点并在通过后重新取帧。
            wait_resume(base, index, anchor, p, moving)
            changed = monotonic()
            wait_period(changed)
            continue
        if log is not None:
            row = dict(t=t-log["start"], stage=index, pose=point(p), stamp_ns=sample.stamp_ns,
                       read_ms=1000*(monotonic()-before), moving=moving)
            log["samples"].append(row)
        if stage is None:
            d, a = pose_error(p, BaseGoal(*log["origin"]))
            if moving or d > .005 or abs(a) > radians(.5):
                raise RobotError("零速测试中发生移动")
            v = w = 0.
            reached = t-start >= 1.
        else:
            if last is None:
                if progress is not None:
                    verify_start(p, stage.start, stage_index=index if standard_route else None)
                else:
                    verify_still(p, anchor)
                    if moving:
                        raise RobotError("恢复前底盘未停稳")
            cmd, progress = stage_command(stage, p, progress)
            reached = cmd.reached
            # 两个通道使用同一限速，等比例保留曲率。
            scale = max(1., cmd.v/.05, abs(cmd.w)/.12)
            v, w = cmd.v/scale, cmd.w/scale
            d, a = pose_error(anchor, p)
            if d > .005 or abs(a) > radians(.5):
                anchor, changed = p, t
            if not reached and t-changed > 2.:
                raise RobotError("连续 2 秒无进展")
        if log is not None:
            row.update(v=v, w=w, progress_m=progress)
        guard.check()
        sent = monotonic()
        if reached:
            if recover_watchdog and last is not None:
                try:
                    request_zero(base, "stage_end")
                except ZeroAckLost as exc:
                    # 已进入到点停车，只做复核和本阶段验收，不能再次追点。
                    recover_watchdog(base, guard, Checkpoint(index, p, progress), exc)
                    row["zero_recovered"] = True
                    break
            else:
                base.stop_base()
        else:
            if v or w:
                guard.arm(MAX_GAP)
            base.set_base_velocity(v, w)
        if log is not None:
            row["write_ms"] = 1000*(monotonic()-sent)
        guard.check()
        if reached:
            guard.disarm()
            wait_period(t)
            break
        # 只有已获写入应答的运动采样可作为下一轮的断点。
        last = sample
        wait_period(t)

    try:
        actual = stationary(base, guard)
    except TransientReadError as exc:
        if recover_watchdog is None or isinstance(exc, MapStreamUnavailable):
            raise
        # 已发零速。只重做停稳复核，不再追点或重发本阶段运动指令。
        actual = recover_watchdog(base, guard, Checkpoint(index, p, progress, settle_only=True), exc)
    _finish_stage(log, index, stage, actual, start, sent, standard_route)


def _finish_stage(log, index, stage, actual, start, sent, standard_route):
    goal = stage.goal if stage else BaseGoal(*log["origin"])
    d, a = pose_error(actual, goal)
    if log is not None:
        result = dict(stage=index, goal=point(goal), actual=point(actual), distance_cm=100*d,
                      yaw_deg=degrees(a), settle_ms=1000*(monotonic()-sent), duration_s=monotonic()-start)
        log["stages"].append(result)
    verify_end(index, stage, d, a, standard_route=standard_route)
    if log is not None:
        print(f"阶段 {index} 停稳，误差 {d*100:.2f} cm / {degrees(a):+.2f}°", flush=True)


def follow_stages(base: VelocityBase, guard: VelocityGuard, plan_for, *, log=None,
                  resume: Checkpoint | None = None, recover=None, recover_watchdog=None, wait_resume=None):
    """先校验起点，再切速度模式。只有零速试验允许空计划。"""
    origin = stationary(base, guard, recovering=bool(resume))
    if log is not None:
        log.setdefault("origin", point(origin))
    plan = plan_for(origin)
    standard_route = len(plan) == len(END_POSITION_TOL_M)
    if not standard_route or log is None:
        recover_watchdog = None
    if resume:
        if resume.stop_anchor is not None:
            verify_still(origin, resume.stop_anchor)
        if not 1 <= resume.stage <= len(plan):
            raise RobotError("续跑阶段无效")
        if not resume.settle_only:
            stage_command(plan[resume.stage-1], origin, None)
    elif plan:
        verify_start(origin, plan[0].start, stage_index=1 if standard_route else None)
    elif log is None or log.get("trial") != "zero":
        raise RobotError("缺少运动阶段")
    sleep(PERIOD)
    with base.velocity_mode():
        mode_ready = monotonic()
        ready = stationary(base, guard, recovering=bool(resume))
        verify_still(ready, origin)
        if resume and resume.stop_anchor is not None:
            verify_still(ready, resume.stop_anchor)
        for i, stage in enumerate(plan or (None,), 1):
            if resume and i < resume.stage:
                continue
            if resume and i == resume.stage and resume.settle_only:
                # 定位中断后已重新接管并确认停稳，直接验收，不能再次追点。
                _finish_stage(log, i, stage, ready, mode_ready, mode_ready, standard_route)
                continue
            sleep(PERIOD)
            started = monotonic()
            stopped_pose = ready if resume and i == resume.stage else None
            while True:
                try:
                    run_stage(base, guard, log, i, stage, standard_route=standard_route,
                              recover=recover, started=started, stopped_pose=stopped_pose,
                              recover_watchdog=recover_watchdog, wait_resume=wait_resume)
                    break
                except (VelocityUpdateTimeout, ZeroAckLost) as exc:
                    # 只从当前阶段已应答的运动断点恢复。非零写入异常和模式切换失败不走此分支。
                    if not (recover_watchdog and log["samples"]):
                        raise
                    last = log["samples"][-1]
                    if last["stage"] != i or "write_ms" not in last or not (last["v"] or last["w"]):
                        raise
                    checkpoint = Checkpoint(i, BaseGoal(*last["pose"]), last["progress_m"])
                    stopped_pose = recover_watchdog(base, guard, checkpoint, exc)
