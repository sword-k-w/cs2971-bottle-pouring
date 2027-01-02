"""Bounded GPT alignment and timed rotation under a caller-owned, monitored lease."""
from dataclasses import asdict, dataclass, replace
from math import ceil, dist, radians
from threading import Lock
from time import monotonic, sleep

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Slerp, Rotation

from robot.errors import RobotError
from robot.j6_limits import within_j6_return
from .console_feedback import finite_number
from .pick import PosePlanRejected
from .pick_gpt import EndPose, RejectedPlan
from .pick_motion import pose_error
from .pivot import (ALIGNMENT_LIMITS, J6_POUR_TILT_DEG, J6_SAMPLE_DEG, MAX_REPLANS_PER_STAGE, PLAN_LIMITS,
                    MOUTH_TOL_M, SPILL_LIMITS, ArmModel, Bottle, BottleClearanceError, GripFit, J6Preview, Pivot,
                    check, j6_tilt, make_pose, plan_tilt,
                    preview_j6, rotation, validate_motion, vector)


def pinch_error(measured, target, tcp):
    offset = tuple(map(float, tcp))
    return pose_error(measured.pinch(offset), target.pinch(offset))


def check_pose(measured, target, tcp, distance=.003, degrees=1., *, reason="两次位姿不一致"):
    d, a = pinch_error(measured, target, tcp)
    check(d <= distance and a <= degrees,
          f"{reason}，指垫偏差 {d*1000:.3f} mm（限 {distance*1000:g}），"
          f"转角偏差 {a:.3f}°（限 {degrees:g}°）")


MAX_OBSERVATION_RETRIES = 2


class ObservationDrift(RobotError):
    """The active arm changed after capture, before any command was sent."""


def check_capture_pose(current, captured, tcp):
    d, a = pinch_error(current, captured, tcp)
    check(d <= .005 and a <= 1., "持瓶臂位姿变化过大，不能沿用当前观测")
    if d > .001 or a > .3:
        raise ObservationDrift(f"采图后持瓶臂实测位姿变化，指垫位移 {d*1000:.3f} mm（限 1），"
                               f"转角变化 {a:.3f}°（限 0.3°）")


def _retry_observation(stage, retries, error):
    if stage not in ("grip", "approach"):
        raise error
    check(retries < MAX_OBSERVATION_RETRIES, f"[{stage}] 重新采图次数耗尽，未下发。{error}")
    print(f"[{stage}] {error}。丢弃未下发的规划，按最新实测位姿重新采图 "
          f"{retries+1}/{MAX_OBSERVATION_RETRIES}", flush=True)
    return retries + 1


@dataclass(frozen=True)
class Step:
    endpoint_m: float
    pinch_m: float
    rotation_deg: float
    start_tilt_deg: float
    end_tilt_deg: float

    @classmethod
    def measure(cls, start, end, tcp, bottle):
        distance, angle = pinch_error(start, end, tcp)
        return cls(dist(start.position_m, end.position_m), distance, angle,
                   bottle.angle(start), bottle.angle(end))

    def problem(self, limits):
        if self.pinch_m < .0002 and self.rotation_deg < .1:
            return "微调未产生有效变化，指垫位移和转角均过小"
        if (max(self.pinch_m, self.endpoint_m) > limits.step_m+1e-6
                or self.rotation_deg > limits.step_deg+.0001):
            return (f"步长超限，末端 {self.endpoint_m*1000:.3f} mm，指垫 {self.pinch_m*1000:.3f} mm"
                    f"（各限 {limits.step_m*1000:g} mm），整体转角 {self.rotation_deg:.3f}°"
                    f"（限 {limits.step_deg:g}°）")
        maximum = min(90., self.start_tilt_deg + limits.tilt_increase_deg)
        if self.end_tilt_deg > maximum+1e-6:
            return (f"倾角增量超限，瓶身 {self.start_tilt_deg:.3f}° → {self.end_tilt_deg:.3f}°"
                    f"（本步最高 {maximum:.3f}°）")
        return None


def check_move(model, bottle, view, target, rim, limits, *, approach_only=False, tracking=None):
    start = view.pose
    check(start.frame == target.frame, "粗调坐标系与持瓶臂不符")
    step = Step.measure(start, target, model.tcp, bottle)
    problem = step.problem(limits)
    if problem:
        raise PosePlanRejected(problem)
    max_tilt = min(90., step.start_tilt_deg + limits.tilt_increase_deg)
    q = np.deg2rad(view.active_joints)
    model.check_joints(q)
    check_pose(model.fk(q), start, model.tcp)
    interp = Slerp([0., 1.], Rotation.concatenate([rotation(start), rotation(target)]))
    if tracking is not None:
        # Test a second path in case the previous endpoint error repeats.
        # The current measured start and the actual command stay unchanged.
        goal, reached = tracking
        offset = np.subtract(reached.position_m, goal.position_m)
        drift = (rotation(reached) * rotation(goal).inv()).as_rotvec()
    samples = max(5, ceil(max(step.pinch_m, step.endpoint_m)/.002), ceil(step.rotation_deg/.4))
    for t in np.linspace(0., 1., samples+1):
        pose = make_pose((1-t)*np.array(start.position_m)+t*np.array(target.position_m), interp(t), start.frame)
        tilt = bottle.angle(pose)
        if approach_only and tilt >= J6_POUR_TILT_DEG:
            raise PosePlanRejected(f"粗调不得达到预计出液角 {J6_POUR_TILT_DEG}°")
        if tilt > max_tilt+1e-6:
            raise PosePlanRejected(f"插值倾角超限，本步最高 {max_tilt:.3f}°")
        try:
            bottle.check_gap(*bottle.geometry(pose, model.tcp), rim)
        except BottleClearanceError as exc:
            if t == 0:
                raise
            raise PosePlanRejected(f"候选路径 {t:.1%} 处{exc}") from exc
        if tracking is not None and t > 0:
            predicted = make_pose(pose.position_m + t*offset,
                                  Rotation.from_rotvec(t*drift) * rotation(pose), start.frame)
            try:
                bottle.check_gap(*bottle.geometry(predicted, model.tcp), rim)
            except BottleClearanceError as exc:
                raise PosePlanRejected(
                    f"若上一步跟踪偏差再次出现（末端高度偏差 {offset[2]*1000:+.2f} mm），"
                    f"候选路径 {t:.1%} 处{exc}") from exc
        new = model.solve(pose, q)
        check(np.max(abs(new-q)) <= radians(4), "微调逆解不连续")
        q = new
    return step


def check_adjustment(model, bottle, start, target, actual, joints, rim, stage):
    """Approach uses measured motion for acceptance and logs target error for diagnosis."""
    d, a = pinch_error(actual, target, model.tcp)
    end_error = dist(actual.position_m, target.position_m)
    print(f"[{stage}] 实测 {actual}，末端偏差 {end_error*1000:.3f} mm，"
          f"指垫偏差 {d*1000:.3f} mm，转角偏差 {a:.3f}°", flush=True)
    model.check_joints(joints)
    check_pose(model.fk(joints), actual, model.tcp, reason="关节正解与实测末端不一致")
    if stage != "approach":
        check_pose(actual, target, model.tcp, reason="精调实测末端与目标位姿不一致")
    step = Step.measure(start, actual, model.tcp, bottle)
    problem = step.problem(ALIGNMENT_LIMITS[stage])
    if problem:
        check(False, f"[{stage}] 已执行，实测{problem}，停止且不重发")
    bottle.check_gap(*bottle.geometry(actual, model.tcp), rim)
    return step


@dataclass(frozen=True)
class J6Sweep:
    """Last reachable joint angle along the checked arc, and any obstruction beyond it."""
    end_j6_deg: float
    obstruction: str | None = None


@dataclass(frozen=True)
class ApproachResult:
    pose: EndPose
    angle_deg: float
    moves: int
    preview: J6Preview
    rim_m: tuple[float, float, float]
    joints_deg: tuple[float, ...]
    bottle: Bottle  # Final fit used to compute this preview, in the gripper frame.
    sweep: J6Sweep | None = None

    def tilt_at_delta(self, delta_deg: float) -> float:
        direction = 1 if self.preview.end_j6_deg > self.joints_deg[5] else -1
        return j6_tilt(rotation(self.pose), self.bottle.axis_local, direction * delta_deg)

    def delta_for_tilt(self, goal_deg: float, limit_deg: float) -> float:
        """Solve for a relative J6 target on the verified increasing arc."""
        check(self.sweep is not None, "missing_j6_sweep")
        upper = min(abs(self.sweep.end_j6_deg - self.joints_deg[5]), limit_deg)
        maximum = self.tilt_at_delta(upper)
        check(self.tilt_at_delta(0.) < goal_deg <= maximum + 1e-9, "spill_retry_outside_j6_sweep")
        return upper if goal_deg >= maximum else brentq(lambda d: self.tilt_at_delta(d) - goal_deg, 0., upper)

    def with_j6_sweep(self, model: ArmModel, max_delta_deg: float) -> "ApproachResult":
        """Retain the onset prediction. Check only the remaining path for this hold."""
        check(self.preview.problem is None, "J6 粗调预览未通过")
        check(finite_number(max_delta_deg) and max_delta_deg > 0, "J6 转角范围无效")
        start = self.joints_deg[5]
        end = self.preview.end_j6_deg
        direction = 1 if end > start else -1
        predicted = abs(end - start)
        if max_delta_deg <= predicted:
            return replace(self, sweep=J6Sweep(start + direction * max_delta_deg))

        rim = vector(self.rim_m)
        previous = self.preview.pour_tilt_deg
        # Sample on a grid ending exactly at the requested limit, so a later
        # obstruction cannot discard an earlier whole-degree pulse.
        steps = ceil((max_delta_deg - predicted) / J6_SAMPLE_DEG)
        for i in reversed(range(steps)):
            delta = max_delta_deg - i * J6_SAMPLE_DEG
            target = start + direction * delta
            q = np.deg2rad((*self.joints_deg[:5], target))
            try:
                model.check_joints(q)
                pose = model.fk(q)
                tilt = self.bottle.angle(pose)
                check(tilt >= previous - 1e-6, "J6 倾倒路径不再增倾")
                mouth, axis = self.bottle.geometry(pose, model.tcp)
                self.bottle.check_gap(mouth, axis, rim)
            except RobotError as exc:
                return replace(self, sweep=J6Sweep(end, f"J6 转动 {delta:g}° 时{exc}"))
            end, previous = target, tilt
        return replace(self, sweep=J6Sweep(end))


def refine_spill(driver, planner, model, previous: ApproachResult, spill) -> ApproachResult:
    """One horizontal correction at the returned wrist, then an independent fresh-frame check."""
    bottle, rim = previous.bottle, vector(previous.rim_m)
    last_move = None
    for seq in (1, 2):
        view = driver.capture(seq)
        joints = vector(view.active_joints, 6)
        if last_move is None:
            drift = joints - previous.joints_deg
            check(max(abs(drift[:5])) <= .5 and within_j6_return(drift[5]), "倒偏微调前偏离 J6 起点")
        else:
            check_pose(view.pose, actual, model.tcp, .001, .3, reason="微调后位姿变化")
        q = np.deg2rad(joints)
        check_pose(model.fk(q), view.pose, model.tcp)
        mouth, axis = bottle.geometry(view.pose, model.tcp)
        bottle.check_gap(mouth, axis, rim)
        preview = preview_j6(model, bottle, view.active_joints, rim)
        reply = planner.plan(view, stage="approach", bottle=bottle, previous_rim=rim, j6_preview=preview,
                             spill=spill, last_move=last_move)
        driver.recheck()
        # Do not let the model move the cylinder or change the grasp to clear the preview.
        check(dist(reply["rim_m"], rim) <= bottle.center_tol_m, "倒偏复核量筒位置变化")
        observed_axis = vector(reply["axis"])
        check(dist(reply["mouth_m"], mouth) <= MOUTH_TOL_M and abs(np.linalg.norm(observed_axis)-1) < .01
              and axis @ observed_axis / np.linalg.norm(observed_axis) >= np.cos(radians(3)),
              "倒偏复核持瓶关系变化")
        target = EndPose(reply["frame"], tuple(reply["position_m"]), tuple(reply["rpy_deg"]))
        if last_move is not None:
            check(reply["action"] == "j6_ready" and not preview.problem,
                  f"倒偏微调后未通过 J6 复核，{preview.problem or reply['action']}")
            check_pose(view.pose, target, model.tcp, .001, .2)
            return ApproachResult(view.pose, bottle.angle(view.pose), 1, preview, previous.rim_m,
                                  tuple(view.active_joints), bottle)
        check(reply["action"] == "move", "检测到倒偏但未给出微调动作")
        check(abs(target.position_m[2] - view.pose.position_m[2]) <= 1e-6, "倒偏微调只允许水平移动")
        check_move(model, bottle, view, target, rim, SPILL_LIMITS, approach_only=True)
        predicted = preview_j6(model, bottle, np.rad2deg(model.solve(target, q)).tolist(), rim)
        check(not predicted.problem, f"倒偏微调目标未通过 J6 复核，{predicted.problem}")
        actual, measured = driver.move(target)
        step = check_adjustment(model, bottle, view.pose, target, actual, measured, rim, "spill")
        check(step.end_tilt_deg < J6_POUR_TILT_DEG, "倒偏微调实测倾角超限")
        last_move = dict(start=asdict(view.pose), target=asdict(target), actual=asdict(actual))


def align(driver, planner, model, *, approach_only=False) -> Pivot | ApproachResult:
    """Fit this hold before motion. Reserve the last fresh observation for validation."""
    fit = GripFit(planner.ref.bottle)
    seq = refreshes = 0
    while True:
        seq += 1
        initial = driver.capture(seq)
        reply = planner.plan(initial, stage="grip")
        try:
            driver.recheck()
            break
        except ObservationDrift as exc:
            refreshes = _retry_observation("grip", refreshes, exc)
    bottle = fit.observe(initial.pose, model.tcp, mouth_m=reply["mouth_m"], axis=reply["axis"])
    first_rim = previous_rim = None
    stages = (("approach", "j6_ready"),) if approach_only else (("approach", "near"), ("fine", "aligned"))
    for stage, done in stages:
        limits = PLAN_LIMITS[stage]
        distance = rotation_deg = 0.
        moves = replans = refreshes = 0
        rejected = []
        last_move = None
        tracking = clearance_review = None
        while True:
            seq += 1
            view = driver.capture(seq)
            if rejected:
                try:
                    check_capture_pose(view.pose, rejected[0].start, model.tcp)
                except ObservationDrift:
                    if stage != "approach":
                        raise
                    # The new frame is already available. Old rejections describe another start.
                    rejected.clear()
            preview = None
            if approach_only:
                check_pose(model.fk(np.deg2rad(view.active_joints)), view.pose, model.tcp)
                check(bottle.angle(view.pose) < J6_POUR_TILT_DEG, "粗调已达到预计出液角")
                preview = preview_j6(model, bottle, view.active_joints, previous_rim)
            reply = planner.plan(view, stage=stage, bottle=bottle, previous_rim=previous_rim, j6_preview=preview,
                                 rejections=tuple(rejected), last_move=last_move)
            try:
                driver.recheck()
            except ObservationDrift as exc:
                refreshes = _retry_observation(stage, refreshes, exc)
                rejected.clear()
                continue
            if clearance_review is not None:
                # A new GPT estimate alone cannot clear a known obstruction.
                # Recheck the fresh pose against the original fit and rim first.
                previous_bottle, previous_center = clearance_review
                check_pose(view.pose, tracking[1], model.tcp, .001, .3,
                           reason="净空复核时持瓶臂位姿不稳定")
                try:
                    previous_bottle.check_gap(*previous_bottle.geometry(view.pose, model.tcp), previous_center)
                except BottleClearanceError as exc:
                    raise BottleClearanceError(f"已执行，重新采图后当前姿态仍未通过，未下发新动作。{exc}") from exc
            observed = vector(reply["rim_m"])
            bottle = fit.observe(view.pose, model.tcp, mouth_m=reply["mouth_m"], axis=reply["axis"],
                                 lip_m=reply["pivot_m"] if stage == "fine" else None,
                                 aligned_rim=observed if reply["action"] == "aligned" else None)
            target = EndPose(reply["frame"], tuple(reply["position_m"]), tuple(reply["rpy_deg"]))
            if first_rim is None:
                first_rim = observed
            check(np.linalg.norm(observed-first_rim) <= .005, "量筒口估计不稳定")
            previous_rim = observed
            # Check before any retryable rejection, including an invalid first target or a 'near' reply.
            bottle.check_gap(*bottle.geometry(view.pose, model.tcp), observed)
            if approach_only:
                check(bottle.angle(view.pose) < J6_POUR_TILT_DEG, "粗调已达到预计出液角")
            if reply["action"] == done:
                check_pose(view.pose, target, model.tcp, .001, .2, reason="GPT 完成回复未原样返回当前位姿")
                if not approach_only:
                    break
            else:
                check(reply["action"] == "move" and moves < limits.max_moves, "对准阶段动作无效或轮数超限")
                if clearance_review is not None:
                    d, a = pinch_error(target, tracking[0], model.tcp)
                    check(d > 1e-9 or a > 1e-7, "GPT 重复了净空不足的已执行目标，未下发")
                for failure in rejected:
                    d, a = pinch_error(target, failure.target, model.tcp)
                    check(d > 1e-9 or a > 1e-7, f"GPT 重复了被拒绝的目标，未下发。{failure.error}")
            # Only a local rejection or a verified pre-motion rejection may replan.
            try:
                if reply["action"] == "j6_ready":
                    # Recompute with this frame's new grip fit and rim, not the hint sent to GPT.
                    result = preview_j6(model, bottle, view.active_joints, observed)
                    if result.problem:
                        raise PosePlanRejected(f"J6 起点未通过，{result.problem}")
                    return ApproachResult(view.pose, bottle.angle(view.pose), moves, result,
                                          tuple(observed.tolist()), tuple(view.active_joints), bottle)
                planned = check_move(model, bottle, view, target, observed, limits,
                                     approach_only=approach_only, tracking=tracking)
                if (distance+planned.pinch_m > limits.total_m+.00001
                        or rotation_deg+planned.rotation_deg > limits.total_deg+.001):
                    raise PosePlanRejected(f"累计行程超限，剩余指垫行程 {1000*(limits.total_m-distance):.3f} mm，"
                                           f"剩余转角 {limits.total_deg-rotation_deg:.3f}°")
                print(f"[{stage}] 第 {moves+1} 步目标 {target}", flush=True)
                actual, joints = driver.move(target)
            except PosePlanRejected as exc:
                check(replans < MAX_REPLANS_PER_STAGE, f"[{stage}] 重规划次数耗尽，未下发。{exc}")
                replans += 1
                rejected.append(RejectedPlan(seq, view.pose, target, str(exc)))
                print(f"[{stage}] 未下发，{exc}。重新采图规划 {replans}/{MAX_REPLANS_PER_STAGE}", flush=True)
                continue
            except ObservationDrift as exc:
                # LiveDriver can raise this only at its final pre-submit check.
                refreshes = _retry_observation(stage, refreshes, exc)
                rejected.clear()
                continue
            clearance_review = None
            try:
                measured = check_adjustment(model, bottle, view.pose, target, actual, joints, observed, stage)
            except BottleClearanceError as exc:
                if stage != "approach" or replans >= MAX_REPLANS_PER_STAGE:
                    raise
                # The job succeeded. Charge its actual travel and keep the
                # measurement separate from all unsent, rejected plans.
                measured = Step.measure(view.pose, actual, model.tcp, bottle)
                clearance_review = bottle, observed
                clearance_error = str(exc)
            if approach_only:
                check(measured.end_tilt_deg < J6_POUR_TILT_DEG, "粗调实测已达到预计出液角")
            moves += 1
            refreshes = 0
            rejected.clear()
            distance += max(planned.pinch_m, measured.pinch_m)
            rotation_deg += max(planned.rotation_deg, measured.rotation_deg)
            check(distance <= limits.total_m+.00001 and rotation_deg <= limits.total_deg+.001,
                  "对准阶段实测累计位移或旋转超限")
            last_move = dict(capture_seq=seq, motion_sent=True, start=asdict(view.pose),
                             target=asdict(target), actual=asdict(actual), planned=asdict(planned),
                             measured=asdict(measured), tracking_note=measured.problem(limits))
            if stage == "approach":
                tracking = target, actual
            if clearance_review is not None:
                replans += 1
                last_move["clearance_error"] = clearance_error
                print(f"[{stage}] 第 {moves} 步已执行，{clearance_error}。保持不动，重新采图规划 "
                      f"{replans}/{MAX_REPLANS_PER_STAGE}", flush=True)

    fresh = driver.capture(seq+1)
    check_pose(fresh.pose, view.pose, model.tcp, .001, .3)
    reply = planner.plan(fresh, stage="pivot")
    driver.recheck()
    rim = vector(reply["rim_m"])
    check(all(np.linalg.norm(rim-r) <= .005 for r in (first_rim, previous_rim)), "建立支点时量筒位置变化")
    fit.check_sample(fresh.pose, model.tcp, mouth_m=reply["mouth_m"], axis=reply["axis"],
                     lip_m=reply["pivot_m"], aligned_rim=rim)
    return Pivot.establish(bottle, model.tcp.tolist(), fresh.pose,
                           **{k: reply[k] for k in ("pivot_m", "direction_xy", "rim_m", "mouth_m")})


@dataclass(frozen=True)
class TiltResult:
    angle_deg: float
    planned_s: float
    command_s: float


class TiltController:
    """One physical hold only. The driver must revoke the session on any fault."""

    def __init__(self, driver, model, pivot):
        self.driver, self.model, self.pivot = driver, model, pivot
        self.failed = False
        self._busy = Lock()

    def _start(self):
        self.driver.active()
        measured, q = self.driver.measure()
        check_pose(self.model.fk(q), measured, self.model.tcp)
        self.pivot.verify(measured, min(90., self.pivot.bottle.angle(measured)))
        return measured, q

    def preflight(self, commands):
        """Check a known sequence including the return before starting the first tilt."""
        commands = tuple(commands)
        for angle, speed in commands:
            validate_motion(angle, speed)
        check(self._busy.acquire(blocking=False), "已有倾倒任务")
        try:
            check(not self.failed, "倾倒会话已中止")
            _, q = self._start()
            durations = []
            for angle, speed in commands:
                path = plan_tilt(self.pivot, self.model, q, angle, speed)
                durations.append(float(path.times_s[-1]))
                q = path.joints[-1].tolist()
            return durations
        finally:
            self._busy.release()

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> TiltResult:
        validate_motion(angle_deg, speed_deg_s)
        check(not self.failed, "倾倒会话已中止")
        check(self._busy.acquire(blocking=False), "已有倾倒任务")
        try:
            measured, q = self._start()
            path = plan_tilt(self.pivot, self.model, q, angle_deg, speed_deg_s)
            before, current = self.driver.measure()
            check_pose(before, measured, self.model.tcp, .001, .25)
            check(np.max(abs(np.subtract(q, current))) <= radians(.3), "规划期间持瓶臂移动")
            duration = float(path.times_s[-1])
            elapsed = self._play(path, duration) if duration > 1e-6 else 0.
            actual, joints = self.driver.measure(after_motion=bool(elapsed))
            check(np.max(abs(path.joints[-1]-joints)) <= radians(1.), "关节未到达轨迹终点")
            check_pose(self.model.fk(joints), actual, self.model.tcp)
            return TiltResult(self.pivot.verify(actual, angle_deg), duration, elapsed)
        except BaseException:
            self.failed = True
            self.driver.stop()
            raise
        finally:
            self._busy.release()

    def _play(self, path, duration):
        # Absolute deadlines. Never replay a backlog of stale targets.
        ticks = ceil(duration/.04)
        start = monotonic()
        previous = path.joints[0]
        previous_angle = float(path.angles_deg[0])
        for i in range(1, ticks+1):
            t = duration*i/ticks
            sleep(max(0., start+t-monotonic()))
            self.driver.active()
            observed = vector(self.driver.read_joints(), 6)
            check(np.max(abs(observed-previous)) <= radians(3.), "关节轨迹跟踪超差")
            self.pivot.verify(self.model.fk(observed), previous_angle)
            target = path.at(t)
            self.driver.active()
            check(monotonic()-start-t <= .04, "轨迹发送超时，不追赶过期目标")
            self.driver.send(target)
            check(monotonic()-start-t <= .04, "关节应答超时")
            previous = np.asarray(target)
            previous_angle = float(np.interp(t, path.times_s, path.angles_deg))
        return monotonic()-start
