"""Bounded GPT alignment and timed rotation under a caller-owned, monitored lease."""
from dataclasses import dataclass
from math import ceil, radians
from threading import Lock
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Slerp, Rotation

from .pick_gpt import EndPose
from .pick_motion import pose_error
from .pivot import Pivot, check, make_pose, plan_tilt, rotation, validate_motion, vector


def check_pose(measured, target, tcp, distance=.003, degrees=1.):
    offset = tuple(map(float, tcp))
    d, a = pose_error(measured.pinch(offset), target.pinch(offset))
    check(d <= distance and a <= degrees, "实测末端与目标位姿不一致")


def check_move(model, bottle, view, target, rim):
    start = view.left
    offset = tuple(model.tcp.tolist())
    delta, angle = pose_error(start.pinch(offset), target.pinch(offset))
    check(.0002 <= delta or angle >= .1, "微调未产生有效变化")
    check(delta <= .010001 and angle <= 2.0001 and
          np.linalg.norm(np.subtract(target.position_m, start.position_m)) <= .010001, "微调步长超限")
    check(bottle.angle(target) <= bottle.angle(start)+.5, "微调不可明显增大瓶身倾角")
    q = np.deg2rad(view.joints_deg)
    model.check_joints(q)
    check_pose(model.fk(q), start, model.tcp)
    interp = Slerp([0., 1.], Rotation.concatenate([rotation(start), rotation(target)]))
    for t in np.linspace(0., 1., 6):
        pose = make_pose((1-t)*np.array(start.position_m)+t*np.array(target.position_m), interp(t))
        bottle.check_gap(*bottle.geometry(pose, model.tcp), rim)
        new = model.solve(pose, q)
        check(np.max(abs(new-q)) <= radians(4), "微调逆解不连续")
        q = new
    return delta, angle


def align(driver, planner, model):
    """Every move consumes one observation. A separate fresh observation establishes the pivot."""
    bottle = planner.ref.bottle
    distance = rotation_deg = 0.
    rim = None
    for seq in range(1, 8):
        view = driver.capture(seq)
        check_pose(view.left, planner.ref.view.left, model.tcp, .06, 10.)
        reply = planner.plan(view)
        driver.recheck()
        target = EndPose(reply["frame"], tuple(reply["position_m"]), tuple(reply["rpy_deg"]))
        observed = vector(reply["rim_m"])
        if rim is None:
            rim = observed
        check(np.linalg.norm(observed-rim) <= .005, "量筒口估计不稳定")
        if reply["action"] == "aligned":
            check_pose(view.left, target, model.tcp, .001, .2)
            break
        check(seq <= 6, "微调轮数超限")
        d, a = check_move(model, bottle, view, target, observed)
        distance += d
        rotation_deg += a
        check(distance <= .05001 and rotation_deg <= 6.001, "微调累计位移或旋转超限")
        driver.move(target)

    fresh = driver.capture(seq+1)
    check_pose(fresh.left, view.left, model.tcp, .001, .3)
    reply = planner.plan(fresh, pivot=True)
    driver.recheck()
    check(np.linalg.norm(vector(reply["rim_m"])-rim) <= .005, "建立支点时量筒位置变化")
    return Pivot.establish(bottle, model.tcp.tolist(), fresh.left,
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
            check(np.max(abs(np.subtract(q, current))) <= radians(.3), "规划期间左臂移动")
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
