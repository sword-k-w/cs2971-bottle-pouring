"""现场抓放瓶所用的控制台读数和四图采集。所有通信共用 8088，无 SDK 控制会话。"""

import base64
from contextlib import contextmanager
from http.client import IncompleteRead
from io import BytesIO
from math import asin, atan2, degrees, dist, hypot, radians
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from grab_and_move.console_feedback import (HOLD_MIN_RAD, RETRY_DELAYS, SITE_WARNINGS, TelemetryUnavailable,
                                            finite_number, fresh_stamp, healthy, holding_opening)
from grab_and_move.pick import (MAX_OBSERVATION_RETRIES, LiftGripLost, ModeReadConflict, ObservationChanged,
                                PosePlanRejected, RightReleaseTimeout, _check_target, check_receive_gap)
from grab_and_move.pick_confirmation import Checkpoint, ConfirmationPolicy, HumanConfirmation, confirm
from grab_and_move.pick_gpt import POSITION_SIDES, EndPose, ImageSet, RejectedPlan, Snapshot
from grab_and_move.pick_motion import pose_error
from grab_and_move.place import RightHandoffEmpty
from grab_and_move.prepare_pour import joint_degrees
from grab_and_move.pour_console import ConsoleHTTPError, PourConsole
from robot.errors import RobotError, RobotTimeout, TransientReadError
from robot.feedback import (ArmState, BaseState, GripperState, HeadState, LiftState,
                            Observation, RobotFeedback, SensorFrame)
from robot.types import Pose


SIDES = ("left", "right")
CAMERAS = {
    "head_rgb": "HeadCamera/GetRGBImage",
    "head_depth": "HeadCamera/GetDepthImage",
    "left_wrist_rgb": "LeftArmCamera/GetRawImage",
    "right_wrist_rgb": "RightArmCamera/GetRawImage",
}
REQUIRED = ("health", "lift", "head", "mode", "odom") + tuple(
    arm + suffix for arm in SIDES for suffix in ("_pose", "_grip", "_joints"))


# 释放控制权时 SDK 可能完全不提供模式。运动前必须重新读到模式 1。
BEFORE_CONTROL = tuple(k for k in REQUIRED if k != "mode")
POSE_TIMEOUT_S = 25.
POSE_SETTLE_S = 3.
JOINT_SPEED_LIMIT = .05
OBSERVATION_TTL_S = 60.
CAMERA_GROUP_S = 3.
CAMERA_SKEW_S = .5


def require(condition, message):
    if not condition:
        raise RobotError(message)


def _retry_link(operation, request, *, retry="重连"):
    """只用于查询、整组取图和当前租约的心跳。每次请求新建 HTTP 连接。"""
    delays = (.1, .2)
    for attempt in range(len(delays)+1):
        try:
            result = request(attempt)
        except (TimeoutError, ConnectionError, IncompleteRead, TransientReadError, ConsoleHTTPError) as exc:
            if isinstance(exc, ConsoleHTTPError) and exc.status not in (502, 503, 504):
                raise
            if attempt == len(delays):
                raise RobotError(f"{operation} 自动{retry}失败（已重试 {attempt} 次），{exc}") from exc
            print(f"{operation} {str(exc) or type(exc).__name__}，第 {attempt+1} 次{retry}", flush=True)
            sleep(delays[attempt])
        else:
            if attempt:
                print(f"{operation} 已恢复", flush=True)
            return result


MODE_READ_PENDING = "RobotControl/GetManipulatorControlMode: previous read still pending; no duplicate sent"


def mode_read_conflict(job, arm):
    """只识别控制台在场景预检阶段拒绝的这一种模式查询。"""
    return (bool(job.get("id")) and job.get("kind") == "pose-"+arm and job.get("side", arm) == arm
            and job.get("state") == "failed" and job.get("phase") == "checking_scene"
            and finite_number(job.get("progress")) and job["progress"] == 0
            and job.get("error") == MODE_READ_PENDING and finite_number(job.get("finished")))


def check_mode_recovery(status, failed, arm):
    job = status.get("job") or {}
    require(mode_read_conflict(job, arm) and job["id"] == failed["id"]
            and job["finished"] == failed["finished"], "模式冲突后任务被替换或状态变化")
    for key in ("mode", "health", arm+"_pose", arm+"_grip", arm+"_joints"):
        if fresh_stamp(status, key) <= failed["finished"]:
            raise TelemetryUnavailable(f"尚未收到模式冲突后更新的 {key} 反馈")
    require(status["readings"]["mode"]["mode"] == 1, "未恢复关节模式，禁止继续")


def rejected_before_motion(job):
    error = job.get("error")
    return (job.get("state") == "failed" and job.get("phase") == "planning"
            and finite_number(job.get("progress")) and job["progress"] == 0
            and isinstance(error, str) and "未下发运动" in error
            and any(reason in error for reason in ("路径不可达", "触及关节限位", "逆解在奇异点附近不连续")))


def check_pose_job(job, job_id, arm, *, allow_replan=False):
    require(job_id and job_id == job.get("id") and job.get("kind") == "pose-"+arm,
            "末端任务未确认或被替换")
    state = job.get("state")
    error = job.get("error")
    if allow_replan and rejected_before_motion(job):
        raise PosePlanRejected(error)
    if state not in ("pending", "running", "succeeded") or error:
        raise RobotError(f"{arm} 臂末端任务失败（{state}），{error or '控制台未提供原因'}")


def frame(source, reply):
    import numpy as np
    from PIL import Image

    header = reply["header"]
    stamp = header["stamp"]
    ts = stamp["sec"] + stamp["nanosec"] * 1e-9
    raw = base64.b64decode(reply["data"], validate=True)
    depth = source == "head_depth"
    if depth:
        require(reply["format"] == "16UC1; compressedDepth png", "未知深度编码")
        raw = raw[12:]
    else:
        require(reply["format"].lower() in ("jpeg", "jpg"), "未知彩色图编码")
    with Image.open(BytesIO(raw)) as im:
        if depth:
            mm = np.asarray(im)
            require(im.format == "PNG" and mm.ndim == 2 and mm.dtype == np.uint16
                    and ((mm > 0) & (mm <= 2550)).any(), "缺少可用的毫米深度")
            data = (mm.astype("<f4") / 1000.).tobytes()
            encoding, shape = "depth_f32le_m", mm.shape
        else:
            require(im.format == "JPEG", "彩色图损坏")
            data = im.convert("RGB").tobytes()
            encoding, shape = "rgb8", (im.height, im.width, 3)
    return SensorFrame(source, header["frame_id"], ts, "device", "x1", encoding, shape, data)


def endpoint(status, arm):
    key = arm+"_pose"
    fresh_stamp(status, key)
    reading = status["readings"][key]
    require(reading["header"]["frame_id"] == arm+"_arm_neutral", "控制台末端坐标系不匹配")
    p = reading["pose"]
    x, y, z, w = (p["orientation"][k] for k in "xyzw")
    require(abs(hypot(x, y, z, w)-1.) < .001, "末端四元数无效")
    rpy = (atan2(2*(w*x+y*z), 1-2*(x*x+y*y)), asin(max(-1., min(1., 2*(w*y-z*x)))),
           atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return EndPose(arm+"_zero", tuple(p["position"][k] for k in "xyz"), tuple(map(degrees, rpy)))


def opening(status, arm):
    fresh_stamp(status, arm+"_grip")
    value = status["readings"][arm+"_grip"]["position"]
    require(finite_number(value), "无效的夹爪开度")
    return value


def pose_command(arm, target):
    require(arm in SIDES and target.frame == arm+"_zero", "机械臂与目标坐标系不一致")
    return dict(side=arm, frame=arm+"_arm_neutral", execution="single_arm_ik",
                xyz=list(target.position_m), rpy=list(map(radians, target.rpy_deg)),
                speed=.025, angular_speed=radians(10.))


def report_pose_error(actual, target, offset):
    """用下一轮观测记录执行误差，不以误差决定任务是否完成。"""
    tip, angle = pose_error(actual.pinch(offset), target.pinch(offset))
    position = dist(actual.position_m, target.position_m)
    print(f"实测 {actual}，误差仅供参考，末端 {position*1000:.3f} mm，"
          f"指垫 {tip*1000:.3f} mm，转角 {angle:.3f}°", flush=True)


def grip_limits(status, arm):
    require(arm in SIDES, "无效夹爪侧")
    limits = status["limits"][arm]
    lo, hi = limits["gripper_closed_rad"], limits["gripper_open_rad"]
    require(finite_number(lo) and finite_number(hi) and 0 <= lo < hi <= 1.6, "夹爪限位无效")
    return lo, hi


def grip_command(status, arm, action):
    require(action in ("open", "close"), "无效夹爪指令")
    lo, hi = grip_limits(status, arm)
    return dict(side=arm, target=hi if action == "open" else lo, speed=(hi-lo)*.30)


class PickHTTP(PourConsole):
    def _call(self, path, body=None, *, timeout_s=1.):
        send = super()._call
        if (body is None and path.startswith("status?")) or path == "control/heartbeat":
            return _retry_link(path, lambda attempt: send(
                path, body, timeout_s=min(timeout_s, .25) if attempt else timeout_s))
        # 位姿、夹爪、模式、接管等写请求一律只发送一次。
        return send(path, body, timeout_s=timeout_s)

    def ready(self, *, required=(), optional=()):
        if "odom" in required:
            # arms 和 lift-head 页面不会主动刷新空闲的底盘通道。
            self._call("status?page=chassis")
        return super().ready(required=required, optional=optional)

    def _retry_images(self, seq, timeout_s, request):
        # 每轮四张全部重取。单组保留 3 秒时限，所有尝试共用总时限。
        deadline = monotonic()+timeout_s

        def read(attempt):
            if monotonic() >= deadline:
                raise RobotTimeout(f"四图采集总时限 {timeout_s:g} 秒已耗尽")
            result = request(attempt, deadline)
            if monotonic() > deadline:
                raise RobotTimeout(f"四图采集及复核超过总时限 {timeout_s:g} 秒")
            return result

        return _retry_link(f"四图采集 #{seq}", read, retry="整组重采")

    def images(self, seq, timeout_s=6.):
        return self._retry_images(seq, timeout_s, lambda _, end: self._images_once(seq, end))

    def _images_once(self, seq, deadline):
        start = monotonic()
        deadline = min(deadline, start+CAMERA_GROUP_S)
        replies = {}
        for name, method in CAMERAS.items():
            remaining = deadline-monotonic()
            if remaining <= 0:
                raise TransientReadError(f"四图采集超时，尚未读取 {name}，已用 {monotonic()-start:.3f} 秒")
            result = self._call("rpc", dict(key=method, data={}), timeout_s=min(1., remaining))
            replies[name] = result
        frames = {name: frame(name, result) for name, result in replies.items()}
        now = monotonic()
        first = min(f.timestamp_s for f in frames.values())
        skew = max(f.timestamp_s for f in frames.values()) - first
        if skew > CAMERA_SKEW_S or now > deadline:
            offsets = "，".join(f"{k} +{(f.timestamp_s-first)*1000:.1f} ms" for k, f in frames.items())
            reason = "四路相机不同步" if skew > CAMERA_SKEW_S else "四图采集超时"
            raise TransientReadError(f"{reason}，时差 {skew*1000:.1f} ms（上限 {CAMERA_SKEW_S*1000:g} ms），"
                                     f"用时 {now-start:.3f}/{deadline-start:.3f} 秒，{offsets}")
        return ImageSet(seq, frames)

    def capture(self, seq, timeout_s=6., *, guard=None):
        # 解码库首次加载可能超过四相机的同步窗口。
        from PIL import Image
        Image.init()
        keys = REQUIRED if self._token else BEFORE_CONTROL
        initial = self.ready(required=keys)

        def read(attempt, deadline):
            before = initial if not attempt else self.ready(required=keys)
            if attempt and guard:
                guard(initial, before)
            group = self._images_once(seq, deadline)
            after = self.ready(required=keys)
            if guard:
                guard(initial, after)
            for f in group.frames.values():
                age = after["time"]-f.timestamp_s
                require(age >= -.1, f"{f.source} 时间戳超前 {-age:.3f} 秒，时钟不一致")
                if f.timestamp_s < before["time"]-.5 or age > 1.5:
                    raise TransientReadError(f"{f.source} 帧过期，帧龄 {age:.3f} 秒")
            return initial, group, after

        return self._retry_images(seq, timeout_s, read)


def check_calibration(cal):
    require(isinstance(cal.get("id"), str) and cal["id"].strip(), "缺少标定编号")
    require(finite_number(cal.get("lift_m")) and 0 <= cal["lift_m"] <= .78, "缺少标定时的升降高度")
    for name in CAMERAS:
        camera = cal["cameras"].get(name)
        require(isinstance(camera, dict) and camera, f"缺少 {name} 标定")
    for arm in SIDES:
        for key in ("tcp_offset_m", "neutral_origin_m"):
            v = cal[key][arm]
            require(isinstance(v, list) and len(v) == 3 and all(map(finite_number, v))
                    and 0 < hypot(*v) < (1.8 if key == "neutral_origin_m" else .5),
                    f"需要实测 {key}.{arm}")
        bounds = cal.get("grip_range_rad", {}).get(arm)
        if bounds is None:
            continue
        require(isinstance(bounds, (list, tuple)) and len(bounds) == 2,
                f"{arm} 夹瓶开度区间格式错误")
        lo, hi = bounds
        require(finite_number(lo) and finite_number(hi) and 0 < lo < hi < 1.526,
                f"需要实测 {arm} 夹瓶开度区间")
    require(cal["neutral_origin_m"]["left"] != cal["neutral_origin_m"]["right"], "双臂原点不可重合")


def site_warnings(status):
    components = status["readings"]["health"]["safety"]["component_health"]
    return frozenset(k for k in SITE_WARNINGS if components.get(k) == "error")


def confirm_site_warnings(warnings, confirmation):
    if warnings:
        print("组件报告 error", sorted(warnings), flush=True)
        confirm(confirmation, "仅在现场已核实上述各项均为已知常驻误报时继续", "verified")


class JointSpeedHigh(RobotError):
    """仅末端进度达到 100% 后的观测可以等待关节降速。"""


def check_joint_speeds(status):
    for arm in SIDES:
        speeds = status["readings"][arm+"_joints"].get("velocity")
        require(isinstance(speeds, (list, tuple)) and len(speeds) == 6 and all(map(finite_number, speeds)),
                f"{arm} 臂关节速度反馈无效")
        peak = max(map(abs, speeds))
        if peak >= JOINT_SPEED_LIMIT:
            raise JointSpeedHigh(f"{arm} 臂未停稳，最大关节速度 {peak:.4f} rad/s，须低于 {JOINT_SPEED_LIMIT:g} rad/s")


def stationary(status, cal, *, warnings=frozenset(), before_control=False):
    healthy(status, warnings=warnings, before_control=before_control)
    for key in (BEFORE_CONTROL if before_control else REQUIRED):
        fresh_stamp(status, key)
    r = status["readings"]
    health = r["health"]
    require(not status.get("arm_poll_paused") and
            (status.get("job") or {}).get("state") not in ("running", "pending"), "已有在途任务")
    require(abs(r["lift"]["position"]-cal["lift_m"]) <= .005, "升降高度与标定不符")
    for arm in SIDES:
        require(health["execution"]["arm_state_"+arm] == "idle", f"{arm} 臂未停稳")
    twist = r["odom"]["twist"]["twist"]
    require(hypot(twist["linear"]["x"], twist["linear"]["y"]) < .005
            and abs(twist["angular"]["z"]) < .01, "底盘未停稳")
    check_joint_speeds(status)


class ArmDrift(RobotError):
    """两次停稳读数不一致。仅采图和下发前检查可将其转为重观测。"""


def unchanged_base_and_head(a, b):
    def base(s):
        p = s["readings"]["odom"]["pose"]["pose"]
        return tuple(p["position"][k] for k in "xy"), tuple(p["orientation"][k] for k in "xyzw")
    (xy, q), (xy2, q2) = base(a), base(b)
    require(dist(xy, xy2) <= .005 and dist(q, q2) <= .005 and all(
        abs(a["readings"]["head"][k]-b["readings"]["head"][k]) <= .01 for k in ("yaw", "pitch")),
        "观测后底盘或头部发生变化")


def unchanged(a, b, cal, *, warnings=frozenset(), held=(), receiving=False):
    for status in (a, b):
        stationary(status, cal, warnings=warnings)
    unchanged_base_and_head(a, b)
    for arm in SIDES:
        if receiving and arm == "right":
            continue
        d, angle = pose_error(*(endpoint(s, arm).pinch(cal["tcp_offset_m"][arm]) for s in (a, b)))
        # 已持瓶侧由 _check_held 检查实际开度，空爪仍须保持原开度。
        delta = abs(opening(b, arm)-opening(a, arm)) if arm not in held else None
        if d > .005 or angle > 1. or (delta is not None and delta > .04):
            grip = "" if delta is None else f"，空爪开度变化 {delta:.4f} rad"
            raise ArmDrift(f"观测后机械臂或夹爪发生变化，{arm} 指垫位移 {d*1000:.2f} mm，"
                           f"转角 {angle:.2f}°{grip}")


def in_grip_range(status, cal, arm, pos):
    # 闭合目标始终是控制台的闭合限位，开度只用来检查反馈。
    lo, hi = grip_limits(status, arm)
    bounds = cal.get("grip_range_rad", {}).get(arm)
    return lo+.10 < pos < hi-.10 and (bounds is None or bounds[0] <= pos <= bounds[1])


def check_resume(status, saved, cal):
    """持瓶平移还可从已核实的场景预检模式冲突恢复，松爪仍要求下降成功。"""
    job = status.get("job") or {}
    require(saved["action"] in ("carry", "release", "regrasp") and saved["calibration_id"] == cal["id"]
            and job.get("id") and job["id"] == saved["job"]["id"] and job.get("kind") == "pose-left",
            "控制台最后任务或标定已改变，取消恢复")
    r = status["readings"]
    held = r["health"]["execution"].get("is_holding_object")
    if saved["action"] == "carry":
        require(saved.get("is_final_step") is False, "未确认仍需水平移瓶，取消恢复")
    if saved["action"] != "regrasp":
        if saved["action"] == "carry" and mode_read_conflict(saved["job"], "left"):
            require(saved.get("position") in ("left_near", "left_far")
                    and saved["position"] == cal.get("position"), "缺少匹配的左侧原瓶位，取消恢复")
            check_mode_recovery(status, saved["job"], "left")
        else:
            for record in (job, saved["job"]):
                require(record.get("kind") == "pose-left" and record.get("state") == "succeeded"
                        and record.get("progress") == 1. and not record.get("error"),
                        "未确认左臂移动任务完成，取消持瓶恢复")
        require(held is not False and holding_opening(opening(status, "left"), "left", status)
                and holding_opening(saved["grips"]["left"], "left", status),
                "左爪持瓶反馈异常，取消持瓶恢复")
    else:
        require(rejected_before_motion(job) and job["error"] == saved["job"]["error"],
                "控制台最后一次失败任务已改变，取消恢复")
        require(held is not True and abs(opening(status, "left") - grip_limits(status, "left")[1]) <= .04,
                "恢复前须确认双爪空载且左爪已张开")
    base = r["odom"]["pose"]["pose"]
    def vector(p, key, axes):
        return tuple(p[key][axis] for axis in axes)
    require(abs(r["lift"]["position"] - saved["lift"]) <= .005
            and dist([r["head"]["yaw"], r["head"]["pitch"]], saved["head"]) <= .01
            and dist(vector(base, "position", "xy"), vector(saved["base"], "position", "xy")) <= .005
            and dist(vector(base, "orientation", "xyzw"), vector(saved["base"], "orientation", "xyzw")) <= .005,
            "底盘、头部或升降与恢复记录不符")
    def pose(raw):
        return EndPose(raw["frame"], tuple(raw["position_m"]), tuple(raw["rpy_deg"]))
    for arm in SIDES:
        ref = pose(saved["arms"][arm])
        offset = cal["tcp_offset_m"][arm]
        d, angle = pose_error(endpoint(status, arm).pinch(offset), ref.pinch(offset))
        require(ref.frame == arm+"_zero" and d <= .005 and angle <= 1.
                and dist(r[arm+"_joints"]["position"], saved["joints"][arm]) <= .05
                and ((arm == "left" and saved["action"] != "regrasp")
                     or abs(opening(status, arm)-saved["grips"][arm]) <= .04),
                f"{arm} 臂或夹爪与恢复记录不符")
    if saved["action"] != "regrasp":
        return None
    target = pose(saved["rejected_target"])
    require(target.frame == "left_zero", "被拒目标坐标系错误")
    return RejectedPlan(None, pose(saved["arms"]["left"]), target, job["error"])


class LivePick:
    """一次有人值守的单瓶试验。控制权由外层 control 管理，异常统一停止后释放。"""

    placing = False

    def __init__(self, http, calibration, *, resume=None, confirmation: ConfirmationPolicy = HumanConfirmation()):
        check_calibration(calibration)
        self.http = http
        self.confirmation = confirmation
        self.cal = calibration
        self.resume = resume
        self.awaiting_tray_grasp = resume is None and not self.placing
        self.resume_carry = resume is not None and resume["action"] == "carry"
        self.resume_release = resume is not None and resume["action"] == "release"
        self.resume_plan = None
        self.session_id = uuid4().hex
        self.seq = 0
        self.current = None
        self.last_move = None
        self.mode_retry = None
        self.reobserve = None
        self.held = {}
        self.receiving = False
        self.handoff_retry_job = None  # 仅右爪张开超时后的修正流程使用，记录上一条已结束的任务。
        self.right_after_handoff = None
        self.lift_arm = None
        self.retry_empty_arm = None
        self.failure = None
        self.warnings = frozenset()

    def _unchanged(self, before, after):
        unchanged(before, after, self.cal, warnings=self.warnings,
                  held=self.held, receiving=self.receiving)

    def _check_reobserve(self, anchor, status):
        self._active()
        job = status.get("job") or {}
        require(job.get("id") == (anchor.get("job") or {}).get("id")
                and job.get("state") not in ("failed", "cancelled") and not job.get("error"),
                "重新观测期间任务失败或被替换")
        unchanged_base_and_head(anchor, status)
        self._check_held(status)

    def review(self, point: Checkpoint, planner, color) -> bool:
        """自动策略使用本地已核验的状态和同一个规划模型，未知检查点停止。"""
        if point.word == "verified":
            raise RobotError("自动确认无法判定组件 error 为常驻误报")
        if point.word in ("start", "joint", "resume"):
            # --execute 授权本次会话。设备状态、模式切换和恢复记录另有强制校验。
            return True
        if point.word in POSITION_SIDES or point.word in ("carry", "table"):
            # 识别器已对颜色、瓶位、帧号和关键点进行验证。
            return True
        if point.arm not in SIDES or point.word not in (
                "open", "move", "close", "close_empty", "held", "release", "retry",
                "place_start", "handoff", "handoff_retry", "joint_home", "placed"):
            return False
        self._active()
        anchor = None

        def guard(before, after):
            nonlocal anchor
            self._active()
            if anchor is None:
                anchor = before
            for state in (before, after):
                require((anchor.get("job") or {}).get("id") == (state.get("job") or {}).get("id"),
                        "自动确认期间任务被替换")
                unchanged_base_and_head(anchor, state)
                if point.word == "retry":
                    self._require_empty(state, point.arm)
                else:
                    self._check_held(state)
                    require(holding_opening(opening(state, point.arm), point.arm, state)
                            and state["readings"]["health"]["execution"].get("is_holding_object") is not False,
                            "自动确认期间夹持反馈异常")
            self._unchanged(before, after)

        for attempt in range(MAX_OBSERVATION_RETRIES+1):
            try:
                return self._review_once(point, planner, color, guard)
            except ArmDrift as exc:
                if attempt == MAX_OBSERVATION_RETRIES:
                    raise RobotError(f"自动确认时观测持续变化，{exc}") from exc
                print(f"{exc}。重采四图，仅重新确认 {point.word}，不重复动作。", flush=True)
                sleep(.1)

    def _review_once(self, point, planner, color, guard):
        post_action = point.word in ("held", "retry")
        if post_action:
            # 闭爪或滑脱后不能用动作前的图像判断。
            self.seq += 1
            _, images, status = self.http.capture(self.seq, guard=guard)
            captured = monotonic()
            if self.current and any(f.timestamp_s <= self.current.observation.frames[k].timestamp_s
                                    for k, f in images.frames.items()):
                return False
        else:
            obs = self.current.observation
            images = ImageSet(obs.capture_seq, obs.frames)
            status = self.status
            captured = obs.captured_at_s
        print(f"请求 GPT 确认 {point.word}  帧 {images.capture_seq}", flush=True)
        approved = planner.review_checkpoint(
            images, color=color, checkpoint=point.word, requirement=point.prompt,
            arm=point.arm, target=point.target, poses={a: endpoint(status, a) for a in SIDES},
            openings={a: opening(status, a) for a in SIDES}, calibration=self.cal)
        if approved is not True:
            return False
        age = monotonic() - captured
        if age >= OBSERVATION_TTL_S:
            raise RobotError(f"现场中止，未通过确认 {point.word}，帧 {images.capture_seq} "
                             f"观测超时（{age:.1f} 秒，上限 {OBSERVATION_TTL_S:g} 秒）")
        if post_action:
            guard(status, self.http.ready(required=REQUIRED))
        # move 和开闭爪会在下发前统一执行 _fresh。
        return True

    def _check_initial(self, status):
        require(status["readings"]["health"]["execution"].get("is_holding_object") is not True,
                "起始状态已有持物")

    def _begin(self, status):
        self._check_initial(status)
        confirm(self.confirmation, "确认双爪空载，现场有人值守急停，标定正确，允许本次单瓶试验", "start")

    @contextmanager
    def session(self):
        status = self.http.ready(required=BEFORE_CONTROL)
        require(status["owned"] is False, "控制台已被占用")
        require((status["readings"].get("mode") or {}).get("mode") in (None, 1),
                "请在控制台确认关节模式后再释放")
        warnings = site_warnings(status)
        stationary(status, self.cal, warnings=warnings, before_control=True)
        if self.resume is not None:
            self.resume_plan = check_resume(status, self.resume, self.cal)
        confirm_site_warnings(warnings, self.confirmation)
        self.warnings = warnings
        if self.resume_carry or self.resume_release:
            condition = ("瓶身直立悬空、仍需水平移瓶" if self.resume_carry else
                         "瓶底稳放在托盘左侧桌面、距盘左缘至少 7 cm，恢复到松爪确认")
            confirm(self.confirmation, f"确认左爪仍夹稳 {self.resume['color']} 瓶、右爪空载且有人值守急停，{condition}", "resume")
            self.held["left"] = self.resume["grips"]["left"]
        elif self.resume is not None:
            confirm(self.confirmation, "确认目标瓶直立在托盘左侧桌面、左爪张开、双爪空载且有人值守急停，继续水平重抓", "resume")
        else:
            self._begin(status)
        done = Event()

        def pulse():
            # GPT 请求和人工核对都可能长于控制台租约。
            while not done.wait(1.):
                try:
                    self.http._call("control/heartbeat", {}, timeout_s=1.)
                except Exception as exc:
                    self.failure = exc
                    return

        with self.http.control(lease_timeout_s=4.):
            thread = Thread(target=pulse, daemon=True)
            thread.start()
            try:
                # 接管后先等新鲜模式，不能仅因缓存缺失就发送切换模式的写请求。
                current = self.http.ready(required=REQUIRED)
                stationary(current, self.cal, warnings=self.warnings, before_control=True)
                if self.resume is not None:
                    check_resume(current, self.resume, self.cal)
                if (current["readings"].get("mode") or {}).get("mode") != 1:
                    confirm(self.confirmation, "接管后未读到关节模式，确认现场可切换到关节位置模式", "joint")
                    self._active()
                    self.http._call("mode", {"kind": "manipulator", "value": 1}, timeout_s=4.)
                    deadline = monotonic()+5.
                    while monotonic() < deadline:
                        sleep(.2)
                        self._active()
                        changed = self.http.status()
                        try:
                            healthy(changed, warnings=self.warnings, before_control=True)
                            stamp = fresh_stamp(changed, "mode")
                        except TelemetryUnavailable:
                            continue
                        if changed["readings"]["mode"]["mode"] == 1 and stamp > current["time"]:
                            break
                    else:
                        raise RobotTimeout("未读到切换后的关节模式")
                stationary(self.http.ready(required=REQUIRED), self.cal, warnings=self.warnings)
                yield
                self._active()
            finally:
                done.set()
                thread.join()

    def _active(self):
        if self.failure:
            raise RobotError(f"控制会话已中止，{self.failure}") from self.failure
        require(self.http._token, "控制权已失效")

    def stop(self):
        # pick_bottle 会将原异常重新抛给 PourConsole.control，由它在释放租约前发送一次 stop。
        self.failure = RobotError("试验已中止")

    def get_observation(self, *, required, timeout_s):
        self._active()
        deadline = monotonic()+timeout_s

        def guard(initial, status):
            self._active()
            job = status.get("job") or {}
            require(job.get("id") == (initial.get("job") or {}).get("id"), "四图采集期间任务被替换")
            if self.last_move:
                arm, _, job_id = self.last_move
                check_pose_job(job, job_id, arm)
            if self.mode_retry:
                self._verify_mode_retry(initial)
                self._verify_mode_retry(status)
            if self.reobserve:
                self._check_reobserve(self.reobserve[0], initial)
                self._check_reobserve(self.reobserve[0], status)
            self._check_held(initial)
            self._check_held(status)
            try:
                self._unchanged(initial, status)
            except ArmDrift as exc:
                if self.mode_retry:
                    raise
                self._check_reobserve(initial, status)
                if not self.reobserve:
                    self.reobserve = initial, str(exc)
                raise ObservationChanged(str(exc)) from exc

        for attempt in range(MAX_OBSERVATION_RETRIES+1):
            self.seq += 1
            remaining = deadline-monotonic()
            if remaining <= 0:
                raise RobotTimeout("等待机械臂和夹爪稳定后重采四图超时")
            try:
                if self.last_move:
                    arm, _, job_id = self.last_move
                    _, images, status = self._capture_after_pose(arm, job_id, remaining, guard)
                else:
                    _, images, status = self.http.capture(self.seq, remaining, guard=guard)
                break
            except ObservationChanged as exc:
                if attempt == MAX_OBSERVATION_RETRIES:
                    raise RobotError(f"采图期间观测持续变化，{exc}") from exc
                print(f"{exc}。丢弃本组四图，重新观测 {attempt+1}/{MAX_OBSERVATION_RETRIES}。", flush=True)
                sleep(.1)
        r = status["readings"]
        if self.current is None:
            if self.resume is not None:
                check_resume(status, self.resume, self.cal)
            else:
                self._check_initial(status)
        arms, grips, poses = {}, {}, {}
        now = monotonic()

        def meta(key):
            return dict(sampled_at_s=now-(status["time"]-fresh_stamp(status, key)),
                        is_moving=False, health="OK")

        for arm in SIDES:
            pose = poses[arm] = endpoint(status, arm)
            pinch = pose.pinch(self.cal["tcp_offset_m"][arm])
            origin = self.cal["neutral_origin_m"][arm]
            tcp = Pose(tuple(a+b for a, b in zip(origin, pinch.tcp_m)), pinch.quaternion())
            arms[arm] = ArmState(tuple(map(radians, joint_degrees(status, arm))), tcp, **meta(arm+"_joints"))
            grips[arm] = GripperState(opening(status, arm), "CANDIDATE" if arm in self.held else "NONE",
                                      **meta(arm+"_grip"))
        if self.last_move:
            side, target, _ = self.last_move
            report_pose_error(poses[side], target, self.cal["tcp_offset_m"][side])
            self.last_move = None
        feedback = RobotFeedback(self.session_id, self.seq, now, arms, grips,
                                 LiftState(r["lift"]["position"], **meta("lift")),
                                 BaseState(False, **meta("odom")),
                                 HeadState(r["head"]["yaw"], r["head"]["pitch"], **meta("head")), "OK")
        obs = Observation(self.session_id, f"{self.session_id}-{self.seq}", self.seq, now,
                          feedback, images.frames, self.cal["id"])
        self.current = Snapshot(obs, poses["left"], poses["right"], self.cal,
                                observation_change=self.reobserve[1] if self.reobserve else None)
        self.reobserve = None
        self.status = status
        return obs

    def snapshot(self, observation):
        require(self.current.observation is observation, "观测不匹配")
        return self.current

    def confirms_observation(self, observation_id):
        self._active()
        obs = self.current.observation
        return (self.reobserve is None and obs.observation_id == observation_id
                and monotonic()-obs.captured_at_s < OBSERVATION_TTL_S)

    def _fresh(self, sample):
        self._active()
        require(self.reobserve is None, "原观测已作废，须先重采四图")
        status = self.http.ready(required=REQUIRED)
        if self.handoff_retry_job is not None:
            job = status.get("job") or {}
            require(job.get("id") == self.handoff_retry_job and job.get("state") == "succeeded"
                    and not job.get("error"), "交接修正期间任务被替换或未成功结束")
        if sample.observation_change:
            self._check_reobserve(self.status, status)
        self._check_held(status)
        if self.mode_retry:
            self._verify_mode_retry(status)
        if self.retry_empty_arm:
            self._require_empty(status, self.retry_empty_arm)
        self._active()
        require(sample is self.current, "观测已被替换，本次指令未下发")
        age = monotonic()-sample.observation.captured_at_s
        require(age < OBSERVATION_TTL_S,
                f"观测超时，距本轮观测已过 {age:.1f} 秒（上限 {OBSERVATION_TTL_S:g} 秒，含规划和人工确认），本次指令未下发")
        try:
            self._unchanged(self.status, status)
        except ArmDrift as exc:
            if self.mode_retry:
                raise
            self._check_reobserve(self.status, status)
            self.reobserve = self.status, str(exc)
            raise ObservationChanged(str(exc)) from exc
        return status

    def set_lift_arm(self, arm):
        require(arm is None or set(self.held) == {arm}, "抬升时须单爪持瓶")
        self.lift_arm = arm
        self.opening_at_close = self.held.get(arm)

    def _require_empty(self, status, arm):
        require(opening(status, arm) < HOLD_MIN_RAD and
                status["readings"]["health"]["execution"].get("is_holding_object") is not True,
                "滑脱后仍有持物反馈或开度已回升，禁止自动重抓")

    def prepare_grip_retry(self, loss, *, on_table):
        arm = loss.arm
        self._active()
        require(self.lift_arm == arm and set(self.held) == {arm}, "滑脱时持瓶侧不符")
        print(f"{loss}，停止抬升，核实是否可重抓", flush=True)
        reply = self.http._call("stop", {})
        require(not reply.get("errors"), "控制台停止请求返回错误，禁止重抓")
        self.last_move = None
        deadline = monotonic()+4.
        while True:
            self._active()
            status = self.http.ready(required=REQUIRED)
            healthy(status, warnings=self.warnings)
            job = status.get("job") or {}
            require(status.get("mine") is True and job.get("id") == loss.job_id,
                    "滑脱后控制权或任务发生变化")
            if (job.get("state") not in ("pending", "running")
                    and status["readings"]["health"]["execution"]["arm_state_"+arm] == "idle"):
                break
            require(monotonic() < deadline, "滑脱后未确认任务停止")
            sleep(.1)
        stationary(status, self.cal, warnings=self.warnings)
        self._require_empty(status, arm)
        site = "托盘左侧暂放桌面" if on_table else "原托盘瓶位"
        confirm(self.confirmation, f"核实双臂停稳、双爪空载、目标瓶直立且由{site}支撑，无倾倒或洒液，允许重抓一次", "retry", arm=arm)
        self.retry_empty_arm = arm
        self.awaiting_tray_grasp = not on_table
        self.held.pop(arm)
        if on_table and self.right_after_handoff == "closed":
            self.right_after_handoff = "table"
        self.set_lift_arm(None)

    def _check_held(self, status):
        if self.right_after_handoff == "open":
            require(set(self.held) == {"left"} and
                    abs(opening(status, "right")-grip_limits(status, "right")[1]) <= .04,
                    "撤离时未确认左爪单独持瓶或右爪张开到位")
        elif self.right_after_handoff in ("closed", "table"):
            expected = set() if self.right_after_handoff == "table" else {"left"}
            require(set(self.held) == expected and
                    abs(opening(status, "right")-grip_limits(status, "right")[0]) <= .04,
                    "交接后持瓶状态或空载右爪闭合状态异常")
        if self.lift_arm:
            pos = opening(status, self.lift_arm)
            if pos < HOLD_MIN_RAD:
                raise LiftGripLost(self.lift_arm, pos, (status.get("job") or {}).get("id"), self.opening_at_close)
        if self.held:
            require(status["readings"]["health"]["execution"].get("is_holding_object") is not False,
                    "整机反馈已丢失持物")
        for arm in self.held:
            if self.receiving and arm == "right" and self.handoff_retry_job is None:
                continue
            pos = opening(status, arm)
            require(holding_opening(pos, arm, status),
                    f"{arm} 夹持开度异常 {pos:.3f} rad")

    def grip_verified(self, arm, sample):
        # 普通交接不限制右爪漂移。重新闭合后右爪将独立持瓶，必须重新检查开度。
        return (arm in self.held and sample is self.current
                and ((self.receiving and arm == "right" and self.handoff_retry_job is None)
                     or holding_opening(opening(self.status, arm), arm, self.status))
                and self.status["readings"]["health"]["execution"].get("is_holding_object") is not False)

    def _verify_mode_retry(self, status):
        before, failed, arm = self.mode_retry
        check_mode_recovery(status, failed, arm)
        self._unchanged(before, status)
        self._check_held(status)

    def _recover_mode(self, before, failed, arm, deadline):
        self.mode_retry = before, failed, arm
        for delay in (.25, .5, 1.):
            sleep(delay)
            self._active()
            status = self.http.ready(required=REQUIRED)
            require(monotonic() < deadline, "模式冲突后等待反馈超时")
            try:
                self._verify_mode_retry(status)
            except TelemetryUnavailable:
                continue
            raise ModeReadConflict(MODE_READ_PENDING)
        raise RobotTimeout("模式冲突后未获得更新的控制模式和机械臂反馈")

    def _action_status(self, deadline, *, job_id=None, grip=None, pose_arm=None):
        """原任务和截止时间不变。每次重新检查整帧，不拼接前后两次读数。"""
        for attempt, delay in enumerate((*RETRY_DELAYS, None)):
            self._active()
            status = self.http.status()
            job = status.get("job") or {}
            if job_id is not None:
                require(job.get("id") == job_id, "末端任务未确认或被替换")
            if pose_arm and job_id and attempt == 0 and mode_read_conflict(job, pose_arm):
                # 此时 mode 本身可能尚未刷新。只允许走下方专用的只读复核。
                healthy(status, warnings=self.warnings, before_control=True)
                self._check_held(status)
                return status
            try:
                healthy(status, warnings=self.warnings)
                self._check_held(status)
                if grip:
                    fresh_stamp(status, grip + "_grip")
            except TelemetryUnavailable as exc:
                if delay is None or monotonic() + delay >= deadline:
                    raise RobotTimeout(f"遥测未恢复，{exc}") from exc
                if job.get("state") in ("failed", "cancelled") or job.get("error"):
                    raise RobotError(f"遥测异常且控制台任务失败，{exc}") from exc
                job_id = job.get("id")
                print(f"{exc}，只读复核 {attempt+1}/{len(RETRY_DELAYS)}", flush=True)
                sleep(delay)
                continue
            if attempt:
                require(monotonic() < deadline, "等待遥测刷新期间原任务已超时")
                print("遥测已恢复，继续核对原任务。", flush=True)
            return status

    def _capture_after_pose(self, arm, job_id, timeout_s, guard):
        # 任务释放、首次停稳和取图时发现的速度超限共用同一截止时间。
        budget = min(timeout_s, POSE_SETTLE_S)
        deadline = monotonic()+budget
        reason = "仍未确认任务释放及停稳反馈"
        reported_speed = False
        while monotonic() < deadline:
            status = self._action_status(deadline, job_id=job_id)
            job = status.get("job") or {}
            check_pose_job(job, job_id, arm)
            require(job["state"] != "pending", "末端任务进度异常回退")
            stamp = (status.get("reading_times") or {}).get(arm+"_pose")
            if (job["state"] == "succeeded" and finite_number(stamp) and stamp > self.status["time"]
                    and stamp >= job.get("finished", 0) and not status.get("arm_poll_paused")
                    and status["readings"]["health"]["execution"]["arm_state_"+arm] == "idle"):
                try:
                    for side in SIDES:
                        fresh_stamp(status, side+"_joints")
                except TelemetryUnavailable as exc:
                    reason = str(exc)
                else:
                    try:
                        check_joint_speeds(status)
                        if monotonic() > deadline:
                            break
                        return self.http.capture(self.seq, timeout_s, guard=guard)
                    except JointSpeedHigh as exc:
                        reason = str(exc)
                        if not reported_speed:
                            print(f"{reason}，每 0.1 秒复查一次，等待停稳后重新观测", flush=True)
                            reported_speed = True
            remaining = deadline-monotonic()
            if remaining <= 0:
                break
            sleep(min(.1, remaining))
        raise RobotTimeout(f"{arm} 臂进度已达 100%，等待停稳超时（{budget:g} 秒），{reason}")

    def move_and_wait(self, arm, target, sample):
        if self.receiving:
            require(arm == "left", "接瓶期间只允许移动左臂")
        offset = sample.offset(arm)
        if self.awaiting_tray_grasp:
            reason = sample.tray_height_error(arm, target)
            if reason:
                raise PosePlanRejected(f"本地拦截，{reason}，未下发运动")
        label = "交接下移目标" if self.handoff_retry_job is not None else "GPT 目标"
        print(f"当前 {sample.pose(arm)}\n{label} {target}", flush=True)
        if self.right_after_handoff == "open":
            require(arm == "right", "交接后撤离只允许移动右臂")
            confirm(self.confirmation, "核实左爪独立夹稳、瓶身直立、右爪张开且整段撤离路径不会勾碰瓶子或左臂", "move", arm=arm, target=target)
        else:
            confirm(self.confirmation, "核实瓶子未动、目标正确、双臂及整段路径净空、持瓶时夹稳且直立", "move", arm=arm, target=target)
        before = self._fresh(sample)
        if self.handoff_retry_job is not None:
            require(arm == "left" and set(self.held) == {"right"}
                    and abs(opening(before, "left")-grip_limits(before, "left")[1]) <= .04,
                    "交接修正下移前未确认右爪持瓶和左爪全开")
        _check_target(endpoint(before, arm), target, offset)
        if self.resume is not None:
            require(not self.resume_release, "尚未完成松爪，禁止移动")
            require(arm == "left", "恢复首步只允许移动左臂")
            check_resume(before, self.resume, self.cal)
            self.resume = None
        self.mode_retry = None
        job_id = self.http._submit_job("pose", pose_command(arm, target))
        deadline = monotonic()+POSE_TIMEOUT_S
        progress = None
        allow_replan = True
        while monotonic() < deadline:
            sleep(.2)
            status = self._action_status(deadline, job_id=job_id, pose_arm=arm if allow_replan else None)
            job = status.get("job") or {}
            if job_id and allow_replan and mode_read_conflict(job, arm):
                require(job_id != (before.get("job") or {}).get("id"), "尚未确认新末端任务")
                self._recover_mode(before, job, arm, deadline)
            job_id = job_id or job.get("id")
            require(job_id != (before.get("job") or {}).get("id"), "尚未确认新末端任务")
            try:
                check_pose_job(job, job_id, arm, allow_replan=allow_replan)
            except PosePlanRejected:
                # 未下发的拒绝必须与原任务、现场停稳状态和持瓶反馈一致。
                after = self.http.ready(required=REQUIRED)
                require((after.get("job") or {}).get("id") == job_id, "规划拒绝后任务被替换")
                self._unchanged(before, after)
                self._check_held(after)
                raise
            progress = job.get("progress")
            if job.get("phase") == "command_sent" or (finite_number(progress) and progress > 0):
                allow_replan = False
            if job["state"] != "pending" and finite_number(progress) and progress == 1.:
                self.last_move = arm, target, job_id
                if self.handoff_retry_job is not None:
                    self.handoff_retry_job = job_id
                print(f"{arm} 臂末端任务进度 100%，进入下一轮观测", flush=True)
                return
        raise RobotTimeout(f"{arm} 臂控制台任务进度超时（{POSE_TIMEOUT_S:g} 秒），最后进度 {progress!r}")

    def _confirm_empty_close(self, arm):
        require(arm == "right" and self.right_after_handoff == "open" and set(self.held) == {"left"},
                "未确认交接松爪，禁止闭合空载右爪")
        confirm(self.confirmation, "确认右臂已撤离，左爪独立持瓶，右爪两指间及闭合路径净空，允许原地闭合空爪",
                "close_empty", arm=arm)

    def grip_and_wait(self, arm, action, sample, *, release_requirement=None, release_site=None):
        # 第 6 步左爪张开开始接瓶。第 5 步右臂运瓶期间仍监测右爪。
        if not self.placing and arm == "left" and action == "open" and "right" in self.held:
            self.receiving = True
        empty_close = action == "close_empty"
        closing = action in ("close", "close_empty")
        releasing = action == "open" and arm in self.held
        right_release = not self.placing and self.receiving and releasing and arm == "right"
        correcting = self.handoff_retry_job is not None
        reclose = correcting and arm == "right" and action == "close"
        if correcting:
            require(self.receiving and not self.placing and (
                (reclose and set(self.held) == {"left"})
                or (releasing and set(self.held) == {"left", "right"})
                or (arm == "left" and action == "close" and set(self.held) == {"right"})),
                "交接修正夹持顺序异常")
        if empty_close:
            self._confirm_empty_close(arm)
        elif releasing and self.placing:
            require(release_requirement, "放瓶缺少松爪条件")
            confirm(self.confirmation, release_requirement, "release", arm=arm)
        elif releasing and arm == "right":
            require("left" in self.held, "左爪未接瓶")
            confirm(self.confirmation, "确认左爪已独立接稳，允许松开右爪", "release", arm=arm)
        elif releasing and correcting:
            confirm(self.confirmation, "确认右爪重新夹稳瓶身且可独立持瓶，左爪张开路径净空，允许松开左爪",
                    "release", arm="left")
        elif releasing:
            confirm(self.confirmation, "确认瓶底已由桌面支撑且距盘左缘至少 7 cm，允许松开左爪", "release", arm=arm)
        elif closing:
            confirm(self.confirmation, f"确认 {arm} 爪两指已对准目标瓶身、闭合路径净空，允许闭爪", "close", arm=arm)
        else:
            confirm(self.confirmation, f"确认 {arm} 爪周围净空，允许执行 {action}", action, arm=arm)
        before = self._fresh(sample)
        if releasing and release_site == "tray":
            reason = sample.tray_height_error(arm, endpoint(before, arm))
            if reason:
                raise RobotError(f"松爪前实测{reason}，禁止松爪")
        if closing and self.awaiting_tray_grasp:
            reason = sample.tray_height_error(arm, endpoint(before, arm))
            if reason:
                raise RobotError(f"闭爪前实测{reason}，禁止闭爪")
        if self.resume is not None:
            require(self.resume_release and arm == "left" and releasing and action == "open",
                    "恢复时首个夹爪动作不符")
            check_resume(before, self.resume, self.cal)
            self.resume = None
        body = grip_command(before, arm, "close" if empty_close else action)
        if releasing:
            self.held.pop(arm)
            if arm == "left" and self.right_after_handoff == "closed":
                self.right_after_handoff = "table"
        if self.retry_empty_arm:
            require(arm == self.retry_empty_arm and action == "open", "滑脱后须先确认空爪并张开")
            self.retry_empty_arm = None
        if reclose:
            # 只允许在已确认右爪张开不足的交接中，从部分张开状态重新闭合。
            pos = opening(before, "right")
            require(0 <= pos < grip_limits(before, "right")[1]-.04
                    and abs(pos-opening(self.status, "right")) <= .04,
                    "右爪开度已恢复或状态异常，禁止再次闭合")
        elif closing:
            require(abs(opening(before, arm)-grip_command(before, arm, "open")["target"]) <= .04,
                    "闭合前未确认夹爪张开")
        if self.receiving and arm == "left" and action == "close":
            # 确认期间右臂读数可能变化。仅检查最新相对高度，不限制右臂相对示范的漂移。
            gap = check_receive_gap(sample, endpoint(before, "left"), endpoint(before, "right"))
            print(f"接瓶闭爪前实测右、左指垫垂直间距 {gap*100:.2f} cm", flush=True)
        job_id = self.http._submit_job("gripper", body)
        if empty_close and not self.placing:
            # 撤离已结束，允许右爪从张开向闭限位运动，左爪仍持续监测。
            self.right_after_handoff = "closing"
        deadline = monotonic()+9.
        last, stamp, count = None, before["time"], 0
        previous_id = (before.get("job") or {}).get("id")
        stalled = []
        while monotonic() < deadline:
            sleep(.2)
            status = self._action_status(deadline, grip=arm)
            job = status.get("job") or {}
            if correcting or right_release:
                require(job.get("state") not in ("failed", "cancelled") and not job.get("error"),
                        "交接夹爪任务失败或取消")
                if job.get("id") != previous_id:
                    if job_id is None:
                        job_id = job.get("id")
                    require(job_id and job.get("id") == job_id and job.get("kind") == "gripper-"+arm,
                            "交接夹爪任务被替换")
            t = fresh_stamp(status, arm+"_grip")
            if t <= stamp:
                continue
            pos = opening(status, arm)
            if correcting or right_release:
                finished = (job_id and job.get("id") == job_id and job_id != previous_id
                            and job.get("state") == "succeeded" and finite_number(job.get("finished"))
                            and t > job["finished"])
                if right_release:
                    if finished and 0 <= pos < body["target"]-.04:
                        stalled = [*stalled[-2:], pos]
                    else:
                        stalled.clear()
                if correcting and not finished:
                    continue
            valid = in_grip_range(status, self.cal, arm, pos) if action == "close" else abs(pos-body["target"]) <= .04
            # 仅放回交接允许判定抓空。夹持区间之外的其他读数仍走超时中止。
            missed = (self.placing and action == "close" and arm == "right" and set(self.held) == {"left"}
                      and abs(pos-body["target"]) <= .04)
            stamp = t
            if not (valid or missed):
                last, count = None, 0
                continue
            count = count+1 if last is not None and abs(last-pos) <= .01 else 1
            last = pos
            if count >= 3:
                if correcting:
                    self.handoff_retry_job = job_id
                if missed:
                    job = status.get("job") or {}
                    require(job.get("state") not in ("failed", "cancelled") and not job.get("error"),
                            "交接闭爪任务异常，禁止重试")
                    self.retry_empty_arm = arm
                    raise RightHandoffEmpty(f"右爪接瓶抓空，开度 {pos:.3f} rad")
                if empty_close:
                    if not self.placing:
                        self.right_after_handoff = "closed"
                elif closing:
                    confirm(self.confirmation, f"{arm} 开度 {pos:.3f} rad，现场核实已夹稳指定瓶且直立", "held", arm=arm)
                    self.held[arm] = pos
                    if arm == "left" and self.right_after_handoff == "table":
                        self.right_after_handoff = "closed"
                    self.awaiting_tray_grasp = False
                elif releasing and not self.placing and arm == "right":
                    self.receiving = False
                    self.handoff_retry_job = None
                    self.right_after_handoff = "open"
                return
        if right_release and len(stalled) == 3 and max(stalled)-min(stalled) <= .01:
            self._blocked_right_release(job_id, stalled[-1], body["target"])
        if empty_close:
            raise RobotTimeout("撤离后空载左爪未闭合到位" if arm == "left" else "撤离后空载右爪未闭合到位")
        raise RobotTimeout(f"{arm} 爪未确认稳定夹持，请核查是否空夹、未闭合或开度超出可选区间"
                           if closing else f"{arm} 爪未确认张开到位")

    def _blocked_right_release(self, job_id, last, target):
        """只在原任务结束、开度仍稳定不足且左爪保持夹持时允许反向闭合。"""
        status = self.http.ready(required=REQUIRED)
        self._active()
        stationary(status, self.cal, warnings=self.warnings)
        self._check_held(status)
        job = status.get("job") or {}
        pos = opening(status, "right")
        require(job.get("id") == job_id and job.get("kind") == "gripper-right"
                and job.get("state") == "succeeded" and not job.get("error")
                and set(self.held) == {"left"} and abs(pos-last) <= .01
                and 0 <= pos < target-.04, "右爪张开超时后任务或开度变化，禁止重新闭合")
        self.handoff_retry_job = job_id
        raise RightReleaseTimeout(f"right 爪未确认张开到位，实测 {pos:.3f} rad，目标 {target:.3f} rad")
