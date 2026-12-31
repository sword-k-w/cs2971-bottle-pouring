"""独占控制台会话中的遥测时效、健康和持瓶检查。"""

import logging
from collections.abc import Callable
from math import isfinite
from threading import Event, Lock

from robot.errors import RobotError, TransientReadError
from robot.feedback import RobotFeedback
from robot.types import Arm

from .pick import HeldBottle


RETRY_DELAYS = (.1, .2, .4)
MAX_READING_AGE_S = 2.0
HOLD_MIN_RAD = .10
SITE_WARNINGS = frozenset(("body", "left_gripper", "right_gripper"))


class TelemetryUnavailable(TransientReadError):
    """控制台有应答，但当前快照没有可用的遥测样本。"""


def finite_number(value):
    return type(value) in (float, int) and isfinite(value)


def holding_opening(value, arm, status=None):
    """仅用于已确认持瓶后的监测。无控制台限位时沿用现场全开值。"""
    limits = ((status or {}).get("limits") or {}).get(arm) or {}
    open_rad = limits.get("gripper_open_rad", 1.526)
    return (finite_number(value) and finite_number(open_rad) and open_rad <= 1.6
            and HOLD_MIN_RAD <= value < open_rad - .10)


def check_contact(seen: bool, value: bool | None) -> bool:
    """与 live_trip 一致，只有实际收到 True 才进入持续要求信号的状态。"""
    if value is False or (seen and value is not True):
        raise RobotError("持物反馈丢失")
    return seen or value is True


class CarryMonitor:
    """一段连续持瓶过程。控制台和 SDK 共用信号历史，不从抓取记录推断接触。"""

    def __init__(self, arm: Arm | None, warn: Callable[[str], None] | None = None):
        if arm not in (None, "left", "right"):
            raise RobotError("无效的持瓶侧")
        self._arm = arm
        self._warn = warn if warn is not None else logging.getLogger(__name__).warning
        self._lock = Lock()
        self._transporting = Event()
        self._seen = False
        self._warned = False

    @property
    def seen_contact(self) -> bool:
        with self._lock:
            return self._seen

    @property
    def arm(self) -> Arm:
        if self._arm is None:
            raise RobotError("尚未识别持瓶臂")
        return self._arm

    def bind(self, arm: Arm):
        """Bind once after visual identification and before activating supervision."""
        if arm not in ("left", "right") or self._arm not in (None, arm):
            raise RobotError("持瓶监测侧不符")
        self._arm = arm

    def start(self, status):
        """抓取完成后先读控制台，再启用后台 SDK 持瓶检查。"""
        self.console(status)
        self._transporting.set()

    def resume(self, arm: Arm, *, seen_contact: bool):
        """Restore the contact requirement before the new session's first SDK read."""
        self.bind(arm)
        if seen_contact:
            self.contact(True)
        self._transporting.set()

    def hand_to_place(self, status):
        """交给放瓶流程，后续允许有意松爪和重抓。"""
        self.console(status)
        self._transporting.clear()

    def supervise(self, state: RobotFeedback):
        if self._transporting.is_set():
            self.feedback(state)

    def contact(self, value):
        """A chassis health RPC has contact only. Its paired grip reading follows separately."""
        with self._lock:
            self._seen = check_contact(self._seen, value)

    def check(self, contact, opening, status=None):
        if not holding_opening(opening, self.arm, status) or contact is False:
            raise RobotError(f"{self.arm} 夹持未确认，开度 {opening} rad，持物标志 {contact}")
        with self._lock:
            self._seen = check_contact(self._seen, contact)
            report = not self._seen and not self._warned
            self._warned = self._warned or report
        if report:
            self._warn(f"警告：整机持物标志未知（UNKNOWN），按 {self.arm} 爪开度 {opening:.3f} rad 监测，"
                       "无法识别开度不变的滑脱。")

    def console(self, status):
        fresh_stamp(status, "health")
        key = self.arm + "_grip"
        fresh_stamp(status, key)
        readings = status["readings"]
        self.check(readings["health"]["execution"].get("is_holding_object"),
                   readings[key]["position"], status)

    def feedback(self, state: RobotFeedback):
        grip = state.grippers[self.arm]
        contact = {"CANDIDATE": True, "NONE": False, "UNKNOWN": None}[grip.contact]
        self.check(contact, grip.opening_rad)


def fresh_stamp(status, key):
    reading = (status.get("readings") or {}).get(key)
    stamp = (status.get("reading_times") or {}).get(key)
    now = status.get("time")
    field = None
    if key == "mode":
        field = "mode"
    elif key == "lift" or key.endswith(("_grip", "_joints")):
        field = "position"
    if (status.get("errors") or {}).get(key):
        reason = "控制台报告读取错误"
    elif not isinstance(reading, dict) or not reading or (field and reading.get(field) is None):
        reason = "无读数"
    elif not finite_number(stamp) or not finite_number(now):
        reason = "时间戳缺失或无效"
    elif not 0 <= now - stamp <= MAX_READING_AGE_S:
        reason = f"帧龄 {now-stamp:.3f} 秒"
    else:
        return stamp
    raise TelemetryUnavailable(f"控制台 {key} 反馈缺失或过期（{reason}）")


def healthy(status, *, warnings=frozenset(), before_control=False):
    def require(condition, message):
        if not condition:
            raise RobotError(message)

    fresh_stamp(status, "health")
    r = status["readings"]
    health = r["health"]
    require(status.get("connected") is True and not status.get("telemetry_paused")
            and status["drive"].get("enabled") is False
            and health["motion"].get("is_navigating") is False, "设备未就绪或底盘正在导航")
    safety = health["safety"]
    require(status.get("estopped") is False and safety["emergency_stop_active"] is False and not safety["fault_alerts"]
            and health["health"]["active_error_count"] == 0
            and health["energy"]["has_power_fault"] is False, "急停、机器人健康或供电异常")
    components = safety["component_health"]
    for key in ("body", "chassis", "head", "left_arm", "right_arm", "left_gripper", "right_gripper"):
        if key in SITE_WARNINGS and key in warnings and components.get(key) == "error":
            continue
        require(components.get(key) == "ok", f"{key} 健康状态未确认，请现场排查")
    if not before_control:
        fresh_stamp(status, "mode")
        require(r["mode"]["mode"] == 1, "请在控制台切换到关节模式")


def pose_observer(held: HeldBottle | Arm | None, logger: logging.Logger, *,
                  carry: CarryMonitor | None = None):
    """姿态轮询检查。持瓶记录只指定持瓶侧，整机接触信号以实际读数为准。"""
    holding = held.arm if isinstance(held, HeldBottle) else held
    if holding not in (None, "left", "right"):
        raise RobotError("无效的持瓶侧")
    if carry is not None and carry.arm != holding:
        raise RobotError("持瓶监测侧不符")
    if holding and carry is None:
        carry = CarryMonitor(holding, logger.warning if isinstance(held, HeldBottle) else logger.info)

    def observe(status):
        if status.get("connected") is not True or status.get("telemetry_paused"):
            raise RobotError("控制台遥测不可用")
        fresh_stamp(status, "health")
        readings = status["readings"]
        health = readings["health"]
        safety = health["safety"]
        if (safety.get("emergency_stop_active") is not False or safety.get("fault_alerts")
                or health["health"].get("active_error_count") != 0):
            raise RobotError("急停、故障告警或健康状态未确认")
        if health["motion"].get("is_navigating") is not False:
            raise RobotError("底盘正在导航或导航状态未知")
        if holding is None:
            if health["execution"].get("is_holding_object") is True:
                raise RobotError("空爪模式检测到持物")
            return
        assert carry is not None
        carry.console(status)

    return observe
