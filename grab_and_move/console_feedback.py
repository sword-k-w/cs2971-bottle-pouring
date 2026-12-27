"""独占控制台会话中的遥测时效、健康和持瓶检查。"""

import logging
from math import isfinite

from robot.errors import RobotError, TransientReadError
from robot.types import Arm

from .pick import HeldBottle


RETRY_DELAYS = (.1, .2, .4)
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
    elif not 0 <= now - stamp <= 2.:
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


def pose_observer(held: HeldBottle | Arm | None, logger: logging.Logger):
    """为一次姿态操作记录初始夹爪开度，返回每次轮询使用的检查函数。"""
    holding = held.arm if isinstance(held, HeldBottle) else held
    if holding not in (None, "left", "right"):
        raise RobotError("无效的持瓶侧")
    opening = held.opening_rad if isinstance(held, HeldBottle) else None
    contact_seen = isinstance(held, HeldBottle)

    def observe(status):
        nonlocal opening, contact_seen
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
        contact = health["execution"].get("is_holding_object")
        if holding is None:
            if contact is True:
                raise RobotError("空爪模式检测到持物")
            return
        key = holding + "_grip"
        fresh_stamp(status, key)
        grip = readings[key]["position"]
        if not holding_opening(grip, holding, status) or contact is False:
            raise RobotError(f"{holding} 夹持未确认，开度 {grip} rad")
        if contact_seen and contact is not True:
            raise RobotError("持物反馈丢失")
        contact_seen = contact_seen or contact is True
        if opening is None:
            opening = grip
            logger.info("持瓶侧 %s，接管前开度 %.3f rad", holding, opening)
            if not contact_seen:
                logger.info("持物标志未知，开度监测无法识别开度不变的滑落")

    return observe
