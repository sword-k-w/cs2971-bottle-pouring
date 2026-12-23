"""独占控制台会话中的遥测时效、健康和持瓶检查。"""

import logging
from math import isfinite

from robot.errors import RobotError
from robot.types import Arm

from .pick import HeldBottle


def finite_number(value):
    return type(value) in (float, int) and isfinite(value)


def fresh_stamp(status, key):
    stamp = (status.get("reading_times") or {}).get(key)
    now = status.get("time")
    if ((status.get("readings") or {}).get(key) is None
            or not finite_number(stamp) or not finite_number(now) or not 0 <= now - stamp <= 2.
            or (status.get("errors") or {}).get(key)):
        raise RobotError(f"控制台 {key} 反馈缺失或过期")
    return stamp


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
        if not finite_number(grip) or not .15 < grip < .72 or contact is False:
            raise RobotError(f"{holding} 夹持未确认，开度 {grip} rad")
        if contact_seen and contact is not True:
            raise RobotError("持物反馈丢失")
        contact_seen = contact_seen or contact is True
        if opening is None:
            opening = grip
            logger.info("持瓶侧 %s，接管前开度 %.3f rad", holding, opening)
            if not contact_seen:
                logger.info("持物标志未知，开度监测无法识别开度不变的滑落")
        if abs(grip - opening) > .04:
            raise RobotError(f"{holding} 夹爪开度变化超限 {opening:.3f} → {grip:.3f} rad")

    return observe
