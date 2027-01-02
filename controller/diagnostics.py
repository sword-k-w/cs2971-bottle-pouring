"""Interpret task and route records without importing device or site code."""

from collections.abc import Mapping, Sequence
from typing import Any

STEP_NAMES = {
    "pre_pick": "抓瓶前检查", "pick": "抓瓶", "pre_transfer": "抓瓶后转运检查",
    "prepare_move": "移动准备", "to_tray_2": "持瓶去程", "finish_move": "移动结束摆姿",
    "prepare_pour_pose": "倾倒准备摆姿", "observe_hold": "持瓶交接", "approach": "视觉粗调",
    "bind_j6": "绑定倾倒参考位", "pour": "定量倾倒", "reading": "液量读数",
    "manual_pour": "手动试倒", "checking_no_flow": "停流复核", "reset_handoff": "归位交接",
    "pre_return": "返程前检查", "return_home": "持瓶返程", "place": "原位放瓶",
}
ROUTES = ("to_tray_2", "return_home")
_REQUEST_NAMES = {
    "sent": "已发送", "partial": "仅部分设备确认已发送", "unknown": "发送情况未知",
    "no_lease": "未发送（交接期间未确认控制权）", "unavailable": "未取得停止请求证据",
}


def failed_step(stage: str | None, events: Sequence[Mapping[str, Any]]) -> str | None:
    """Only recognize step markers in the final occurrence of the failed stage."""
    if not stage:
        return None
    step = None
    for event in events:
        if event.get("state") != stage:
            continue
        message = event.get("progress")
        if message is None:
            step = None
        elif not isinstance(message, str):
            continue
        elif message in STEP_NAMES:
            step = message
        elif message.startswith("抓瓶前检查"):
            step = "pre_pick"
        elif message.startswith("pick color="):
            step = "pick"
        elif message.startswith("picked position="):
            step = "pre_transfer"
        elif message.startswith("回程前检查"):
            step = "pre_return"
        elif message.startswith("place position="):
            step = "place"
        elif message.startswith(("pour attempt=", "pour probe=", "pour returned ", "volume probe ", "flow correction ")):
            step = "pour"
        elif message.startswith(("reading status=", "reading_unavailable ")):
            step = "reading"
        elif message.startswith("manual_pour_"):
            step = "manual_pour"
        elif message.startswith("reset_handoff "):
            step = "reset_handoff"
    return step


def route_evidence(record: Mapping[str, Any]) -> dict[str, bool | None]:
    """Keep only the two route checks. Missing evidence must stay unknown."""
    return {f"route_{key}": record[key] if type(record.get(key)) is bool else None
            for key in ("stopped", "released")}


def stop_request(stop: Mapping[str, Any]) -> str | None:
    if not stop or stop.get("scope", "robot") != "robot":
        return None
    devices = list((stop.get("devices") or {}).values())
    if not devices:
        return "unknown"
    sent = sum(d.get("requested") is True for d in devices)
    if sent:
        return "sent" if sent == len(devices) else "partial"
    errors = [d.get("error") or {} for d in devices]
    if all(e.get("code") == "stop_unavailable" for e in errors):
        if all(e.get("reason") == "No confirmed console lease during handoff" for e in errors):
            return "no_lease"
        return "unavailable"
    # A transport timeout does not establish whether the request arrived.
    return "unknown"


def failure_text(step: str | None, stopped: bool | None, released: bool | None,
                 request: str | None, confirmed: bool | None) -> str:
    fields = []
    if step:
        fields.append(f"失败步骤={STEP_NAMES.get(step, step)} ({step})")
    if step in ROUTES:
        fields.append("路线底盘停稳=" + _check(stopped))
        fields.append("路线控制权释放=" + _check(released))
    if request:
        fields.append("整机停止请求=" + _REQUEST_NAMES.get(request, "未知"))
        fields.append("整机停稳已确认" if confirmed is True else "整机停稳未确认，请现场核实")
    elif confirmed is not None:
        fields.append("停稳已确认" if confirmed is True else "停稳未确认")
    return "  ".join(fields)


def _check(value: bool | None) -> str:
    return "已确认" if value is True else "未确认" if value is False else "无记录"
