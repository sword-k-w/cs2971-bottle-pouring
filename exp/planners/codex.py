"""Codex is the caller. No remote model, planner selection or motion in this module."""
from copy import deepcopy
import re

from .base import validate, vector

# Required payload fields. cmd, tag and request_id are common to all commands.
FIELDS = {
    "pose": ("xyz", "pitch", "yaw", "obstacles"),
    "open": ("rad",), "close": (), "observe": (), "sense": (), "survey": (),
    "head": ("pitch", "yaw"), "lift": ("height",), "drive": ("kind", "amount"),
    "confirm_grip": ("stable",), "transport": ("clear",), "plan_exit": ("goal",),
    "hold": (), "stop": (), "finish": (),
}
OPTIONAL = {"observe": {"bbox"}, "pose": {"arm", "roll", "set_down"}, "open": {"arm", "supported"}, "close": {"arm"}}


def action(raw, request, used_tags):
    if not isinstance(raw, dict) or raw.get("request_id") != request["request_id"]:
        raise ValueError("Missing or stale request_id")
    cmd, tag = raw.get("cmd"), raw.get("tag")
    if not isinstance(cmd, str) or cmd not in FIELDS:
        raise ValueError("Unknown cmd")
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", tag) or tag in used_tags:
        raise ValueError("Invalid or reused tag")
    required = {"request_id", "cmd", "tag", *FIELDS[cmd]}
    if not required <= raw.keys() or raw.keys() - required - OPTIONAL.get(cmd, set()):
        raise ValueError(f"Unexpected or missing fields for {cmd}")
    a = deepcopy(raw)
    if cmd == "observe" and "bbox" in a:
        if request["context"].get("target") != "manual":
            raise ValueError("Pixel boxes require manual target mode")
        x, y, r, b = vector(a["bbox"], 4)
        if not all(type(v) is int for v in a["bbox"]) or not (0 <= x < r and 0 <= y < b):
            raise ValueError("Invalid pixel box")
    if cmd in ("pose", "open", "close"):
        arm = request["context"]["arm"]
        a.setdefault("arm", arm)
        if a["arm"] not in ("left", "right") or arm not in ("auto", a["arm"]):
            raise ValueError("Specify a concrete allowed arm")
    if cmd == "pose":
        if "set_down" in a and a["set_down"] is not True:
            raise ValueError("Confirm vertical set-down")
        a.setdefault("roll", 0)
        if not isinstance(a["obstacles"], list):
            raise ValueError("Expected obstacle list")
        for o in a["obstacles"]:
            if vector(o, 4)[2] <= 0:
                raise ValueError("Invalid obstacle radius")
        pose_plan(a, request["context"])
    if cmd == "confirm_grip" and a["stable"] is not True:
        raise ValueError("Trial lift needs visual stability confirmation")
    if cmd == "transport" and a["clear"] is not True:
        raise ValueError("Confirm transport posture and clearance")
    if cmd == "plan_exit":
        vector(a["goal"], 3)
    if cmd == "head":
        vector([a["pitch"], a["yaw"]], 2)
    if cmd == "open" and not 0 < vector([a["rad"]], 1)[0] <= 1.44:
        raise ValueError("Invalid gripper opening")
    if cmd == "lift" and not .332 <= vector([a["height"]], 1)[0] <= .550:
        raise ValueError("Lift target outside controller range")
    if cmd == "drive":
        if a["kind"] not in ("move", "turn") or not vector([a["amount"]], 1)[0]:
            raise ValueError("Invalid drive segment")
    return a


def pose_plan(a, context):
    return validate(dict(arm=a["arm"], xyz_m=a["xyz"],
                         zyx_deg=[a["yaw"], a["pitch"], a["roll"]]), context)


def pose_context(context, a):
    """Agent obstacles can add to measured constraints, never erase them."""
    scene = deepcopy(context["scene"])
    obstacles = scene.setdefault("obstacles_xyr_top_m", [])
    for item in a["obstacles"]:
        if item not in obstacles:
            obstacles.append(item)
    return dict(context, scene=scene, step_rad=.006)
