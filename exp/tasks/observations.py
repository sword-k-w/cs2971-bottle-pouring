"""Build replay or simulation observations without opening an SDK connection."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from perception.target_selector import localize
from planners.base import vector


def load_real(folder, context, bbox, calibration):
    image = cv2.imread(str(folder / "head_rgb.jpg"))
    depth = cv2.imread(str(folder / "head_depth.png"), -1)
    if image is None or depth is None:
        raise ValueError("Missing head_rgb.jpg or head_depth.png")
    state = json.loads((folder / "body_state.json").read_text())
    body = {k: state[k] for k in ("lift_m", "head_pitch_yaw_rad", "q_left", "q_right",
                                  "grip_left_rad", "grip_right_rad")}
    vector(body["head_pitch_yaw_rad"], 2)
    for arm in ("left", "right"):
        vector(body["q_"+arm], 6)
        vector([body[f"grip_{arm}_rad"]], 1)
    if state.get("camera_warnings"):
        context["camera_warnings"] = state["camera_warnings"]
    scene = context["scene"]
    vector([body["lift_m"], scene["table_z_m"]], 2)
    observation_id = hashlib.sha256()
    for filename in ("body_state.json", "head_rgb.jpg", "head_depth.png"):
        observation_id.update(hashlib.sha256((folder/filename).read_bytes()).digest())
    context.update(frame="chassis_base_link", body=body, observation_id=observation_id.hexdigest())
    if context["stage"] == "agent":
        # Losing sight of the bottle during transport must not suppress feedback.
        if "support_z_m" in scene and (context["target"] != "manual" or bbox):
            support, = vector([scene["support_z_m"]], 1)
            try:
                context["bottle"] = localize(image, depth, body, support, context["target"], bbox, calibration)
            except (ValueError, OSError, cv2.error) as exc:
                context["localization_warning"] = str(exc)
        if "bottle" in context:
            x, y, r, b = context["bottle"]["bbox_xyxy"]
            cv2.rectangle(image, (x, y), (r-1, b-1), (0, 230, 255), 2)
    elif context["stage"] in ("grasp", "regrasp"):
        support, = vector([scene["support_z_m"]], 1)
        context["bottle"] = localize(image, depth, body, support, context["target"], bbox, calibration)
        x, y, r, b = context["bottle"]["bbox_xyxy"]
        cv2.rectangle(image, (x, y), (r-1, b-1), (0, 230, 255), 2)
    elif context["stage"] != "dock":
        bottle = scene["held_bottle"]
        vector(bottle["center_xy_m"], 2)
        if min(vector([bottle["height_m"], bottle["radius_m"]], 2)) <= 0:
            raise ValueError("Invalid held bottle dimensions")
        vector([bottle["support_z_m"]], 1)
        if bottle["color"] != context["target"] or context["arm"] == "auto":
            raise ValueError("Match held_bottle.color and select the holding arm")
        context["bottle"] = bottle
    return cv2.imencode(".jpg", image)[1].tobytes()


def load_sim(path, context):
    if context["target"] == "manual" or context["stage"] not in ("grasp", "regrasp"):
        raise ValueError("MuJoCo check requires a named bottle and grasp or regrasp")
    geometry = json.loads(Path(path).read_text())
    objects = {o["name"]: o for o in geometry["objects"]}
    name = context["target"].title()+"Bottle"
    obj, cap = objects[name], objects[name+"_Cap"]
    x, y, z = obj["position"]
    bottom = z-obj["size"][2]/2
    top = cap["position"][2]+cap["size"][2]/2
    context.update(frame="sim_world", bottle=dict(center_xy_m=[x, y], support_z_m=bottom,
                   height_m=top-bottom, radius_m=obj["size"][0]/2),
                   objects=[{k: obj[k] for k in ("name", "position", "size")} for obj in objects.values()])
    return geometry
