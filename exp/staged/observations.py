"""Head RGB-D and feedback from the same published Robot capture."""
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from robot.feedback import Observation
from ..execution.transfer import tray_coordinates, xyz_world
from ..grasp.x1_real_kinematics import HeadRGBDMapper
from ..navigation.navigation import DepthView, depth_surface
from ..navigation.station_motion import ObservationMissing
from ..perception.target_selector import localize


@dataclass(frozen=True)
class Scene:
    observation_id: str
    points: np.ndarray  # external surfaces in odometry coordinates
    bottle: dict | None = None  # target_selector fit in chassis_base_link, plus color
    view: DepthView | None = None
    mapper: HeadRGBDMapper | None = None


class Perception(Protocol):
    def __call__(self, obs: Observation, color: str, support: float | None,
                 payload: dict | None, *, accept=None) -> Scene: ...


def inside_source(cfg, pose, b):
    """Reject same-color background objects before deciding whether a fit is unique."""
    xy = xyz_world([*b["center_xy_m"], b["support_z_m"]], pose)[:2]
    along, depth = tray_coordinates(cfg, xy)
    width, length = cfg["source_size_m"]
    return abs(along) <= width/2 and 0 <= depth <= length


def rgb(frame):
    if frame.encoding != "rgb8":
        raise ValueError("Expected packed RGB")
    return np.frombuffer(frame.data, np.uint8).reshape(frame.shape)


class X1Perception:
    """Decode registered X1 frames without reconnecting to cameras or reading an SDK."""
    def __init__(self, calibration_id, calibration=None, cables=None):
        self.calibration_id = calibration_id
        self.mapper = HeadRGBDMapper(calibration) if calibration else HeadRGBDMapper()
        self.cables = cables

    def __call__(self, obs, color, support, payload, *, accept=None):
        if obs.calibration_id != self.calibration_id:
            raise ValueError("Unexpected camera calibration")
        s = obs.state
        body = dict(lift_m=s.lift.height_m, head_pitch_yaw_rad=[s.head.pitch_rad, s.head.yaw_rad])
        for side in s.arms:
            body["q_"+side] = s.arms[side].positions_rad
            body[f"grip_{side}_rad"] = s.grippers[side].opening_rad
        frame = obs.frames["head_depth"]
        if frame.encoding != "depth_f32le_m":
            raise ValueError("Expected depth in metres")
        metres = np.frombuffer(frame.data, "<f4").reshape(frame.shape)
        valid = np.isfinite(metres) & (metres > 0) & (metres < 65.535)
        depth = np.rint(np.where(valid, metres, 0)*1000).astype(np.uint16)
        views = []
        points = depth_surface(self.mapper, body, depth, s.base.odometry, payload,
                               cables=self.cables, views=views)
        fit = None
        if support is not None:
            bgr = cv2.cvtColor(rgb(obs.frames["head_rgb"]), cv2.COLOR_RGB2BGR)
            try:
                fit = localize(bgr, depth, body, support, color, calibration=self.mapper.calib_dir,
                               accept=accept)
            except ValueError as exc:
                raise ObservationMissing(str(exc)) from exc
            fit["color"] = color
        return Scene(obs.observation_id, points, fit, views[0], self.mapper)
