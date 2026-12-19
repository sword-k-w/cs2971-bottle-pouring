"""Offline integration with a simulated tabletop and the adaptive pouring policy."""
from itertools import repeat
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from controller.examples.module_fixtures import TASK, sample_reader
from controller.models import MockProvider
from robot.mock import MockRobot

from ..execution.transfer import local, xyz_world
from .cycle import Transfer
from .integration import build_controller as assemble_controller
from .motion import bottle_pose
from .observations import Scene


def mock_site(destination=1.):
    return dict(support_z_m=.76, table_z_m=.75, margin_m=.015, transfer=dict(
        source_edge_m=[.4, .2, .4, -.2], source_size_m=[.4, .3],
        destination_edge_m=[destination+.4, .2, destination+.4, -.2],
        cylinder_odom_m=[destination+.5, 0., .97, .02], position_tol_m=.01,
        heading_tol_deg=3., measurement_basis="synthetic staged task only",
        staging_xy_m=[.5, .36], transport_tcp_m=[.35, .15, 1.],
        source_route=[[0., 0., 0.]], destination_route=[[destination, 0., 0.]]))


class Tabletop:
    """MockRobot supplies 2x2 images, so simulate detections separately from the backend."""
    def __init__(self, site, color="blue"):
        self.at = np.array([.55, .08, site["support_z_m"]])
        self.color = color
        x, y, z, r = site["transfer"]["cylinder_odom_m"]
        ring = [[x+r, y, z], [x-r, y, z], [x, y+r, z]]
        surfaces = [self.at, [*site["transfer"]["staging_xy_m"], site["table_z_m"]]]
        patch = [[x+dx, y+dy, z] for x, y, z in surfaces
                 for dx, dy in ((.04, 0), (-.04, 0), (0, .04), (0, -.04))]
        self.points = np.array(patch+ring)

    def __call__(self, obs, color, support, payload, *, accept=None):
        pose = obs.state.base.odometry
        if payload and obs.state.grippers[payload["arm"]].contact == "CANDIDATE":
            self.at = xyz_world(bottle_pose(obs.state, payload)[0], pose)
        b = dict(color=self.color, center_xy_m=local(self.at[:2], pose).tolist(),
                 support_z_m=float(self.at[2]), radius_m=.03, height_m=.12, top_z_m=float(self.at[2]+.12))
        return Scene(obs.observation_id, self.points, b if accept is None or accept(b) else None)


def propose(request):
    req = json.loads(request.prompt)
    cmd = req["allowed"][0]
    a = dict(cmd=cmd)
    if cmd == "lift":
        a.update(height=req["height_m"])
    side = "left" if req["arm"] == "auto" else req["arm"]
    if cmd == "pose":
        arm = req["state"]["arms"][side]
        yaw, pitch, roll = arm["zyx_deg"]
        if req["step"] == "approach":
            yaw, pitch, roll = 0, 0 if req["horizontal"] else 25, 0
            rot = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
            xyz = (req["pinch_xyz_m"]-rot.apply([.09, 0, 0])).tolist()
        elif req["step"] == "trial_lift":
            xyz = arm["xyz_m"].copy()
            xyz[2] += .03
        else:
            xyz = req["goal_xyz_m"]
        a.update(arm=side, xyz=xyz, pitch=pitch, yaw=yaw, roll=roll, obstacles=[],
                 set_down=req.get("set_down", False))
    if cmd == "drive":
        a.update(kind=req["kind"], amount=req["signed_limit"])
    if cmd == "close":
        a.update(arm=side)
    if cmd == "open":
        a.update(arm=side, supported=True, rad=.8)
    if cmd == "confirm_grip":
        a.update(stable=True)
    return dict(request_id=req["request_id"], action=a)


def mock_transfer(*, destination=1., model=None, color="blue"):
    site = mock_site(destination)
    settings = yaml.safe_load((Path(__file__).parents[1]/"configs/experiment.yaml").read_text())
    return Transfer(site, settings, Tabletop(site, color), model if model is not None else MockProvider(repeat(propose)))


def build_controller(runtime, transfer, *, reader=None, **kwargs):
    """Supply sample readings only in the offline demo."""
    return assemble_controller(runtime, transfer, reader=reader if reader is not None else sample_reader(),
                               **kwargs)


def main():
    runtime, transfer = MockRobot(), mock_transfer()
    result = build_controller(runtime, transfer).run(TASK, initial_volume_ml=0)
    if not result.success:
        raise RuntimeError(result.error or result.pour.error)
    print(f"{runtime.phase} {result.ready.arm} {result.ready.bottle.color} "
          f"{result.pour.measured_ml} ml reset={result.reset.success} slot={transfer.plan.slot}")


if __name__ == "__main__":
    main()
