"""Run the five-step volume policy on the shared visual handoff."""

from __future__ import annotations

from typing import TYPE_CHECKING

from controller.types import PourReady, Task
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

from .volume_policy import VolumePlan

if TYPE_CHECKING:
    from controller.x1_site import Pulses
    from grab_and_move.pivot_control import ApproachResult

    from .j6_executor import J6PourExecutor


def bind_pulses(devices: ArmRobot, ready: PourReady, result: ApproachResult,
                wrist: J6Controller) -> J6PourExecutor:
    from .j6_executor import J6PourExecutor

    return J6PourExecutor(devices, ready, result, wrist, relative_j6=True)


def build_pulses(task: Task) -> Pulses:
    """Share the launcher settings, with fresh planning history for every bottle."""
    from controller.x1_site import Pulses

    plan = VolumePlan.round_trip()
    return Pulses(bind_pulses, plan.planner, plan.probe, plan.search, policy=plan.config, relative_j6=True)
