"""Site hook for the visual round trip in controller PR #58."""

from __future__ import annotations

from typing import TYPE_CHECKING

from controller.types import PourReady, Task
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

from .controller import PourProfile
from .integration import VolumeAngleSearchConfig
from .j6_executor import J6PourExecutor
from .source_level import FixedStartAnglePlanner

if TYPE_CHECKING:
    from controller.x1_site import Pulses
    from grab_and_move.pivot_control import ApproachResult


def bind_pulses(devices: ArmRobot, ready: PourReady, result: ApproachResult,
                wrist: J6Controller) -> J6PourExecutor:
    return J6PourExecutor(devices, ready, result, wrist)


def build_pulses(task: Task) -> Pulses:
    """Each task owns its search history. Keep the controller's 35 degree ceiling."""
    from controller.x1_site import Pulses

    planner = FixedStartAnglePlanner(start_deg=28., step_deg=1., max_angle_deg=35.)
    return Pulses(
        bind=bind_pulses,
        planner=planner,
        probe=PourProfile(planner.search_base_deg, 0.2, 3.0),
        search=VolumeAngleSearchConfig(max_attempts=8, empty_baseline_zero=False),
    )
