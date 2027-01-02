"""Assemble the shared X1 visual route. A site supplies only its pour policy."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from http.client import HTTPException
from importlib import import_module
from time import sleep
from typing import TYPE_CHECKING

from grab_and_move.console_feedback import CarryMonitor
from pouring.controller import PourProfile
from pouring.flow_alignment import (
    FlowAlignmentConfig,
    FlowAlignmentError,
    FlowHttpClient,
    read_probe,
)
from pouring.integration import AdaptivePourConfig, VolumeAngleSearchConfig
from pouring.source_level import FixedStartAnglePlanner
from pouring.spill import SpillMonitor
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

from .adapters.approach import ApproachPour, J6Setup, volume_pour
from .adapters.round_trip import Progress, RoundTrip
from .adapters.vision import J6Reference, PausedHold, Vision
from .interfaces import PourExecutor
from .live_runner import LiveBindings, LiveConfig
from .types import Color, PourReady, Scenario, Task

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult
    from .drive_resume import DriveResume


@dataclass(frozen=True)
class Pulses:
    """Create one of these per task in the trusted site's build_pulses(task)."""

    bind: Callable[[ArmRobot, PourReady, ApproachResult, J6Controller], PourExecutor]
    planner: FixedStartAnglePlanner
    probe: PourProfile
    search: VolumeAngleSearchConfig
    verified_warnings: frozenset[str] = frozenset()
    policy: AdaptivePourConfig | None = None
    relative_j6: bool = False

    def make_pour(self, settings: AdaptivePourConfig, report: Progress, *, setup: J6Setup) -> ApproachPour:
        if self.policy is not None:
            # Site settings can shorten the task budget or change settling time.
            # Angles, retry behaviour and profile selection belong to the pourer.
            settings = replace(self.policy, settle_s=settings.settle_s,
                               max_attempts=min(self.policy.max_attempts, settings.max_attempts))
        return volume_pour(settings, report, prepare=setup, planner=self.planner,
                           probe=self.probe, search=self.search)


def pinch_pose(side, joints, lift_m):
    from exp.grasp.x1_real_kinematics import pinch_pose as forward

    position, rotation = forward(side, joints, lift_m)
    return tuple(position.tolist()), tuple(rotation.as_quat().tolist())


def _no_cartesian_trajectory(side, pose, seed):
    # Visual moves use the console's guarded IK. Pour pulses use J6.
    raise ValueError("unsupported_cartesian_trajectory")


def check_preparation(vision: Vision, color: Color, progress: Progress) -> str:
    """Reject a nominal incompatibility before acquisition. Always verify the actual hold separately."""
    from grab_and_move.pivot import J6_POUR_TILT_DEG

    calibration, angle = vision.check(color)
    progress(f"prepared_pose calibration={calibration} reference_tilt_deg={angle:.2f}")
    if not 0 <= angle < J6_POUR_TILT_DEG:
        raise ValueError(f"准备位参考倾角 {angle:.2f}°，须低于预计出液角 {J6_POUR_TILT_DEG:g}°")
    return calibration


def build_visual_bindings(config: LiveConfig, task: Task, progress: Progress,
                          build_pulses: Callable[[Task], Pulses], *,
                          capture: Callable[[], bytes] | None = None,
                          scenario: Scenario = "experiment", expected_position: str | None = None,
                          manual_pour: bool = False,
                          resume: DriveResume | None = None,
                          route_log: Callable[[dict], None] | None = None) -> LiveBindings:
    model = os.environ.get("OPENAI_MODEL", "").strip()
    if not model or not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Missing OPENAI_MODEL or OPENAI_API_KEY")
    plan = None
    verified = frozenset(config.verified_warnings)
    if manual_pour:
        progress("手动倾倒，粗调后释放控制权，不请求手机液量读数")
    else:
        plan = build_pulses(task)
        if (not isinstance(plan, Pulses) or not callable(plan.bind)
                or not isinstance(plan.planner, FixedStartAnglePlanner)
                or not isinstance(plan.probe, PourProfile) or not isinstance(plan.search, VolumeAngleSearchConfig)):
            raise TypeError("Expected build_pulses(task) to return Pulses with a callable bind")
        if not plan.verified_warnings <= set(config.adapter.benign_component_faults):
            raise ValueError("unverified_component_warnings")
        # Adapter exceptions alone never authorize a visual motion.
        verified = plan.verified_warnings.union(config.verified_warnings)
    carry = CarryMonitor(None, progress)
    if resume:
        carry.resume(resume.held.arm, seen_contact=resume.seen_contact)
    vision = Vision(None, model, verified_warnings=verified, confirmation_free=scenario == "test",
                    carry=carry, expected_position=expected_position, progress=progress,
                    max_j6_delta_deg=plan.planner.max_angle_deg if plan and plan.relative_j6 else None)
    progress(f"scenario={scenario} 抓放确认模式={'free' if vision.confirmation_free else 'automatic'}")
    if plan and plan.policy is not None:
        budget = min(plan.policy.max_attempts, config.max_attempts)
        progress(f"volume_policy start_deg={plan.probe.angle_deg:g} max_deg={plan.planner.max_angle_deg:g} "
                 f"probe_attempts={min(plan.search.max_attempts, budget)} "
                 f"max_attempts={budget} settle_s={config.settle_s:g}")
    if expected_position is not None:
        progress(f"指定原瓶位 {expected_position}")
    calibration = check_preparation(vision, task.color, progress)
    if config.runtime.calibration_id != calibration:
        raise ValueError(f"calibration_id mismatch, expected {calibration}")
    client_factory = import_module("openai").OpenAI

    def with_client(method, *, timeout=35.):
        def run(devices, arg, **kwargs):
            with client_factory(timeout=timeout, max_retries=0) as client:
                return method(replace(vision, client=client), devices, arg, **kwargs)
        return run

    from .adapters.live_trip import VisualTravel

    travel = VisualTravel(config.server, config.console_port, vision, carry, progress, route_log, resume)
    align = with_client(Vision.align_and_observe, timeout=40.)

    def align_for_handoff(devices, held):
        progress("approach")
        return align(devices, held)

    trip = RoundTrip(with_client(Vision.pick), align_for_handoff,
                     with_client(Vision.place), progress, transport=travel, before_pick=travel.before_pick,
                     resume_held=resume.bind if resume and resume.route == "to_tray_2" else None)
    confirm = None
    if config.flow_url is not None:
        flow = FlowHttpClient(config.flow_url, timeout_s=config.read_timeout_s)
        confirm = partial(_confirm_no_flow, flow)
    progress("停流复核=" + ("相机" if confirm else "未启用"))

    if resume and resume.route == "return_home":
        def finish_return(devices):
            held = resume.bind(devices.session_id)
            trip.transport(devices, held, "return_home", progress)
            progress(f"place position={held.initial_detection.position}")
            trip.place(devices, held)
    else:
        finish_return = None

    if plan is None:
        transfer = trip.transfer()
        return LiveBindings(pinch_pose, _no_cartesian_trajectory, transfer.grasp_factory, PausedHold,
                            transfer.reset_factory, confirm_no_flow=confirm, check_load=carry.supervise,
                            resume_return=finish_return)

    setup = J6Setup(with_client(Vision.approach, timeout=40.), plan.bind, verified, carry=carry)

    reference = J6Reference()

    def make_pour(settings: AdaptivePourConfig, report: Progress) -> ApproachPour:
        pour = replace(plan.make_pour(settings, report, setup=setup), reference=reference)
        if capture and plan.relative_j6:
            def adjust(cycle, spill):
                cycle.correct_spill(spill)

            def approach(cycle):
                # A read interruption can require a fresh alignment before the next pulse.
                cycle.bind()
                return reference.approach

            pour.policy.spill = SpillMonitor.phone(capture, model, adjust, report, approach)
        return pour

    hooks = LiveBindings.round_trip(pinch_pose=pinch_pose, ik=_no_cartesian_trajectory,
                                    trip=trip, hold_factory=partial(PausedHold, reference=reference),
                                    pour_factory=make_pour, confirm_no_flow=confirm, check_load=carry.supervise)
    return replace(hooks, resume_return=finish_return)


def _confirm_no_flow(flow: FlowHttpClient) -> bool:
    """Read one fresh window. Never retry the pulse or use a cached stream."""
    limits = FlowAlignmentConfig()
    try:
        flow.reset()
        sleep(limits.settle_s)
        reading = read_probe(flow, limits)
    except FlowAlignmentError as exc:
        reason = "flow_service_unavailable" if isinstance(exc.__cause__, OSError) else "flow_reading_unreliable"
        raise ValueError(f"{reason} {exc}") from exc
    except (OSError, HTTPException) as exc:
        raise ValueError(f"flow_service_unavailable {exc}") from exc
    if reading.outcome == "flow":
        raise ValueError("flow_detected")
    return reading.outcome == "no_flow"


if __name__ == "__main__":
    # No site imports, credentials, camera reads or network calls.
    try:
        check_preparation(Vision(None, "offline"), "blue", print)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("参考姿态检查通过，现场仍需复核实际持瓶反馈。")
