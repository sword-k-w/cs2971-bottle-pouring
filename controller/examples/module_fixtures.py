"""Reproducible offline inputs. Each factory starts a fresh isolated robot session."""

from dataclasses import dataclass
from uuid import uuid4

from robot.fixtures import sample_feedback
from robot.interfaces import ArmRobot, Robot
from robot.mock import MockRobot
from robot.types import ActionContext, Arm

from controller.adapters.grasp import GraspAdapter
from controller.adapters.stage import StageSession
from controller.examples.grasp_example import sample_hold_report
from controller.examples.volume_example import DemoReader
from controller.interfaces import HoldReport, RobotSession
from controller.types import Color, PourReady, Task

TASK = Task("blue", 40.0)


def sample_reader() -> DemoReader:
    """Two pours, including one occluded read after the second pour."""
    return DemoReader([
        {"status": "ok", "volume_ml": 28.5},
        {"status": "unreadable", "reason": "occlusion"},
        {"status": "ok", "volume_ml": 40.0},
    ])


def action(robot: ArmRobot) -> ActionContext:
    obs = robot.get_observation(required=(), timeout_s=1)
    return robot.create_action_context(observation_id=obs.observation_id,
                                       capture_seq=obs.capture_seq, timeout_s=30)


@dataclass
class HeldBottle:
    """Fixed post-grasp fixture. No planner, model or physical grasp is required."""

    devices: Robot
    arm: Arm = "left"

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport:
        before = self.devices.get_observation(required=(), timeout_s=1)
        after = self.devices.get_observation(required=("head_rgb", "head_depth"), timeout_s=1)
        if (robot.mode != "mock" or robot.session_id != after.session_id
                or after.state.grippers[self.arm].contact != "CANDIDATE"):
            raise ValueError("missing_mock_hold")
        return sample_hold_report(after.session_id, color, uuid4().hex,
                                  before.observation_id, after.observation_id, self.arm)


def prepare_pour(task: Task = TASK) -> tuple[MockRobot, ArmRobot, PourReady]:
    """Start beside the cylinder without importing a teammate's grasp implementation."""
    runtime = MockRobot(sample_feedback(uuid4().hex, holding="left"))
    grasp = runtime.grasp()
    result = GraspAdapter(HeldBottle(grasp)).run(task, StageSession(grasp))
    if result.ready is None:
        raise ValueError(result.error)
    ready = result.ready
    pour = runtime.handoff(arm=ready.arm, handoff_id=ready.robot.handoff_id,
                           observation_id=ready.robot.observation_id)
    return runtime, pour, ready


def prepare_reset() -> tuple[MockRobot, Robot, PourReady]:
    """Seed an upright handoff and a newer frame without executing a pour."""
    runtime, pour, ready = prepare_pour()
    pour.get_observation(required=(), timeout_s=1)
    return runtime, runtime.reset(), ready
