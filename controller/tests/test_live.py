"""Live task assembly over a fake X1 connection. No SDK, hardware or sockets.

The grasp, hold and reset fixtures are structural stubs: they exercise the
controller machinery through the public interfaces without implementing any
teammate business logic. The real live modules plug into the same factories.
"""

import unittest
from dataclasses import dataclass
from math import atan2, cos, degrees, sin
from uuid import uuid4

from controller.adapters.grasp import GraspAdapter
from controller.adapters.live import build_live_controller
from controller.examples.grasp_example import sample_hold_report
from controller.examples.module_fixtures import TASK, sample_reader
from controller.interfaces import GraspFailure, HoldReport, RobotSession
from controller.types import Color, PourReady, PourState, ResetResult
from robot.errors import StopUnconfirmed
from robot.interfaces import Robot, RobotView
from robot.supervision import SupervisionLimits, SupervisionPolicy
from robot.tests.test_x1_offline import joints_msg, make_round
from robot.tests.test_x1_runtime import FakeX1
from robot.x1_offline import (
    REFERENCE_GRIPPER_RANGE,
    REFERENCE_JOINT_LOWER,
    REFERENCE_JOINT_UPPER,
    AdapterLimits,
)
from robot.x1_runtime import X1RuntimeConfig

LIVE_LIMITS = AdapterLimits(
    sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
    benign_component_faults=("body", "left_gripper", "right_gripper"),
    accepted_missing_health=("lift",),
)
LIMITS = SupervisionLimits(
    heartbeat_s=.01, lease_timeout_s=2, sample_s=.01, feedback_timeout_s=3,
    stop_timeout_s=.3, io_timeout_s=.5,
)
POLICY = SupervisionPolicy(measured_only=True)
CONFIG = X1RuntimeConfig(calibration_id="site-v1", arrival_tolerance_rad=0.01,
                         closed_opening_rad=0.2)
# Upright at the start: J5 (the fake tilt axis) must be zero.
UPRIGHT_LEFT = (0.01, 0.02, -0.005, 0.03, 0.0, 0.05)


def upright_round():
    positions = joints_msg()["position"]
    positions[1:7] = list(UPRIGHT_LEFT)
    round_data = make_round()
    round_data["joints"]["msg"] = joints_msg(positions=positions)
    return round_data


def fake_fk(side, q, lift_m):
    """Planar pour model: J5 drives rotation about the pinch X axis."""
    angle = q[4]
    return (0.5, 0.1 if side == "left" else -0.1, 0.92 + lift_m), \
        (sin(angle / 2), 0.0, 0.0, cos(angle / 2))


def fake_ik(side, pose, seed):
    x, w = pose.quaternion_xyzw[0], pose.quaternion_xyzw[3]
    return (seed[0], seed[1], seed[2], seed[3], 2 * atan2(x, w), seed[5])


@dataclass
class LiveGrasp:
    """Structural live grasp: close, claim the hold, publish the synthetic report."""

    devices: Robot

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        if (robot.mode != "live" or robot.phase != "grasp"
                or robot.session_id != self.devices.session_id):
            return {"error": "invalid_live_session"}
        before = self.devices.get_observation(required=("head_rgb", "head_depth"), timeout_s=1)
        ctx = self.devices.create_action_context(
            observation_id=before.observation_id, capture_seq=before.capture_seq, timeout_s=10,
        )
        grip = self.devices.gripper.close("left", context=ctx)
        if grip.status != "SUCCEEDED" or grip.state is None or grip.state.contact == "NONE":
            return {"error": "live_close_failed"}
        hold = self.devices.get_observation(required=(), timeout_s=1)
        after = self.devices.get_observation(required=("head_rgb", "head_depth"), timeout_s=1)
        report = sample_hold_report(robot.session_id, color, uuid4().hex,
                                    hold.observation_id, after.observation_id)
        report["request"]["environment"] = "live"
        return report


@dataclass(frozen=True)
class LiveHoldMonitor:
    """Measured-only hold: unknown contact passes, measured loss blocks."""

    devices: RobotView
    ready: PourReady

    def get_state(self) -> PourState:
        state = self.devices.get_state(timeout_s=1)
        pose = state.arms[self.ready.arm].tcp_pose
        x, w = pose.quaternion_xyzw[0], pose.quaternion_xyzw[3]
        angle = degrees(2 * atan2(x, w))
        return PourState(angle, angle == 0.0,
                         state.grippers[self.ready.arm].contact != "NONE",
                         state.base.is_moving is not True
                         and state.base.is_navigating is not True)


@dataclass
class LiveReset:
    devices: Robot
    ready: PourReady

    def run(self, robot: RobotSession) -> ResetResult:
        if robot.phase != "reset" or robot.session_id != self.devices.session_id:
            return ResetResult(False, "invalid_live_session")
        obs = self.devices.get_observation(required=("head_rgb",), timeout_s=1)
        ctx = self.devices.create_action_context(observation_id=obs.observation_id,
                                                 capture_seq=obs.capture_seq, timeout_s=5)
        opened = self.devices.gripper.open(self.ready.arm, 0.8, context=ctx)
        if opened.status != "SUCCEEDED":
            return ResetResult(False, "release_failed")
        return ResetResult(True)


def build(connection, **overrides):
    kwargs = {
        "connection": connection, "pinch_pose": fake_fk, "ik": fake_ik,
        "adapter_limits": LIVE_LIMITS, "supervision_limits": LIMITS, "policy": POLICY,
        "config": CONFIG, "reader": sample_reader(), "sleep_fn": lambda _: None,
        "grasp_factory": lambda devices: GraspAdapter(LiveGrasp(devices)),
        "hold_factory": LiveHoldMonitor, "reset_factory": LiveReset,
        "clock": lambda: 101.0,
    }
    kwargs.update(overrides)
    return build_live_controller(**kwargs)


class LiveControllerTests(unittest.TestCase):
    def test_complete_task_on_fake_connection(self):
        connection = FakeX1(upright_round())
        runtime, controller = build(connection)
        with runtime:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.pour.measured_ml, 40)
        self.assertEqual(result.reset, ResetResult(True))
        self.assertEqual(
            [e.state.value for e in result.events if e.progress is None],
            ["IDLE", "INITIALIZING", "GRASPING", "VALIDATING", "POURING",
             "RETURNING", "COMPLETED"],
        )
        self.assertEqual(runtime.phase, "finished")
        self.assertGreater(sum(c.startswith("move_joint:") for c in connection.calls), 0)
        self.assertIn("set_gripper:left", connection.calls)

    def test_measured_hold_loss_stops_before_handoff(self):
        connection = FakeX1(upright_round())
        connection.round_data["start"]["msg"]["execution"] = {"is_holding_object": False}
        runtime, controller = build(connection)
        with self.assertRaises(StopUnconfirmed), runtime:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertFalse(result.success)
        self.assertEqual(result.error, "live_close_failed")
        self.assertEqual([e.state.value for e in result.events if e.progress is None][-1],
                         "ERROR")


if __name__ == "__main__":
    unittest.main()
