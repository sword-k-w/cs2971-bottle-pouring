"""Run an isolated reset at the fixed mock placement pose."""

from dataclasses import dataclass

from robot.interfaces import Robot

from controller.adapters.stage import StageSession
from controller.examples.module_fixtures import prepare_reset
from controller.interfaces import RobotSession
from controller.types import PourReady, ResetResult
from controller.validation import validate_binding


@dataclass
class ExampleReset:
    devices: Robot
    ready: PourReady

    def run(self, robot: RobotSession) -> ResetResult:
        validate_binding(robot, self.ready, "reset")
        validate_binding(StageSession(self.devices), self.ready, "reset")
        obs = self.devices.get_observation(required=("head_rgb",), timeout_s=1)
        state = obs.state
        arm = self.ready.arm
        pose = state.arms[arm].tcp_pose
        # Synthetic fixture only. The placement surface is assumed at this exact pose.
        if (arm != "left" or pose.position_m != (0.5, 0.1, 0.92)
                or pose.quaternion_xyzw != (0, 0, 0, 1)
                or state.grippers[arm].contact != "CANDIDATE"
                or state.base.is_moving is not False or state.base.is_navigating is not False):
            return ResetResult(False, "unexpected_mock_pose")
        ctx = self.devices.create_action_context(observation_id=obs.observation_id,
                                                capture_seq=obs.capture_seq, timeout_s=5)
        opened = self.devices.gripper.open(arm, 0.8, context=ctx)
        if opened.status != "SUCCEEDED" or opened.state is None or opened.state.contact != "NONE":
            return ResetResult(False, "mock_release_failed")
        return ResetResult(True)


def main() -> None:
    runtime, devices, ready = prepare_reset()
    # TODO(李文桢) 在归位模块的联调入口替换 ExampleReset。固定放置点和开爪动作仅用于离线样例。
    result = ExampleReset(devices, ready).run(StageSession(devices))
    if not result.success:
        raise RuntimeError(result.error)
    runtime.finish()
    print("reset", result, runtime.phase)


if __name__ == "__main__":
    main()
