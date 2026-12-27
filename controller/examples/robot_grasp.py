"""Run an isolated model-assisted mock grasp and validate the post-hold report."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from controller.adapters.grasp import GraspAdapter
from controller.adapters.stage import StageSession
from controller.examples.grasp_example import sample_hold_report
from controller.examples.module_fixtures import TASK
from controller.interfaces import GraspFailure, HoldReport, RobotSession
from controller.models import MockProvider, ModelProvider, model_session
from controller.models.mock import MockRequest
from controller.types import Color
from robot.interfaces import Robot
from robot.mock import MockRobot


def mock_selection(request: MockRequest) -> dict[str, str]:
    """Select the fixture arm and echo the actual request identifier."""
    return {"request_id": json.loads(request.prompt)["request_id"], "arm": "left"}


@dataclass
class ExampleGrasp:
    devices: Robot
    model: ModelProvider
    progress: Callable[[str], None] | None = None

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        if (robot.mode != "mock" or self.devices.mode != "mock" or robot.phase != "grasp"
                or robot.session_id != self.devices.session_id):
            return {"error": "invalid_mock_session"}
        before = self.devices.get_observation(required=("head_rgb", "head_depth"), timeout_s=1)
        ctx = self.devices.create_action_context(
            observation_id=before.observation_id, capture_seq=before.capture_seq, timeout_s=10,
        )
        request_id = f"select-{before.capture_seq}"
        request = {"request_id": request_id, "observation_id": before.observation_id, "color": color}
        with model_session(self.model) as sid:
            reply = self.model.request(sid, json.dumps(request), timeout_s=5)
        if reply not in ({"request_id": request_id, "arm": "left"}, {"request_id": request_id, "arm": "right"}):
            return {"error": "invalid_mock_selection"}
        grip = self.devices.gripper.close(reply["arm"], context=ctx)
        if grip.status != "SUCCEEDED" or grip.state is None or grip.state.contact != "CANDIDATE":
            return {"error": "mock_close_failed"}
        # The test fixture supplies trial verification and geometry, not the contact signal.
        hold = self.devices.get_observation(required=(), timeout_s=1)
        hold_request_id = uuid4().hex
        after = self.devices.get_observation(required=("head_rgb", "head_depth"), timeout_s=1)
        report = sample_hold_report(robot.session_id, color, hold_request_id,
                                    hold.observation_id, after.observation_id, reply["arm"])
        if self.progress:
            self.progress("grip_verified")
            self.progress("holding_at_cylinder")
        return report


def main() -> None:
    runtime = MockRobot()
    devices = runtime.grasp()
    model = MockProvider([mock_selection])
    # 公共示例使用合成测量。完整抓取与转运接入见 exp/staged/cycle.py。
    result = GraspAdapter(ExampleGrasp(devices, model)).run(TASK, StageSession(devices))
    if result.ready is None:
        raise RuntimeError(result.error)
    ready = result.ready
    runtime.handoff(arm=ready.arm, handoff_id=ready.robot.handoff_id, observation_id=ready.robot.observation_id)
    print("grasp", ready.bottle.color, ready.arm, "handoff accepted", runtime.phase)


if __name__ == "__main__":
    main()
