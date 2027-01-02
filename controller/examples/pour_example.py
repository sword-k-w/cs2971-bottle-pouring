"""Exercise two synthetic pours with an injected volume reader."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import sleep
from uuid import uuid4

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.examples.volume_example import DemoReader
from controller.interfaces import (
    PourController,
    PourExecutor,
    PourStopError,
    VolumeReader,
)
from controller.types import (
    MotionResult,
    PourReady,
    PourResult,
    PourState,
    Task,
    VolumeReading,
    volume_status,
)


class DemoExecutor:
    def __init__(self, ready: PourReady, robot: DemoSession) -> None:
        if ready.robot.mode != "mock":
            raise ValueError("DemoExecutor requires mock data")
        robot.check_control(ready, "pour")
        self.ready = ready
        self.robot = robot
        self.stopped = False

    def _feedback(self) -> PourState:
        self.robot.publish_observation(
            uuid4().hex, phase=self.robot.phase, handoff_id=self.ready.robot.handoff_id,
        )
        return self.robot.state

    def _move(self, angle_deg: float) -> MotionResult:
        if self.stopped:
            return MotionResult(False, error="stopped")
        try:
            self.robot.check_control(self.ready, "pour")
        except ValueError as exc:
            return MotionResult(False, error=str(exc))
        state = self.robot.state
        if not state.grip_verified or not state.base_stopped:
            return MotionResult(False, error="hold_changed")
        self.robot.state = PourState(angle_deg, upright=angle_deg == 0, grip_verified=True, base_stopped=True)
        return MotionResult(True, self._feedback())

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if (type(angle_deg) not in (int, float) or not isfinite(angle_deg) or angle_deg < 0
                or type(speed_deg_s) not in (int, float) or not isfinite(speed_deg_s) or speed_deg_s <= 0):
            return MotionResult(False, error="invalid_tilt")
        return self._move(angle_deg)

    def return_upright(self) -> MotionResult:
        return self._move(0.0)

    def get_state(self) -> PourState:
        if self.stopped:
            raise RuntimeError("executor_stopped")
        self.robot.check_control(self.ready, "pour", "paused")
        return self._feedback()

    def stop(self) -> None:
        self.stopped = True
        if (self.robot.phase in ("pour", "paused")
                and self.robot.session_id == self.ready.robot.session_id
                and self.robot.handoff_id == self.ready.robot.handoff_id):
            self.robot.stop()


def _stop_failed_pour(executor: PourExecutor, failure: PourResult) -> PourResult:
    try:
        executor.stop()
    except Exception as exc:
        raise PourStopError(failure, exc) from exc
    return failure


@dataclass
class DemoPour:
    """Fixed inputs demonstrate sequencing only. The demo starts with a known empty cylinder."""

    progress: Callable[[str], None] | None = None
    settle_s: float = 0.0

    def _read(self, reader: VolumeReader) -> VolumeReading:
        try:
            reading = reader.read()
        except (ConnectionError, TimeoutError) as exc:
            reading = VolumeReading("error", reason=type(exc).__name__)
        if self.progress:
            self.progress(f"reading status={reading.status} volume_ml={reading.volume_ml}")
        return reading

    def run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader
    ) -> PourResult:
        return self._run(task, ready, executor, reader, previous=None)

    def resume_from_hold(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader,
        previous: PourResult,
    ) -> PourResult:
        if previous.issue != "reading_unavailable" or previous.target_ml != task.target_ml:
            raise ValueError("invalid_resume")
        return self._run(task, ready, executor, reader, previous)

    def _run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader,
        previous: PourResult | None,
    ) -> PourResult:
        attempts = previous.attempts if previous else 0
        last_known = previous.last_known_ml if previous else None
        if (ready.robot.mode != "mock" or not isinstance(executor, (DemoExecutor, TrajectoryExecutor))
                or executor.ready != ready or ready.bottle.color != task.color):
            return PourResult(False, task.target_ml, None, attempts, "invalid_demo_handoff")

        # A resumed cycle already tilted and returned. Repeat only its measurement.
        angles = (10.0, 5.0)
        needs_read = previous is not None
        while needs_read or attempts < len(angles):
            state = executor.get_state()
            if (state.upright is not True or state.angle_deg != 0
                    or state.grip_verified is not True or state.base_stopped is not True):
                failure = PourResult(False, task.target_ml, None, attempts, "hold_changed")
                return _stop_failed_pour(executor, failure)
            if not needs_read:
                # Arbitrary mock values, never robot targets.
                angle = angles[attempts]
                attempts += 1
                tilt = executor.tilt_to(angle_deg=angle, speed_deg_s=1.0)
                if not tilt.success:
                    failure = PourResult(False, task.target_ml, None, attempts, tilt.error)
                    return _stop_failed_pour(executor, failure)
                back = executor.return_upright()
                if not back.success or back.state is None or back.state.upright is not True:
                    failure = PourResult(False, task.target_ml, None, attempts, back.error or "not_upright")
                    return _stop_failed_pour(executor, failure)
                if self.progress:
                    self.progress(f"upright attempt={attempts}")
                if self.settle_s:
                    sleep(self.settle_s)

            needs_read = False
            reading = self._read(reader)
            if reading.status == "unreadable":
                reading = self._read(reader)  # One retry, without another tilt.
            if reading.status in ("error", "unreadable"):
                return PourResult(False, task.target_ml, None, attempts, reading.reason or reading.status,
                                  issue="reading_unavailable", last_known_ml=last_known)
            if reading.status in ("above_range", "below_range"):
                return PourResult(False, task.target_ml, None, attempts, reading.status,
                                  issue="goal_unreached", last_known_ml=last_known)
            measured = reading.volume_ml
            if measured is None:
                raise ValueError("missing_volume")
            status = volume_status(task.target_ml, measured)
            if status == "reached":
                return PourResult(True, task.target_ml, measured, attempts)
            if status == "over":
                return PourResult(False, task.target_ml, measured, attempts, "overshoot",
                                  issue="goal_unreached")
            last_known = measured
        return PourResult(False, task.target_ml, last_known, attempts, "demo_limit",
                          issue="goal_unreached")


def main() -> None:
    task = Task("blue", 40.0)
    robot = DemoSession()
    grasp = DemoGrasp().run(task, robot)
    if grasp.ready is None:
        raise RuntimeError(grasp.error)
    robot.transfer(grasp.ready, "pour")
    reader = DemoReader([
        {"status": "ok", "volume_ml": 28.5},
        {"status": "unreadable", "reason": "occlusion"},
        {"status": "ok", "volume_ml": 40.0},
    ])
    controller: PourController = DemoPour()
    print(controller.run(task, grasp.ready, DemoExecutor(grasp.ready, robot), reader))


if __name__ == "__main__":
    main()
