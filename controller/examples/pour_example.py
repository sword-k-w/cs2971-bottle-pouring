"""Exercise two synthetic pours. No physical model, SDK, network or real timing."""

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.volume_example import DemoReader
from controller.interfaces import PourController, PourExecutor, VolumeReader
from controller.types import MotionResult, PourReady, PourResult, PourState, Task


class DemoExecutor:
    def __init__(self, ready: PourReady) -> None:
        if ready.robot.mode != "mock":
            raise ValueError("DemoExecutor requires mock data")
        self.ready = ready
        self.state = PourState(0.0, upright=True, grip_verified=True, base_stopped=True)
        self.stopped = False

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if self.stopped:
            return MotionResult(False, error="stopped")
        self.state = PourState(angle_deg, upright=False, grip_verified=True, base_stopped=True)
        return MotionResult(True, self.state)

    def return_upright(self) -> MotionResult:
        if self.stopped:
            return MotionResult(False, error="stopped")
        self.state = PourState(0.0, upright=True, grip_verified=True, base_stopped=True)
        return MotionResult(True, self.state)

    def get_state(self) -> PourState:
        return self.state

    def stop(self) -> None:
        self.stopped = True


class DemoPour:
    """Fixed inputs demonstrate sequencing only. The demo starts with a known empty cylinder."""

    def run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader
    ) -> PourResult:
        if (ready.robot.mode != "mock" or not isinstance(executor, DemoExecutor)
                or executor.ready != ready or ready.bottle.color != task.color):
            return PourResult(False, task.target_ml, None, 0, "invalid_demo_handoff")
        state = executor.get_state()
        if not (state.upright and state.grip_verified and state.base_stopped):
            executor.stop()
            return PourResult(False, task.target_ml, None, 0, "hold_changed")

        # Arbitrary mock values, never robot targets. Settling takes zero simulated time.
        for attempt, angle in enumerate((10.0, 5.0), start=1):
            tilt = executor.tilt_to(angle_deg=angle, speed_deg_s=1.0)
            if not tilt.success:
                executor.stop()
                return PourResult(False, task.target_ml, None, attempt, tilt.error)
            back = executor.return_upright()
            if not back.success or back.state is None or not back.state.upright:
                executor.stop()
                return PourResult(False, task.target_ml, None, attempt, back.error or "not_upright")

            reading = reader.read()
            if reading.status == "unreadable":
                reading = reader.read()  # One retry, without another tilt.
            if reading.status != "ok" or reading.volume_ml is None:
                return PourResult(False, task.target_ml, None, attempt, reading.status)
            measured = reading.volume_ml
            if measured == task.target_ml:
                return PourResult(True, task.target_ml, measured, attempt)
            if measured > task.target_ml:
                return PourResult(False, task.target_ml, measured, attempt, "overshoot")
        return PourResult(False, task.target_ml, measured, attempt, "demo_limit")


def main() -> None:
    task = Task("blue", 40.0)
    grasp = DemoGrasp().run(task, DemoSession())
    if grasp.ready is None:
        raise RuntimeError(grasp.error)
    reader = DemoReader([
        {"status": "ok", "volume_ml": 28.5},
        {"status": "unreadable", "reason": "occlusion"},
        {"status": "ok", "volume_ml": 40.0},
    ])
    controller: PourController = DemoPour()
    print(controller.run(task, grasp.ready, DemoExecutor(grasp.ready), reader))


if __name__ == "__main__":
    main()
