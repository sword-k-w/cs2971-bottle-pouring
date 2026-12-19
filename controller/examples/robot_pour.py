"""Run the production pouring policy on the public ArmRobot trajectory API."""

from controller.examples.module_fixtures import TASK, prepare_pour, sample_reader
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.integration import AdaptivePourConfig, AdaptivePourController


def main() -> None:
    runtime, devices, ready = prepare_pour()
    executor = ArmRobotPourExecutor(devices, ready)
    policy = AdaptivePourController(
        AdaptivePourConfig(settle_s=0.0), progress=print
    )
    result = policy.run(TASK, ready, executor, sample_reader())
    if not result.success or not executor.get_state().upright:
        raise RuntimeError(result.error or "not_upright")
    runtime.reset()
    print("pour", result, runtime.phase)


if __name__ == "__main__":
    main()
