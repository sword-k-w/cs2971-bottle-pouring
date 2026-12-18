"""Run the existing offline policy with a scoped trajectory executor and scripted readings."""

from controller.examples.module_fixtures import TASK, prepare_pour, sample_reader
from controller.examples.trajectory_executor import TrajectoryExecutor
from pouring.integration import AdaptivePourConfig, AdaptivePourController


def main() -> None:
    runtime, devices, ready = prepare_pour()
    # Offline integration keeps the shared trajectory executor while exercising
    # the real pouring policy and result contract.
    executor = TrajectoryExecutor(devices, ready)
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
