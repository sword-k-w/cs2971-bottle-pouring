"""Run the existing offline policy with a scoped trajectory executor and scripted readings."""

from controller.examples.module_fixtures import TASK, prepare_pour, sample_reader
from controller.examples.pour_example import DemoPour
from controller.examples.trajectory_executor import TrajectoryExecutor


def main() -> None:
    runtime, devices, ready = prepare_pour()
    # TODO(张恩同) 在倾倒模块的联调入口成对替换 TrajectoryExecutor 和 DemoPour。
    # 保留 prepare_pour() 和 sample_reader()。如需模型建议，在策略构造时注入 ModelProvider。
    executor = TrajectoryExecutor(devices, ready)
    result = DemoPour(progress=print).run(TASK, ready, executor, sample_reader())
    if not result.success or not executor.get_state().upright:
        raise RuntimeError(result.error or "not_upright")
    runtime.reset()
    print("pour", result, runtime.phase)


if __name__ == "__main__":
    main()
