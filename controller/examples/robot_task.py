"""Run the full noninteractive task on a single staged mock robot."""

from controller.adapters.mock import build_adaptive_controller
from controller.examples.module_fixtures import TASK, sample_reader
from controller.state_machine import TaskEvent, TaskLog


def _show(event: TaskEvent) -> None:
    print(f"{event.state.value} {event.progress}" if event.progress else event.state.value)


def main() -> None:
    controller = build_adaptive_controller(reader=sample_reader(), log=TaskLog(on_event=_show))
    result = controller.run(TASK, initial_volume_ml=0)
    if not result.success:
        raise RuntimeError(result.error or (result.pour and result.pour.error) or "task_failed")
    print(f"completed={result.completed} goal_reached={result.goal_reached}")


if __name__ == "__main__":
    main()
