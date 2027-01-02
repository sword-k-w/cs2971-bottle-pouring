"""Offline X1 preview using the same synthetic device and transfer fixtures as CI."""

from copy import deepcopy
from time import monotonic, sleep

from robot.supervision import SupervisionPolicy
from robot.tests.test_x1_runtime import FakeX1

from ..adapters.grasp import GraspAdapter
from ..adapters.live import build_live_controller
from ..live_runner import LiveConfig
from ..live_status import LiveOutput, ReportingReader
from ..records import result_record
from ..state_machine import TaskLog
from ..tests.test_live import (
    LiveGrasp,
    LiveHoldMonitor,
    LiveReset,
    fake_fk,
    fake_ik,
    upright_round,
)
from .module_fixtures import TASK, sample_reader


class PreviewX1(FakeX1):
    """Advance host timestamps while the terminal and supervision threads run."""

    def __init__(self, delay_s: float = 0) -> None:
        super().__init__(upright_round())
        self.command_hook.side_effect = lambda *_: sleep(delay_s)

    def read_state(self, timeout_s, devices=None):
        data = deepcopy(super().read_state(timeout_s, devices))
        now = monotonic()
        for entry in data.values():
            entry.update(start=now, received=now)
        return data


def preview(config: LiveConfig, output: LiveOutput, *, fast: bool) -> int:
    log = TaskLog(on_event=output.event)
    runtime, controller = build_live_controller(
        PreviewX1(0 if fast else 0.5), pinch_pose=fake_fk, ik=fake_ik,
        adapter_limits=config.adapter, supervision_limits=config.supervision,
        policy=SupervisionPolicy(measured_only=True), config=config.runtime,
        reader=ReportingReader(sample_reader(), output, TASK.target_ml),
        grasp_factory=lambda devices: GraspAdapter(LiveGrasp(devices)),
        hold_factory=LiveHoldMonitor, reset_factory=LiveReset,
        sleep_fn=lambda _: None, log=log,
    )
    with runtime, output.monitor(runtime, log, config.status_interval_s):
        result = controller.run(TASK, initial_volume_ml=0)
    output.sample(runtime, log)
    record = result_record(result, "mock", runtime.stop_result, mode="mock")
    record.pop("mode")
    output.emit("result", f"模拟完成={result.completed} 液量达标={result.goal_reached}", **record)
    return 0 if result.success else 1
