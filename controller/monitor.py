"""Advisory idle alerts, independent of the synchronous module calls."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from threading import Event, Thread
from time import monotonic

from .state_machine import TaskLog, TaskState


@contextmanager
def monitor_progress(
    log: TaskLog, notify: Callable[[str], None], *, warn_s: float = 30, check_s: float = 60,
) -> Iterator[None]:
    if not 0 < warn_s < check_s or not isfinite(check_s):
        raise ValueError("Expected finite thresholds with 0 < warn_s < check_s")
    done = Event()

    def watch() -> None:
        last_notice = None
        while not done.wait(max(0.01, min(warn_s / 2, 0.25))):
            if log.state in (TaskState.IDLE, TaskState.PAUSED, TaskState.COMPLETED,
                             TaskState.ERROR, TaskState.ABORTED):
                continue
            start = log.last_progress_at
            idle = monotonic() - start
            if idle < warn_s:
                continue
            level = "请人工检查" if idle >= check_s else "请留意"
            if last_notice != (start, level):
                event = log.events[-1]
                if log.last_progress_at != start:
                    continue  # Progress arrived while checking the deadline.
                last_notice = (start, level)
                step = f"最近步骤为 {event.progress}" if event.progress else "本阶段尚未上报步骤"
                notify(f"[进度提醒] {event.state.value} 已有 {idle:.1f} 秒未收到新的步骤报告，{level}。{step}")

    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
