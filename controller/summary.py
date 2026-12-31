"""Summarize task logs offline. No SDK, site module or camera connection."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any, get_args

from .diagnostics import ROUTES, failed_step, failure_text, route_evidence, stop_request
from .types import Mode, Scenario, Task

Record = dict[str, Any]


@dataclass(frozen=True)
class Summary:
    run_id: str
    mode: str
    scenario: str
    started_utc: str
    elapsed_s: float | None
    color: str
    target_ml: float
    measured_ml: float | None
    relative_error_pct: float | None
    judge_ml: float | None
    judge_error_pct: float | None
    attempts: int | None
    pauses: int | None
    success: bool | None
    completed: bool | None
    goal_reached: bool | None
    failed_at: str | None
    reason: str | None
    stop_reason: str | None
    stop_confirmed: bool | None
    stop_error: str | None
    runtime_error: str | None
    failed_step: str | None
    route_stopped: bool | None
    route_released: bool | None
    stop_request: str | None


def _boundaries(paths: Iterable[Path]) -> dict[str, dict[str, Record]]:
    # Keep task boundaries and compact route checks, never the sample history.
    runs: dict[str, dict[str, Record]] = {}
    for path in paths:
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    print(f"{path}:{number} 跳过损坏的 JSON 行", file=sys.stderr)
                    continue
                if not isinstance(row, dict):
                    print(f"{path}:{number} 跳过非对象记录", file=sys.stderr)
                    continue
                kind = row.get("kind")
                run_id = row.get("run_id")
                if (kind == "route_feedback" and isinstance(run_id, str)
                        and row.get("route") in ROUTES):
                    pair = runs.setdefault(run_id, {})
                    route = row["route"]
                    checks = route_evidence(row)
                    if route in pair and pair[route] != checks:
                        raise ValueError(f"{path}:{number} 运行 {run_id} 的 {route} 停稳或释放记录冲突")
                    pair[route] = checks
                    continue
                if kind is None and row.get("mode") == "mock" and "task" in row:
                    # controller.run --mode mock saves a single TaskResult per session.
                    kind, run_id = "result", row.get("session_id")
                if kind not in ("start", "result") or "task" not in row:
                    continue  # watch, lease and single-device actions are not tasks.
                if not isinstance(run_id, str) or not run_id.strip():
                    raise ValueError(f"{path}:{number} 缺少运行编号")
                pair = runs.setdefault(run_id, {})
                if kind in pair and pair[kind] != row:
                    raise ValueError(f"{path}:{number} 运行 {run_id} 的 {kind} 记录冲突")
                pair[kind] = row
    return {key: pair for key, pair in runs.items() if "start" in pair or "result" in pair}


def _judges(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"run_id", "judge_ml"}.issubset(reader.fieldnames or []):
            raise ValueError("裁判 CSV 需要 run_id 和 judge_ml 两列")
        for row in reader:
            raw = (row["judge_ml"] or "").strip()
            if not raw:
                continue
            key = (row["run_id"] or "").strip()
            value = float(raw)
            if not key or key in values or not isfinite(value) or value < 0:
                raise ValueError(f"{path}:{reader.line_num} 裁判记录重复或无效")
            values[key] = value
    return values


def _time(value: str | None) -> datetime | None:
    if not value:
        return None
    # Python 3.10 does not recognize the ISO 8601 UTC suffix.
    stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if stamp.tzinfo is None:
        raise ValueError("时间戳缺少时区")
    return stamp.astimezone(timezone.utc)  # noqa: UP017 - Python 3.10


def _summary(run_id: str, pair: dict[str, Record], judge: float | None) -> Summary:
    start = pair.get("start", {})
    result = pair.get("result", {})
    meta = start or result
    mode, scenario = meta["mode"], meta["scenario"]
    if mode not in get_args(Mode) or scenario not in get_args(Scenario):
        raise ValueError("未知运行模式或场景")
    if judge is not None and mode != "live":
        raise ValueError("模拟任务不能关联裁判读数")
    if start and result and any(start[k] != result[k] for k in ("task", "mode", "scenario")):
        raise ValueError("开始与结束记录不一致")
    task = Task(**meta["task"])
    events = result.get("events") or []
    begin = _time(start.get("timestamp") or (events[0].get("timestamp") if events else None))
    end = _time(result.get("timestamp") or (events[-1].get("timestamp") if events else None))
    elapsed = (end - begin).total_seconds() if begin and end else None
    if elapsed is not None and elapsed < 0:
        raise ValueError("结束时间早于开始时间")
    if result and any(type(result.get(k)) is not bool for k in ("success", "completed", "goal_reached")):
        raise ValueError("任务结果缺少有效的状态字段")
    pour, stop = result.get("pour") or {}, result.get("stop") or {}
    step = result.get("failed_step")
    if "failed_step" not in result:
        step = failed_step(result.get("failed_at"), events)
    route = pair.get(step, {}) if step in ROUTES else {}
    # Never substitute an intermediate reading when the final reading is unknown.
    measured = pour.get("measured_ml")
    if measured is not None and (type(measured) not in (float, int) or not isfinite(measured) or measured < 0):
        raise ValueError("无效的最终读数")

    def error_pct(ml: float | None) -> float | None:
        return None if ml is None else abs(ml - task.target_ml) / task.target_ml * 100

    return Summary(
        run_id=run_id, mode=mode, scenario=scenario, color=task.color, target_ml=task.target_ml,
        started_utc=begin.isoformat() if begin else "", elapsed_s=elapsed,
        measured_ml=measured, relative_error_pct=error_pct(measured),
        judge_ml=judge, judge_error_pct=error_pct(judge), attempts=pour.get("attempts"),
        pauses=sum(e["state"] == "PAUSED" and not e.get("progress") for e in events) if events else None,
        success=result.get("success"), completed=result.get("completed"), goal_reached=result.get("goal_reached"),
        failed_at=result.get("failed_at"), reason=result.get("error") or pour.get("error"),
        stop_reason=stop.get("reason"), stop_confirmed=stop.get("confirmed"),
        stop_error=result.get("stop_error"), runtime_error=result.get("runtime_error"),
        failed_step=step, stop_request=stop.get("request_status") or stop_request(stop),
        route_stopped=result.get("route_stopped", route.get("route_stopped")),
        route_released=result.get("route_released", route.get("route_released")),
    )


def summarize(paths: Iterable[Path], judge_csv: Path | None = None) -> list[Summary]:
    judges = _judges(judge_csv) if judge_csv else {}
    rows = []
    for run_id, pair in _boundaries(paths).items():
        try:
            rows.append(_summary(run_id, pair, judges.pop(run_id, None)))
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            raise ValueError(f"运行 {run_id} 记录无效，{exc}") from exc
    if judges:
        raise ValueError(f"裁判读数没有对应任务，{', '.join(judges)}")
    return sorted(rows, key=lambda r: (r.started_utc, r.run_id))


def _show(value: float | None, unit: str = "") -> str:
    return "—" if value is None else f"{value:.2f}{unit}"


def _report(rows: list[Summary]) -> None:
    groups: dict[tuple[str, str], list[Summary]] = defaultdict(list)
    for row in rows:
        groups[row.mode, row.scenario].append(row)
    for (mode, scenario), group in groups.items():
        label = "真机" if mode == "live" else "模拟"
        scene = "正式测试" if scenario == "test" else "实验"
        finished = [r for r in group if r.success is not None]
        errors = [r.relative_error_pct for r in group if r.relative_error_pct is not None]
        times = [r.elapsed_s for r in group if r.elapsed_s is not None]
        print(f"[{label} · {scene}] 共 {len(group)} 轮，缺结果 {len(group) - len(finished)} 轮")
        if finished:
            print(f"  程序成功 {sum(r.success is True for r in finished)}/{len(finished)}，"
                  f"完成归位 {sum(r.completed is True for r in finished)} 轮，"
                  f"液量达标 {sum(r.goal_reached is True for r in finished)} 轮，"
                  f"平均耗时 {_show(mean(times) if times else None, 's')}，"
                  f"平均相对误差 {_show(mean(errors) if errors else None, '%')}（程序读数 {len(errors)} 轮）")
        for r in group:
            if r.success is None:
                status = "缺结果"
            elif r.success:
                status = "成功"
            else:
                status = ("已归位" if r.completed else "未完成归位") + (
                    " · 达标" if r.goal_reached else " · 未达标或未知")
            print(f"  {r.run_id}  {r.color} {r.target_ml:g} mL  {status}  {_show(r.elapsed_s, 's')}  "
                  f"倾倒 {r.attempts if r.attempts is not None else '—'} 次  "
                  f"程序 {_show(r.measured_ml, ' mL')}  误差 {_show(r.relative_error_pct, '%')}")
            if r.judge_ml is not None:
                print(f"    裁判 {_show(r.judge_ml, ' mL')}  误差 {_show(r.judge_error_pct, '%')}")
            details = [r.failed_at, r.reason, r.stop_reason, r.stop_error, r.runtime_error]
            details.append(failure_text(r.failed_step, r.route_stopped, r.route_released,
                                        r.stop_request, r.stop_confirmed))
            if any(details):
                print("    " + " | ".join(dict.fromkeys(str(d) for d in details if d)))


def _export(path: Path, rows: list[Summary]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(Summary)])
        writer.writeheader()
        for row in rows:
            data = asdict(row)
            # Keep free-form device errors as text in spreadsheet applications.
            for key, value in data.items():
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    data[key] = "'" + value
            writer.writerow(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线汇总取瓶量液任务，按模式和场景分别统计")
    parser.add_argument("logs", nargs="*", type=Path, default=[Path("logs/live.jsonl")],
                        help="任务 JSONL，可指定多个文件，默认 logs/live.jsonl")
    parser.add_argument("--csv", type=Path, help="导出每轮记录到新 CSV 文件")
    parser.add_argument("--judge-csv", type=Path, help="按 run_id 补充裁判读数 judge_ml")
    args = parser.parse_args(argv)
    try:
        rows = summarize(args.logs, args.judge_csv)
        if not rows:
            print("未找到任务记录。设备调试不计入任务。", file=sys.stderr)
            return 1
        if args.csv:
            _export(args.csv, rows)
        _report(rows)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"汇总失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
