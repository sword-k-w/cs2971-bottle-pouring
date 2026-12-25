"""五阶段地图跟踪离线仿真。没有真机入口或网络调用。"""

import argparse
import csv
from dataclasses import dataclass
from math import cos, degrees, radians, sin
from pathlib import Path
from random import Random

from grab_and_move.route_execution import END_POSITION_TOL_M
from grab_and_move.routes import BaseGoal, ROUTES, angle, load_standard_route
from grab_and_move.tracking import (ControlOutput, DRIVE_TOL_RAD,
                                    ROTATION_TOL_RAD, pose_error, track_drive, track_rotation)


@dataclass(frozen=True)
class Scenario:
    name: str
    dx: float = 0.
    dy: float = 0.
    yaw_deg: float = 0.
    v_gain: float = 1.
    w_gain: float = 1.
    noise: float = 0.   # 每个轴的测量标准差，米
    delay: int = 0     # 指令延迟，控制周期数


CASES = (
    Scenario("标称"),
    Scenario("起点偏移", .016, -.012, 6.),
    Scenario("组合扰动", -.012, .016, -5., .92, 1.06, .0015, 1),
)
DT = .1
SHIFT_CASE = Scenario("转向偏移")


def advance(pose, v, w):
    """常速度一个周期的差速运动学，积分不使用跟踪器的路径计算。"""
    da = w*DT
    ds = v*DT if w == 0 else 2*v*sin(da/2)/w
    return BaseGoal(pose.x_m+ds*cos(pose.yaw_rad+da/2),
                    pose.y_m+ds*sin(pose.yaw_rad+da/2), angle(pose.yaw_rad+da))


def simulate(route, case, *, start=None, seed=42, turn_shifts=None):
    rng = Random(seed)
    p = start or BaseGoal(route.start.x_m+case.dx, route.start.y_m+case.dy,
                          angle(route.start.yaw_rad+radians(case.yaw_deg)))
    trace = []
    pending = [ControlOutput(0., 0., False)] * case.delay
    for i, stage in enumerate(route.stages, 1):
        progress = 0.
        stopped = 0
        for _ in range(600):
            sensed = BaseGoal(p.x_m+rng.gauss(0, case.noise), p.y_m+rng.gauss(0, case.noise),
                              angle(p.yaw_rad+rng.gauss(0, case.noise*2)))
            if stage.kind == "ROTATE":
                cmd = track_rotation(sensed, stage.goal)
            else:
                cmd, progress = track_drive(sensed, stage, progress)
            pending.append(cmd)
            applied = pending.pop(0)
            v, w = applied.v*case.v_gain, applied.w*case.w_gain
            p = advance(p, v, w)
            if turn_shifts and stage.kind == "ROTATE":
                # 压力测试假设地图中的净位移随转角线性累积，不假定它全是物理滑移。
                dx, dy = turn_shifts[i]
                ratio = w*DT/stage.delta_yaw_rad
                p = BaseGoal(p.x_m+dx*ratio, p.y_m+dy*ratio, p.yaw_rad)
            trace.append((i, p, v, w))
            stopped = stopped+1 if cmd.reached and v == w == 0 else 0
            if stopped >= max(3, case.delay+1):
                break
        else:
            raise RuntimeError(f"{case.name} {route.name} 阶段 {i} 未收敛")
    return trace


def errors(route, trace):
    for i, stage in enumerate(route.stages, 1):
        end = next(p for k, p, _, _ in reversed(trace) if k == i)
        d, a = pose_error(end, stage.goal)
        yield d*100, degrees(a)


def plot(results, path):
    from grab_and_move.tools.preprocess_demo import COLORS, INK, MUTED, plot_style
    plt = plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(12, 11.5), gridspec_kw={"height_ratios": [2.5, 1, 1]})
    fig.subplots_adjust(left=.08, right=.97, top=.84, bottom=.09, hspace=.38, wspace=.20)
    fig.text(.06, .952, "五阶段闭环跟踪  ·  离线仿真", fontsize=18, weight="semibold")
    fig.text(.06, .916, "上图为全局地图轨迹，局部放大起步段。下图展示各阶段停车后模拟位姿与目标的偏差。", color=MUTED)
    colors = ["#4c5667", "#bf7500", "#008377", "#804cb8"]
    for col, (route, traces) in enumerate(results):
        ax, bars, angles = axes[:, col]
        color = COLORS[route.name]
        ax.set_title("去程   1 → 2" if col == 0 else "回程   2 → 1", color=color, fontsize=14)
        refs = [p for s in route.stages for p in s.reference]
        inset = ax.inset_axes([.42, .43, .49, .46])
        for a in (ax, inset, bars, angles):
            a.spines[:].set_visible(False)
            a.set_axisbelow(True)
            a.grid(color="#e0e7ed", linewidth=.7)
            a.tick_params(length=0, labelsize=9)
        for a in (ax, inset):
            a.set_aspect("equal")
            a.plot([p.x_m for p in refs], [p.y_m for p in refs], color=color, lw=4, alpha=.62,
                   label="标准路线")
            for case, trace, ink, style in zip((*CASES, SHIFT_CASE), traces, colors, ["--", "-.", "-", ":"]):
                a.plot([p.x_m for _, p, _, _ in trace], [p.y_m for _, p, _, _ in trace],
                       color=ink, ls=style, lw=1.45, label=case.name)
        for stage in route.stages[1::2]:
            pts = stage.reference
            k = len(pts)//2
            ax.annotate("", (pts[k+1].x_m, pts[k+1].y_m), (pts[k-1].x_m, pts[k-1].y_m),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=16, color=color, lw=2))
        ax.set(xlim=(-.08, 1.46), ylim=(-1.32, .10), xlabel="X (m)", ylabel="Y (m)")
        x, y = route.start.x_m, route.start.y_m
        inset.set(xlim=(x-.055, x+.055) if col == 0 else (x-.14, x+.04),
                  ylim=(y-.14, y+.04) if col == 0 else (y-.055, y+.055))
        inset.set_title("起步段放大", color=MUTED, fontsize=10)
        inset.locator_params(axis="both", nbins=3)
        ax.legend(ncol=2, loc="center", bbox_to_anchor=(.62, .27), frameon=False, fontsize=9)
        for chart, metric, ylabel, limits in (
            (bars, 0, "位置误差 (cm)", [m*100 for m in END_POSITION_TOL_M]),
            (angles, 1, "航向绝对误差 (°)", [1, 3, 1, 3, 1]),
        ):
            for j, (trace, ink) in enumerate(zip(traces, colors)):
                chart.bar([i+.19*(j-1.5) for i in range(1, 6)],
                          [abs(e[metric]) for e in errors(route, trace)], width=.17, color=ink)
            chart.set(xticks=range(1, 6), xticklabels=["1 转向", "2 行驶", "3 转向", "4 行驶", "5 转向"],
                      ylabel=ylabel, ylim=(0, max(limits)+.25))
            chart.step([.5, 1.5, 2.5, 3.5, 4.5, 5.5], limits+[limits[-1]], where="post",
                       color=INK, lw=1, ls="--")
    fig.text(.06, .035, "虚线为容差。组合扰动含初始偏移、速度偏差、定位噪声和延迟。紫色单独模拟第 2 轮示范的转向净位移。", color=MUTED)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def trials(output):
    """30 个随机种子，每个种子连续运行三轮，轮间不重置位置。"""
    with output.open("w", encoding="utf-8", newline="") as out:
        rows = csv.writer(out)
        rows.writerow(["seed", "round", "route", "stage", "distance_cm", "yaw_error_deg", "passed"])
        routes = [load_standard_route(name) for name in ROUTES]
        for seed in range(30):
            start = None
            for number in range(1, 4):
                for j, route in enumerate(routes):
                    trace = simulate(route, CASES[-1], start=start, seed=seed*6+2*(number-1)+j)
                    start = trace[-1][1]
                    for i, (cm, deg) in enumerate(errors(route, trace), 1):
                        pos = END_POSITION_TOL_M[i-1]*100
                        yaw = DRIVE_TOL_RAD if i in (2, 4) else ROTATION_TOL_RAD
                        passed = cm <= pos and abs(deg) <= degrees(yaw)
                        rows.writerow([seed, number, route.name, i, cm, deg, passed])


def shift_trials(output):
    """六段历史示范各自的转向位移，独立于随机噪声试验。"""
    from grab_and_move.tools.preprocess_demo import DEFAULT_DIR, load_demo
    traces = {}
    with output.open("w", encoding="utf-8", newline="") as out:
        rows = csv.writer(out)
        rows.writerow(["round", "route", "stage", "distance_cm", "yaw_error_deg"])
        for n, name, _, stages in load_demo(DEFAULT_DIR, 3):
            shifts = {i: (s.goal[0]-s.start[0], s.goal[1]-s.start[1])
                      for i, s in enumerate(stages, 1) if s.kind == "ROTATE"}
            route = load_standard_route(name)
            trace = simulate(route, SHIFT_CASE, turn_shifts=shifts)
            for i, (cm, deg) in enumerate(errors(route, trace), 1):
                rows.writerow([n, name, i, cm, deg])
            if n == 2:
                traces[name] = trace
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runs")/"tracking")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shifts = shift_trials(args.output/"turn_shifts.csv")
    results = []
    for name in ROUTES:
        route = load_standard_route(name)
        traces = []
        for case in CASES:
            trace = simulate(route, case)
            traces.append(trace)
            print(name, case.name, f"{len(trace)*DT:.1f}s", " ".join(
                f"{d:.2f}cm/{a:+.2f}°" for d, a in errors(route, trace)))
        results.append((route, [*traces, shifts[name]]))
    plot(results, args.output/"tracking.png")
    trials(args.output/"trials.csv")
    print("已保存", args.output)


if __name__ == "__main__":
    main()
