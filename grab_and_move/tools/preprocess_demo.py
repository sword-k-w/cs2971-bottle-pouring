"""离线处理托盘示范，导出地图参考点、分段轨迹图与实测航向图。"""

import argparse
from dataclasses import asdict
import json
from math import cos, degrees, sin
from pathlib import Path

from grab_and_move.routes import ROUTES, angle
from grab_and_move.tools import RUNS
from grab_and_move.tools.preprocess import REFERENCE_STEP_M, split_stages

DEFAULT_DIR = RUNS / "demo_01"
COLORS = {"to_tray_2": "#c72e41", "return_home": "#1460b9"}
TURN = "#7042ab"
INK = "#17293d"
MUTED = "#566c7d"


def load_demo(directory, rounds):
    legs = []
    for number in range(1, rounds+1):
        for route in ROUTES:
            path = directory / f"round_{number}" / f"{route}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data.get("version") != 1 or data.get("route") != route or data.get("round") != number
                    or data.get("map_columns") != ["time_s", "x_m", "y_m", "yaw_rad"]):
                raise ValueError(f"{path} 示范版本、路线、轮次或地图字段不匹配")
            samples = data.get("map_samples")
            try:
                stages = split_stages(samples)
            except ValueError as exc:
                raise ValueError(f"{path} {exc}") from exc
            legs.append((number, route, samples, stages))
    return legs


def export(legs, output):
    results = []
    for number, route, samples, stages in legs:
        parts = []
        for i, s in enumerate(stages, 1):
            parts.append(dict(stage=i, **asdict(s), start_s=samples[s.first_frame][0],
                              end_s=samples[s.last_frame][0],
                              length_m=s.length_m if s.kind == "DRIVE" else None))
        results.append(dict(round=number, route=route, source=f"round_{number}/{route}.json", stages=parts))
        print(number, route, " / ".join(f"{degrees(s.delta_yaw_rad):+.1f}°" if s.kind == "ROTATE"
                                      else f"{s.length_m:.3f} m" for s in stages))
    data = dict(version=1, frame="map", pose_columns=["x_m", "y_m", "yaw_rad"],
                reference_step_m=REFERENCE_STEP_M, legs=results)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def draw_path(ax, samples, stages, color):
    ax.set_aspect("equal")
    ax.plot([p[1] for p in samples], [p[2] for p in samples], lw=2.3, color="#9eacb8")
    for i, s in enumerate(stages, 1):
        if s.kind == "DRIVE":
            pts = s.reference
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=color, s=11, zorder=3)
            k = len(pts)//2
            ax.annotate("", pts[k+1][:2], pts[k-1][:2], zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=color, mutation_scale=17, lw=2))
            vertical = abs(s.goal[1]-s.start[1]) > abs(s.goal[0]-s.start[0])
            ax.annotate(f"{i}   {s.length_m:.2f} m", pts[k][:2], textcoords="offset points",
                        xytext=(12, 0) if vertical else (0, 14), ha="left" if vertical else "center",
                        va="center", color=color, weight="semibold", fontsize=11)
        else:
            # Arrow radius is symbolic. Its bearings and signed sweep are measured.
            x, y = [(a+b)/2 for a, b in zip(s.start[:2], s.goal[:2])]
            arc = [(x+.103*cos(s.start[2]+s.delta_yaw_rad*j/24),
                    y+.103*sin(s.start[2]+s.delta_yaw_rad*j/24)) for j in range(25)]
            ax.plot(*zip(*arc), lw=2, color=TURN)
            ax.annotate("", arc[-1], arc[-4], arrowprops=dict(arrowstyle="-|>", lw=1.6, color=TURN,
                        mutation_scale=12, shrinkA=0, shrinkB=0))
            ax.scatter(x, y, s=42, zorder=5, color=TURN, edgecolors="white", linewidths=1)
            label = f"{i}   {'左转' if s.delta_yaw_rad > 0 else '右转'} {abs(degrees(s.delta_yaw_rad)):.1f}°"
            if i == 3:
                offset, ha = (6, -25), "left"
            elif y > stages[2].start[1] + .5:
                offset, ha = (24, 2), "left"
            else:
                offset, ha = (8, 29), "right"
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=ha,
                        va="center", color=TURN, fontsize=10.5, weight="medium")


def draw_heading(ax, samples, stages, color):
    times = [p[0]-samples[0][0] for p in samples]
    yaw = [degrees(samples[0][3])]
    for a, b in zip(samples, samples[1:]):
        yaw.append(yaw[-1]+degrees(angle(b[3]-a[3])))
    for i, s in enumerate(stages, 1):
        x0, x1 = times[s.first_frame], times[s.last_frame]
        ink = TURN if s.kind == "ROTATE" else color
        ax.axvspan(x0, x1, color=ink, alpha=.10, lw=0)
        ax.text((x0+x1)/2, .93, str(i), ha="center", va="center",
                color=ink, weight="semibold", transform=ax.get_xaxis_transform())
    ax.plot(times, yaw, color=INK, lw=1.6)
    ax.set_xlim(0, times[-1])
    ax.set_ylim(min(yaw)-18, max(yaw)+42)


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
    family = next((name for name in fonts if name in installed), "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "text.color": INK,
                         "axes.labelcolor": MUTED, "axes.titlecolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    return plt


def plot(legs, output):
    plt = plot_style()
    xy = [p[1:3] for _, _, samples, _ in legs for p in samples]
    xs, ys = zip(*xy)
    for heading in (False, True):
        title = "实测航向与阶段边界" if heading else "托盘间的五阶段轨迹"
        note = ("紫色为转向，红蓝为行驶。航向跨过 ±180° 时连续展开，时间包含示范时的停顿。"
                if heading else "灰线为实测轨迹，红蓝点为每 5 cm 提取的参考点。紫色弧箭头表示转向，半径仅作示意。")
        rows = len(legs)//2
        fig, axes = plt.subplots(rows, 2, figsize=(10.6, (2.35 if heading else 4.35)*rows+1.55),
                                 squeeze=False)
        height = fig.get_figheight()
        fig.subplots_adjust(left=.105, right=.97, top=1-1.18/height, bottom=.56/height,
                            wspace=.18 if heading else .08, hspace=.24 if heading else .09)
        fig.text(.065, 1-.33/height, title, fontsize=17, weight="semibold")
        fig.text(.065, 1-.60/height, note, fontsize=10, color=MUTED)
        for ax, (n, route, samples, stages) in zip(axes.flat, legs):
            color = COLORS[route]
            ax.spines[:].set_visible(False)
            ax.grid(color="#e2e9ef", lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=4, labelsize=9, labelbottom=heading or n == rows)
            ax.set_facecolor("#f8fafc")
            if n == 1:
                ax.set_title("去程   1 → 2" if route == "to_tray_2" else "回程   2 → 1",
                             color=color, pad=10, fontsize=13, weight="semibold")
            if route == "to_tray_2":
                ax.set_ylabel(f"第 {n} 轮    ·    " + ("航向 (°)" if heading else "Y (m)"), labelpad=8)
            if n == rows:
                ax.set_xlabel("时间 (s)" if heading else "X (m)")
            if heading:
                draw_heading(ax, samples, stages, color)
            else:
                ax.set_xlim(min(xs)-.20, max(xs)+.20)
                ax.set_ylim(min(ys)-.26, max(ys)+.16)
                draw_path(ax, samples, stages, color)
        fig.savefig(output / ("heading.png" if heading else "trajectories.png"), dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds 必须为正整数")
    output = args.output or args.demo_dir / "processed"
    legs = load_demo(args.demo_dir, args.rounds)
    output.mkdir(parents=True, exist_ok=True)
    export(legs, output / "stages.json")
    plot(legs, output)
    print("已保存", output)


if __name__ == "__main__":
    main()
