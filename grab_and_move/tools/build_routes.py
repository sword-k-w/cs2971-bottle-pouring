"""合成 demo_01 三轮五阶段示范，输出标准地图路线和原始轨迹对比图。"""

import argparse
import json
from math import ceil, degrees, radians
from pathlib import Path

import numpy as np

from grab_and_move.routes import ROUTE_DIR, ROUTES, angle, route_path
from grab_and_move.tools.preprocess import REFERENCE_STEP_M
from grab_and_move.tools.preprocess_demo import COLORS, DEFAULT_DIR, INK, MUTED, load_demo, plot_style


# tray_map_01 托盘 1 机身与桌沿平行时的实测航向，去程起点与回程终点共用。
HOME_YAW_RAD = round(radians(6.658), 8)


def mean_pose(poses):
    """位置等权平均，航向使用圆周平均，避免 ±π 处的跳变。"""
    values = np.asarray(poses)
    result = values.mean(axis=0)
    z = np.exp(1j * values[..., 2]).mean(axis=0)
    if np.any(np.abs(z) < 1e-6):
        raise ValueError("示范航向相互抵消")
    result[..., 2] = np.angle(z)
    return result


def arc(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]


def align_drive(stages, start_xy, end_xy):
    """按行驶进度对齐，平滑分摊转向时定位点的少量平移。"""
    count = ceil(max(s.length_m for s in stages) / REFERENCE_STEP_M)
    progress = np.linspace(0., 1., count+1)
    aligned = []
    for stage in stages:
        points = np.array(stage.reference, dtype=float)
        length = arc(points)
        points[:, 2] = np.unwrap(points[:, 2])
        aligned.append(np.column_stack([np.interp(progress * length[-1], length, col)
                                        for col in points.T]))
    path = mean_pose(aligned)
    corrections = np.array([start_xy, end_xy]) - path[[0, -1], :2]
    path[:, :2] += np.column_stack((1-progress, progress)) @ corrections
    return path.round(8).tolist()


def combine(legs):
    by_route = {name: [] for name in ROUTES}
    for number, name, _, stages in legs:
        if number != len(by_route[name])+1:
            raise ValueError("轮次重复或缺失")
        by_route[name].append(stages)
    if any(len(group) != 3 for group in by_route.values()):
        raise ValueError("需要三轮完整往返示范")

    def dock(arrivals, departures):
        return mean_pose([s[-1].goal for s in arrivals] +
                         [s[0].start for s in departures]).round(8).tolist()

    outbound, inbound = by_route["to_tray_2"], by_route["return_home"]
    home, tray = dock(inbound, outbound), dock(outbound, inbound)
    home[2] = HOME_YAW_RAD
    routes = {}
    for name, group in by_route.items():
        start, end = (home, tray) if name == "to_tray_2" else (tray, home)
        # 两个方向各有自己的转弯位置。转向前后的实测位置取中点，标准路线只原地转向。
        corner = np.mean([p[:2] for s in group for p in (s[2].start, s[2].goal)], axis=0)
        first = align_drive([s[1] for s in group], start[:2], corner)
        last = align_drive([s[3] for s in group], corner, end[:2])
        bounds = [start, first[0], first[-1], last[0], last[-1], end]
        stages = []
        for i, (a, b, ref) in enumerate(zip(bounds, bounds[1:], [[], first, [], last, []]), 1):
            delta = angle(b[2] - a[2])
            if not ref and any(delta * s[i-1].delta_yaw_rad <= 0 for s in group):
                raise ValueError(f"{name} 阶段 {i} 的转向不一致")
            stages.append(dict(stage=i, kind="DRIVE" if ref else "ROTATE", start=a, goal=b,
                               delta_yaw_rad=round(delta, 8), reference=ref,
                               length_m=round(float(arc(np.asarray(ref))[-1]), 8) if ref else None))
        routes[name] = dict(version=2, route=name, frame="map", map_name="tray_map_01",
                            pose_columns=["x_m", "y_m", "yaw_rad"], source="demo_01",
                            rounds=[1, 2, 3], start=start, goal=end, stages=stages)
    return routes


def standard_xy(route):
    first, last = route["stages"][1::2]
    return np.asarray(first["reference"] + last["reference"][1:])[:, :2]


def distances(samples, path):
    """每个实测位置到标准折线各线段的最近距离，含端点。"""
    delta = np.diff(path, axis=0)
    rel = np.asarray(samples)[:, None, 1:3] - path[:-1]
    t = ((rel*delta).sum(axis=2) / (delta*delta).sum(axis=1)).clip(0., 1.)
    return np.linalg.norm(rel-t[..., None]*delta, axis=2).min(axis=1)


def compare(legs, routes, output):
    plt = plot_style()
    fig, panels = plt.subplots(1, 2, figsize=(12, 7.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.14, top=.81, wspace=.10)
    fig.text(.06, .94, "标准路线与三轮人工示范", fontsize=18, weight="semibold")
    fig.text(.06, .89, "彩色实线为标准路线，灰线为原始地图轨迹，箭头表示行驶方向。",
             color=MUTED, fontsize=11)
    styles = [("#405367", (0, (5, 2))), ("#77828f", "-"), ("#465361", (0, (1, 2)))]
    for panel, (name, route) in zip(panels, routes.items()):
        color = COLORS[name]
        path = standard_xy(route)
        raw = [s for _, key, s, _ in legs if key == name]
        corner = np.array(route["stages"][2]["start"][:2])
        inset = panel.inset_axes([.39, .45, .54, .43])
        for ax in (panel, inset):
            ax.set_aspect("equal")
            ax.set_facecolor("#f6f8fa" if ax is panel else "white")
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(color="#e3e9ee", lw=.7)
            ax.tick_params(length=0, pad=4, labelsize=9)
            for n, (samples, (ink, style)) in enumerate(zip(raw, styles), 1):
                xy = np.asarray(samples)[:, 1:3]
                ax.plot(*xy.T, color=ink, ls=style, lw=1.5, label=f"第 {n} 轮")
            ax.plot(*path.T, color=color, lw=2.5, label="标准路线")
        panel.set(xlim=(-.10, 1.48), ylim=(-1.36, .12), xlabel="X (m)")
        if name == "to_tray_2":
            panel.set_ylabel("Y (m)")
        panel.set_title("去程   1 → 2" if name == "to_tray_2" else "回程   2 → 1",
                        color=color, fontsize=14, pad=10, weight="semibold")
        for stage in route["stages"][1::2]:
            pts = stage["reference"]
            k = len(pts)//2
            panel.annotate("", pts[k+1][:2], pts[k-1][:2],
                           arrowprops=dict(arrowstyle="-|>", mutation_scale=20, color=color, lw=2))
        for x, y in path[[0, -1]]:
            panel.scatter(x, y, s=61, color=color, zorder=5, edgecolor="white")
            is_home = y > corner[1]+.5
            panel.annotate("托盘 1" if is_home else "托盘 2", (x, y), xytext=(10, 0) if is_home else (0, 14),
                           textcoords="offset points", ha="left" if is_home else "center", va="center", color=INK)
        inset.set_xlim(corner[0]-.10, corner[0]+.16)
        inset.set_ylim(corner[1]-.08, corner[1]+.12)
        inset.set_title("拐角放大", color=MUTED, fontsize=10, pad=6)
        peaks = [distances(s, path).max() for s in raw]
        peak = max(peaks)
        panel.text(.63, .29, f"最大偏离   {peak*100:.2f} cm  ·  第 {peaks.index(peak)+1} 轮",
                   ha="center", transform=panel.transAxes, color=INK, fontsize=11)
        print(f"{name} 最大偏离 {peak*100:.2f} cm，终点 {route['goal'][:2]}，航向 {degrees(route['goal'][2]):.2f}°")
    fig.legend(handles=panels[0].get_lines()[:3], loc="center right", bbox_to_anchor=(.97, .916),
               ncol=3, fontsize=10, frameon=False, columnspacing=1.3, handlelength=2.6)
    fig.text(.06, .027, "按每个实测位置到标准折线的最短距离计算偏离，取三轮中的最大值。含原地转向时的定位变化。",
             color=MUTED, fontsize=10)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROUTE_DIR, help="标准路线目录")
    parser.add_argument("--figure", type=Path, default=DEFAULT_DIR/"processed"/"comparison.png")
    args = parser.parse_args()
    legs = load_demo(DEFAULT_DIR, 3)
    routes = combine(legs)
    args.output.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    for name in routes:
        path = route_path(args.output, name)
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("version") != 2 or old.get("source") != "demo_01" or old.get("route") != name:
                parser.error(f"{path} 已有其他路线，请换用 --output")
    compare(legs, routes, args.figure)
    for name, data in routes.items():
        route_path(args.output, name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    main()
