"""操控台连续驾驶时只读录制 X1 里程计。回车开始，再次回车结束。"""

import argparse
from contextlib import closing
import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
import select
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

from grab_and_move.routes import ROUTES, ODOMETRY_DIR, route_path, waypoints


def _xy_yaw(pose):
    p, q = pose.position, pose.orientation
    if not (isfinite(p.x) and isfinite(p.y) and 0.98 <= hypot(q.x, q.y, q.z, q.w) <= 1.02):
        raise ValueError("底盘位姿数据无效")
    yaw = atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
    return p.x, p.y, yaw


def read_pose(chassis):
    return _xy_yaw(chassis.get_odometry(timeout=0.4).pose.pose)


def _stamp_ns(message, frame):
    header = message.header
    stamp = header.stamp
    if header.frame_id != frame or stamp.sec <= 0 or not 0 <= stamp.nanosec < 10**9:
        raise ValueError(f"{frame} 坐标系或时间戳无效")
    return stamp.sec * 10**9 + stamp.nanosec


class PairedReader:
    """Read a fresh map frame for each odometry sample, never reuse a cached pose."""

    def __init__(self, chassis):
        self.chassis = chassis
        self.last_odom = self.last_map = 0
        self.missing = False

    def read(self, *, required):
        import grpc

        odom = self.chassis.get_odometry(timeout=.4)
        odom_pose = _xy_yaw(odom.pose.pose)
        stamp = _stamp_ns(odom, "odom")
        if stamp <= self.last_odom:
            raise ValueError("里程计时间戳未更新")
        self.last_odom = stamp
        try:
            # A new stream avoids buffering old frames while waiting for Enter.
            with closing(self.chassis.get_pose_stream(timeout=.4)) as stream:
                pose = next(stream)
            map_stamp = _stamp_ns(pose, "map")
            if map_stamp <= self.last_map or abs(map_stamp - stamp) > 100_000_000:
                raise ValueError("地图位姿未更新或两路时间差超过 100 ms")
            mapped = _xy_yaw(pose.pose)
        except (grpc.RpcError, StopIteration, ValueError) as exc:
            if required:
                raise ValueError(f"无法读取有效 map 位姿，请确认已启动定位。{exc}") from exc
            if not self.missing:
                print("地图位姿暂缺，继续记录里程计，缺帧标记为空。", flush=True)
            self.missing = True
            return (*odom_pose, stamp, None, None, None, None)
        if self.missing:
            print("地图位姿已恢复。", flush=True)
        self.missing = False
        self.last_map = map_stamp
        return (*odom_pose, stamp, map_stamp, *mapped)


def check_stopped(status, sdk):
    data = json.loads(status.get_robot_status(sdk.GetRobotStatusRequest(fields=[]), timeout=1).json)
    motion = data.get("motion") or {}
    if motion.get("is_moving") is not False or motion.get("is_navigating") is not False:
        raise ValueError("未确认底盘停稳，请在停稳后记录起终点")


def capture(channel, *, with_map=False):
    import x2robot.sdk as sdk

    chassis, status = sdk.ChassisControllerStub(channel), sdk.RobotStatusStub(channel)
    paired = PairedReader(chassis) if with_map else None
    retry_errors = ()
    if with_map:
        import grpc
        retry_errors = (grpc.RpcError, ValueError)

    def read(required=False):
        return paired.read(required=required) if paired else read_pose(chassis)

    read(required=True)
    input("已只读连接。请在起点停稳，按回车开始。")
    check_stopped(status, sdk)
    start = monotonic()
    samples = [[0., *read(required=True)]]
    print("录制中，请用操控台连续驾驶，终点停稳后按回车保存。Ctrl+C 只取消录制，无法停车。", flush=True)
    interrupted = False
    while True:
        if select.select([sys.stdin], [], [], 0.1)[0]:
            if not sys.stdin.readline():
                raise EOFError("输入已关闭")
            try:
                check_stopped(status, sdk)
                final = read(required=True)
            except ValueError as exc:
                print(f"{exc}，仍在录制。")
                continue
            except retry_errors as exc:
                print(f"无法确认终点，请停稳后再按回车。{exc}")
                continue
            else:
                samples.append([monotonic()-start, *final])
                return samples
        try:
            samples.append([monotonic()-start, *read()])
        except retry_errors as exc:
            if not interrupted:
                print(f"里程计采集中断，请在网页停车，正在重试。{exc}", flush=True)
            interrupted = True
        else:
            if interrupted:
                print("采样已恢复，中断期间无数据。", flush=True)
            interrupted = False


def capture_from_server(server: str, *, with_map=False):
    import grpc

    with grpc.insecure_channel(server.removeprefix("x2://"),
                               options=(("grpc.enable_http_proxy", 0),)) as channel:
        return capture(channel, with_map=with_map)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("--server", required=True, help="X1 SDK 地址 HOST:PORT")
    parser.add_argument("--dir", type=Path, default=ODOMETRY_DIR)
    args = parser.parse_args(argv)
    path = route_path(args.dir, args.route)
    if path.exists():
        parser.error(f"{path} 已存在。重录请用 --dir 指定新目录。")
    args.dir.mkdir(parents=True, exist_ok=True)
    samples = capture_from_server(args.server)
    data = dict(version=1, route=args.route, columns=["time_s", "x_m", "y_m", "yaw_rad"], samples=samples)
    # Keep the raw demonstration if validation fails. Only publish a complete route.
    with NamedTemporaryFile(mode="w", dir=args.dir, prefix=args.route+"-", suffix=".raw.json",
                            encoding="utf-8", delete=False) as out:
        json.dump(data, out, allow_nan=False)
    raw = Path(out.name)
    try:
        points = waypoints(samples)
        path.hardlink_to(raw)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{exc}，原始记录保存在 {raw}") from exc
    raw.unlink()
    end = points[-1]
    print(f"已保存 {path}，{len(samples)} 帧，{len(points)} 个路点，"
          f"相对终点 ({end.x_m:.3f} m, {end.y_m:.3f} m, {degrees(end.yaw_rad):.1f}°)")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("已取消录制，操控台仍由你控制。")
    except Exception as exc:
        sys.exit(f"录制失败，{exc}")
