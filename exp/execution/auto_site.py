"""One-shot green station survey. Nothing here acquires a lease or issues commands."""
import json
import math
from pathlib import Path
import secrets
import select
import sys
import time

import cv2
import numpy as np
import yaml

from navigation import navigation as nav
from navigation.station_motion import Scene, SPARSE_RADIUS_M, SPARSE_MAX_POINTS, check_path
from safety.official_enclosures import enclosures
from tasks.session import save
from .green_survey import POSITION, consistent, make_geometry, measure, require, workspace
from .live import ONSITE_CHECKS, preflight, validate_site
from .supervisor import (STATIONARY_XY_TOLERANCE_M, STATIONARY_YAW_RAD, StationaryPause,
                         StationaryReference, check_status, imu_rate_for_log, sample, stamp_ns, stationary)

COMMON_CHECKS = """逐项现场核实后才能启动真机。任一项不符请直接回车取消。
1. 本机标定适用，双爪空且无接触，无其他控制者。核对诊断告警和扫描视角。
2. 核对 review.jpg 绿框为目标绿瓶，源盘两排各两瓶，颜色和测量顺序一致。{layout}
3. 后方、右侧按 0.30 m、2.50 m 封顶，以更近的实测限制为准。已核对活动边界、盲区、桌后电源线及双爪净空，
   无外物或垂线进入所示余量。每轮首帧起至少 60 秒现场稳定，人员在工作区外。
4. 现场全程监护，独立急停、断联持物保护已验证。停稳复测通过后可能自动恢复，暂停时也严禁进入。
   现场变化立即中止。允许向 OpenAI 发送任务图像。
"""
RIGHT_TRAY = """右盘 40×30 cm，黄色长边紧贴右桌沿。
   量筒竖直，高 18 cm、最大直径 3 cm，底座完全在红圈内，盘内无其他设备，手机支架已移走。"""
REAR_TRAY = """后置工位，红线为桌面上的隔离线。
   量筒、第二托盘、杂物、线缆的全部水平投影均在红线远侧，源盘两侧和暂放区域无其他物品。"""
CHECKLIST = COMMON_CHECKS.format(layout=RIGHT_TRAY) + """5. 接受 20 mm 制动预算（未实测制动距离），停靠距离 521 mm、位置 ±20 mm、航向 ±2.2°，
   操作容差 10 mm。Astra 规划，斜抓、试提、暂放、水平重抓，到右托盘前持瓶等待，禁止倒液。"""
REGRASP_CHECKS = COMMON_CHECKS + """5. 本轮只做斜抓、试提、桌面暂放、水平重抓、第二次试提，原地持瓶等待。
   底盘和升降柱保持静止，禁止转运、倒液和归位。操作容差 10 mm。"""


def approve(out, deadline, checklist=CHECKLIST):
    require(sys.stdin.isatty() and sys.stdout.isatty(), "interactive terminal required")
    code = "START "+secrets.token_hex(3).upper()
    print(checklist, flush=True)
    remaining = deadline-time.monotonic()
    require(remaining > 0, "survey expired")
    print(f"含复检剩余 {remaining:.0f} 秒。确认全部条件并授权执行请输入 {code}", flush=True)
    ready = select.select([sys.stdin], [], [], remaining)[0]
    accepted = bool(ready) and sys.stdin.readline().strip() == code and time.monotonic() < deadline
    save(out/"operator.json", dict(time=time.time(), checklist=checklist, confirmed=accepted))
    require(accepted, "cancelled or expired")


def check_body(first, current):
    for key in ("lift_m", "q_left", "q_right", "grip_left_rad", "grip_right_rad", "head_pitch_yaw_rad"):
        require(np.isfinite(current[key]).all() and np.max(abs(np.subtract(first[key], current[key]))) <= .001,
                "body changed: "+key)
    require(abs(current["lift_m"]-.40) <= .005, "expected initial lift at 0.40 m")


def noise(rows, origin):
    ref = StationaryReference({})
    ref.pose = np.array(origin)
    xy = yaw = 0.
    last = 0
    for row in rows:
        a, b = row["odom_ns"], row["imu_ns"]
        if min(a, b) <= last or abs(a-b) > 100_000_000 or not np.isfinite(row["pose"]).all():
            raise StationaryPause("Stale or unsynchronized odometry/IMU")
        last = max(a, b)
        offset, delta, _, trend = ref.observe(np.array(row["pose"]), a)
        xy, yaw = max(xy, offset), max(yaw, abs(delta))
        if trend or xy > STATIONARY_XY_TOLERANCE_M or yaw > STATIONARY_YAW_RAD:
            raise StationaryPause("Drifting during stationary calibration")
    require(len(rows) == 100, "need 100 fresh stationary pairs")
    if offset or delta:
        raise StationaryPause("Did not return to stationary baseline")
    return dict(xy_m=xy, yaw_rad=yaw, basis="still.jsonl: 100 distinct stationary odometry/IMU pairs "
                "relative to initial preflight, observed variation only"), ref


def static_check(site, pre, mapper, record, *, mobile_session=False):
    """Use existing self masks. No sparse point is removed from a motion check."""
    body = pre["body"]
    pose = np.array(pre["pose"])
    depth = cv2.imread(str(Path(pre["observation"])/"head_depth.png"), -1)
    points = nav.depth_surface(mapper, body, depth, pose, None)
    scene = Scene(points, site["verified_bounds_m"], fixtures=site["fixtures_odom_xyr_top_m"])
    margin = site["margin_m"]
    review = []

    def conflict(link, point, gap):
        require(gap > 0 and link.startswith("right_arm_gripper_") and
                scene.tree.query_ball_point(point, SPARSE_RADIUS_M, return_length=True) <= SPARSE_MAX_POINTS,
                f"static conflict at {link}, gap {gap:.4f} m")
        review.append((link, point, gap))
        record("idle_gripper_review", gap=gap, link=link, point=point)
        print(f"右爪稀疏点间隙 {gap*1000:.1f} mm，须现场核对，保留全部点和逐段联锁。", flush=True)

    scene.clearance(enclosures(body), pose, margin, report_conflict=conflict)
    if mobile_session:
        return review
    for height in ((body["lift_m"],) if "stationary_front_limit_m" in site else (body["lift_m"], .50)):
        start = dict(body, lift_m=height)
        for yaw, pitch in site["views_rad"]:
            states = list(sample(start, "head_pitch_yaw_rad", [pitch, yaw], .03))
            check_path(scene, pose, states, None, margin, record, lambda n: n.startswith("head_"))
            start = states[-1]
    return review


class SurveyExpired(ValueError):
    """No control may be acquired using this set of measurements."""


class Survey:
    payload = None  # Only for unleased pause monitoring.

    def __init__(self, controller, lease, out, record):
        self.c, self.lease, self.out, self.record = controller, lease, out, record
        self.pres, self.frames, self.scans, self.rear, self.rows = [], [], [], [], []
        self.uptime = 0
        self.regrasp_hold = False
        self.rear_tray = False
        self.mobile_session = False
        self.deadline = time.monotonic()+60

    def read_body(self):
        return self.c.read_live_joints_and_body()

    def fresh(self):
        if time.monotonic() >= self.deadline:
            raise SurveyExpired("Auto-site: survey expired, repeat read-only measurements")

    def health(self, status):
        self.fresh()
        state = status["execution"]
        first = self.pres[0]
        require(state["control_owner"] is None and state["operation_mode"] == first["status"]["execution"]["operation_mode"]
                and state["system_uptime"] >= self.uptime and not check_status(status)-set(first["diagnostic_warnings"]),
                "control, uptime or diagnostics changed")
        self.uptime = state["system_uptime"]

    def distances(self):
        pair = [float(getattr(self.c.robot.ultrasonic, f"get_chassis_ultrasonic_{k}")(timeout=.7).range)
                for k in (3, 4)]
        require(np.isfinite(pair).all() and min(pair) > 0, "invalid rear range")
        return pair

    def still(self):
        recheck = None
        for _ in range(7):
            status = self.c.check_health()
            self.health(status)
            motion = status["motion"]
            odom = self.c.robot.chassis.get_odometry(timeout=.6)
            imu = self.c.robot.imu.get_chassis_imu(timeout=.6)
            v, twist = motion["linear_velocity"], odom.twist.twist
            speeds = [v["x"], v["y"], v["resultant"], motion["angular_velocity"],
                      twist.linear.x, twist.linear.y, twist.angular.z]
            row = dict(sample_time=time.time(), motion=motion, twist=speeds[4:], pose=nav.odom_pose(odom).tolist(),
                       odom_ns=stamp_ns(odom), imu_ns=stamp_ns(imu), imu_z=imu_rate_for_log(imu))
            if not np.isfinite(speeds).all() or motion["is_navigating"] is not False:
                raise StationaryPause("Invalid stationary feedback")
            if motion["is_moving"] is False and not any(speeds):
                if recheck is not None:
                    offset, yaw, fresh, trend = recheck.observe(np.array(row["pose"]), row["odom_ns"])
                    if offset or yaw or trend:
                        raise StationaryPause("Odometry drift during stationary sampling recheck")
                    if not fresh or min(row["imu_ns"], row["odom_ns"]) <= previous:
                        time.sleep(.06)
                        continue
                    previous = max(row["imu_ns"], row["odom_ns"])
                    settled += 1
                    if settled < 2:
                        time.sleep(.06)
                        continue
                    self.record("stationary_confirmed", reason="survey", stamp_ns=row["odom_ns"])
                with (self.out/"still.jsonl").open("a") as log:
                    print(json.dumps(row, allow_nan=False), file=log)
                self.rows.append(row)
                return
            self.record("stationary_warning", reason="survey", **row)
            recheck = StationaryReference({})
            recheck.observe(np.array(row["pose"]), row["odom_ns"])
            previous, settled = max(row["imu_ns"], row["odom_ns"]), 0
            stationary(status, self.c, allow_idle=True, record=self.record)
            time.sleep(.06)
        raise StationaryPause("Stationary sampling inconclusive")

    def observe(self, pre):
        self.health(pre["status"])
        check_body(self.pres[0]["body"], pre["body"])
        if self.frames:
            for name in ("head_rgb.jpg", "head_depth.png"):
                captured = (Path(pre["observation"])/name).read_bytes()
                require(all(captured != (Path(p["observation"])/name).read_bytes()
                            for p in self.pres[:len(self.frames)]), "repeated camera frame: "+name)
        frame = measure(pre, self.c.mapper, stationary=self.regrasp_hold, rear_tray=self.rear_tray)
        save(Path(pre["observation"]).parent/"geometry.json", frame)
        if self.regrasp_hold:
            lateral = float(np.mean(np.asarray(frame["source"])[:, 1]))
            require(abs(lateral) <= POSITION,
                    f"源盘前沿中点在底盘中线{'左' if lateral > 0 else '右'}侧 {abs(lateral)*1000:.1f} mm，"
                    f"超过 {POSITION*1000:g} mm 限制，请核对源盘居中情况和 {Path(pre['observation']).parent/'review.jpg'}")
        return frame

    def prepare(self, execute, *, regrasp_hold=False, rear_tray=False, return_after_hold=False):
        require(not rear_tray or regrasp_hold, "rear tray requires --regrasp-hold")
        require(not return_after_hold or (execute and not regrasp_hold), "invalid round trip")
        self.regrasp_hold = regrasp_hold
        self.rear_tray = rear_tray
        self.mobile_session = execute and not regrasp_hold
        checklist = REGRASP_CHECKS.format(layout=REAR_TRAY if rear_tray else RIGHT_TRAY) if regrasp_hold else CHECKLIST
        if return_after_hold:
            checklist += ("\n6. 授权往返。托盘前持瓶复核通过后自动继续运动，持瓶返回源盘前，"
                          "桌面暂放、斜抓试提、放回原位，核实支撑后松爪并退让。全程不倒液，往返通道持续清场。")
        if self.mobile_session:
            checklist += ("\n确认右爪周围无遮挡、无外物或垂线。最终复检保留实测净空和几何检查，"
                          "不按局部亮度或右爪稀疏点的逐点位移判定现场变化。")
        self.lease.available()
        if execute:
            require(sys.stdin.isatty() and sys.stdout.isatty(), "interactive terminal required")
            if self.mobile_session:
                print("移动模式仅初始化现场和当前安全状态。源盘对齐、行驶路径和停靠在执行时检查。", flush=True)
            print(checklist, flush=True)
        for i in range(4):
            print(f"只读测量 {i+1}/4，未申请控制权", flush=True)
            folder = self.out/f"survey-{i}"
            folder.mkdir()
            pre = preflight(self.c, folder, self.lease, record=self.record)
            self.pres.append(pre)
            self.frames.append(self.observe(pre))
            scan = nav.lidar(self.c)
            np.save(folder/"lidar.npy", scan)
            require(not any(np.array_equal(scan, old) for old in self.scans), "repeated laser scan")
            self.scans.append(scan)
            for j in range(25):
                self.still()
                if j % 5 == 0:
                    self.rear.append(self.distances())
                time.sleep(.08)
            save(folder/"rear.json", self.rear[-5:])
        bounds, self.reference = noise(self.rows, self.pres[0]["pose"])
        for pre in self.pres:
            self.check_pose(pre, bounds)
        site = make_geometry(self.pres, self.frames, self.scans, self.rear, self.record,
                             mobile_session=self.mobile_session)
        order = self.frames[-1]["order"]
        checklist += f"\n本轮从左至右，近排 {order[0]} / {order[1]}，远排 {order[2]} / {order[3]}。"
        if site["start_check"]["partial_neighbors"]:
            checklist += "\n逐帧核对橙框中的遮挡邻瓶及瓶盖位置，确认没有误认。"
        if not execute:
            print(checklist, flush=True)
        site.update(server=self.c.server, auto_site_run=self.out.name, stationary_noise=bounds,
                    **dict.fromkeys(ONSITE_CHECKS, False))
        self.reference.xy, self.reference.yaw = bounds["xy_m"], bounds["yaw_rad"]
        self.review = [point for pre in self.pres for point in static_check(
            site, pre, self.c.mapper, self.record, mobile_session=self.mobile_session)]
        draft = yaml.safe_dump(site, sort_keys=False, allow_unicode=True)
        (self.out/"site.draft.yaml").write_text(draft)
        print("现场草稿", self.out/"site.draft.yaml", "设备", site["server"], "标定", self.c.mapper.calib_dir,
              "\n诊断告警", self.pres[0]["diagnostic_warnings"], "底盘静止波动", bounds["xy_m"], "m",
              bounds["yaw_rad"], "rad", "\n桌面/支撑面高度 (m)", site["table_z_m"], site["support_z_m"],
              "\n后方两路最小读数 (m)", np.round(np.min(self.rear, axis=0), 4),
              "右侧限制 (m)", round(site["start_check"]["right_strip_m"][1], 4),
              "\n整机边界 (m)", np.round(site["verified_bounds_m"], 4), "扫描 yaw/pitch (rad)",
              np.round(site["views_rad"], 4).tolist(), "\n操作余量 (m)", site["margin_m"],
              "底盘余量 (m)", site["margin_m"]+site["braking_margin_m"],
              "\n请核对标注图", self.out/"survey-3/review.jpg", flush=True)
        self.fresh()
        if execute:
            self.lease.available()
            approve(self.out, self.deadline, checklist)
            self.fresh()
            site.update(dict.fromkeys(ONSITE_CHECKS, True))
            validate_site(site, self.c.server)
        return site

    def check_pose(self, pre, bounds):
        start = self.pres[0]["pose"]
        if (math.dist(pre["pose"][:2], start[:2]) > bounds["xy_m"] or
                abs(nav.angle(pre["pose"][2]-start[2])) > bounds["yaw_rad"]):
            raise StationaryPause("Preflight outside observed stationary variation")

    def finish(self, site, pre):
        """Final independent readings while still unleased, after the operator replied."""
        self.check_pose(pre, site["stationary_noise"])
        consistent(self.frames[-1], self.observe(pre))
        # Always evaluate the complete current cloud. Only positive-gap, sparse
        # right-gripper returns can reach this list. All other conflicts raise.
        review = static_check(site, pre, self.c.mapper, self.record, mobile_session=self.mobile_session)
        if not self.mobile_session:
            for link, point, gap in review:
                require(any(name == link and math.dist(point, other) <= .001 and gap >= previous-.001
                            for name, other, previous in self.review), "new unreviewed gripper conflict")
        laser = nav.lidar(self.c)
        np.save(self.out/"confirm-lidar.npy", laser)
        rear = [self.distances() for _ in range(3)]
        save(self.out/"confirm-rear.json", rear)
        body, pose = pre["body"], np.array(pre["pose"])
        require(not any(np.array_equal(laser, old) for old in self.scans), "stale laser")
        limits, _ = workspace(body, pose, [*self.scans, laser], [*self.rear, *rear],
                              front_limit=site.get("stationary_front_limit_m"))
        lo, hi = np.array(limits).reshape(2, 3)
        before, after = np.array(site["verified_bounds_m"]).reshape(2, 3)
        require(np.all(lo <= before+1e-9) and np.all(hi >= after-1e-9), "aisle changed")
        scene = Scene(nav.world(laser, pose), site["verified_bounds_m"])
        check_path(scene, pose, [body], None, site["margin_m"]+site["braking_margin_m"], self.record)
        self.still()
        last = self.rows[-1]
        if (min(last["odom_ns"], last["imu_ns"]) <= max(self.reference.stamp, self.rows[-2]["imu_ns"])
                or abs(last["odom_ns"]-last["imu_ns"]) > 100_000_000):
            raise StationaryPause("No fresh final feedback")
        self.check_pose(last, site["stationary_noise"])
        if self.reference.observe(np.array(last["pose"]), last["odom_ns"])[3]:
            raise StationaryPause("Final odometry drifting")
        self.health(stationary(self.c.check_health(), self.c, allow_idle=True,
                               reference=self.reference, record=self.record))
        self.lease.available()
        self.fresh()
        (self.out/"site.yaml").write_text(yaml.safe_dump(site, sort_keys=False, allow_unicode=True))
        self.record("survey_confirmed", run=self.out.name)
