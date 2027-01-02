"""Reference capture, GPT alignment using 8088, timed single-arm commands using X1 SDK."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from math import dist, radians
import os
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep

import numpy as np

from grab_and_move.console_feedback import fresh_stamp, holding_opening
from grab_and_move.pick import PosePlanRejected
from grab_and_move.pick_confirmation import ConfirmationFree, ConfirmationPolicy, HumanConfirmation
from grab_and_move.pivot import J6_POUR_TILT_DEG, ArmModel, check, validate_motion, vector
from grab_and_move.pivot_control import TiltController, align, check_capture_pose, check_pose
from grab_and_move.pivot_gpt import PivotPlanner, Reference, View, reference_directory
from grab_and_move.prepare_pour import pour_targets, joint_degrees
from grab_and_move.test.live_pick import DEFAULT_CALIBRATION_DIR, load_calibration
from grab_and_move.test.live_round_trip import joint_arrival
from grab_and_move.test.pick_console import (BEFORE_CONTROL, REQUIRED, PickHTTP, check_calibration, check_pose_job,
                                            confirm_site_warnings, endpoint, healthy, opening, recover_pose_502,
                                            site_warnings, stationary, submit_pose, unchanged)
from robot.errors import ConsolePose502, RobotTimeout


def snapshot(images, status, side="left"):
    r = status["readings"]
    head = tuple(r["head"][k] for k in ("pitch", "yaw"))
    vector(head, 2)
    return View(images, endpoint(status, "left"), endpoint(status, "right"),
                head, r["lift"]["position"], joint_degrees(status, "left"), joint_degrees(status, "right"), side)


def verify_prepared(status, side="left"):
    targets = pour_targets(side)
    angles = {side: joint_degrees(status, side) for side in targets}
    arrived, error = joint_arrival(status, angles, targets, allow_pose=side)
    check(arrived, f"未确认准备倾倒姿态，检查任务结束后的反馈和双臂关节偏差（最大 {error:.2f}°）")
    check(holding_opening(opening(status, side), side, status)
          and status["readings"]["health"]["execution"].get("is_holding_object") is not False,
          "未确认指定爪持瓶")
    return error


def precheck(http, cal, *, prepared, side="left", confirmation: ConfirmationPolicy = HumanConfirmation(), carry=None):
    """Confirm only reported site warnings before taking control, then re-read the robot."""
    required = REQUIRED if prepared else BEFORE_CONTROL
    status = http.ready(required=required)
    warnings = site_warnings(status)
    for attempt in range(2):
        check(status.get("owned") is False, "请先释放控制权")
        stationary(status, cal, warnings=warnings, before_control=not prepared)
        if prepared:
            error = verify_prepared(status, side)
            if carry is not None:
                carry.console(status)
        if not warnings or attempt:
            break
        confirm_site_warnings(warnings, confirmation)
        if isinstance(confirmation, ConfirmationFree):
            print("免确认模式，跳过 verified 输入，重新核对设备状态。", flush=True)
        status = http.ready(required=required)
    if prepared:
        job = status["job"]
        print(f"上次任务 {job['kind']} {job['state']}，实测双臂准备姿态最大偏差 {error:.2f}°。", flush=True)
    return warnings


def capture_reference(http, cal, directory, arm="left"):
    warnings = precheck(http, cal, prepared=False)

    def guard(a, b):
        for status in (a, b):
            stationary(status, cal, warnings=warnings, before_control=True)
            check(status.get("owned") is False, "示教采集前请释放控制权")
        for side in ("left", "right"):
            check_pose(endpoint(a, side), endpoint(b, side), cal["tcp_offset_m"][side], .001, .3)
        check(abs(opening(a, arm)-opening(b, arm)) <= .01, "采集期间夹持变化")

    _, group, status = http.capture(1, guard=guard)
    snapshot(group, status, arm).save(directory, cal["id"])


class LiveDriver:
    def __init__(self, http, cal, arm, command, baseline, warnings, carry=None, side="left"):
        self.side, self.other = side, "right" if side == "left" else "left"
        self.http, self.cal, self.arm, self.command = http, cal, arm, command
        self.warnings = warnings
        self.anchor = baseline
        self.baseline = opening(baseline, self.side)
        self.carry = carry
        self.contact = False
        self.failed = Event()
        self.closed = False
        self.adjusting = False
        self.lock = Lock()
        self.error = None
        self.last_check = monotonic()
        self.observed = None
        self.frame_times = {}
        self._held(baseline)

    def _held(self, status):
        healthy(status, warnings=self.warnings)
        check(status.get("mine") is True, "控制权丢失")
        if not self.adjusting:
            check((status.get("job") or {}).get("state") not in ("pending", "running"),
                  "检测到其他控制台任务")
        if self.carry is not None:
            self.carry.console(status)
        value = opening(status, self.side)
        check(holding_opening(value, self.side, status) and abs(value-self.baseline) <= .04,
              "持瓶爪开度异常")
        contact = status["readings"]["health"]["execution"].get("is_holding_object")
        check(contact is not False and (not self.contact or contact is True), "持瓶反馈丢失")
        self.contact = self.contact or contact is True

    def stop(self):
        with self.lock:
            if not self.closed and not self.failed.is_set():
                self.failed.set()
                self.http._call("stop", {})

    def monitor(self, done):
        try:
            while not done.wait(.1):
                self._held(self.http.status())
                self.last_check = monotonic()
        except Exception as exc:
            self.error = exc
            self.stop()

    def active(self):
        check(not self.closed and self.http._token and not self.failed.is_set()
              and monotonic()-self.last_check < .5,
              f"倾倒监测中断，{self.error or '租约失效或状态超时'}")

    def _stationary(self, status):
        self.active()
        self._held(status)
        stationary(status, self.cal, warnings=self.warnings)
        r, initial = status["readings"], self.anchor["readings"]
        check_pose(endpoint(status, self.other), endpoint(self.anchor, self.other),
                   self.cal["tcp_offset_m"][self.other])
        for field in ("pitch", "yaw"):
            check(abs(r["head"][field]-initial["head"][field]) <= .01, "头部已移动")
        for field, keys in (("position", "xy"), ("orientation", "xyzw")):
            def base(readings):
                p = readings["odom"]["pose"]["pose"][field]
                return tuple(p[k] for k in keys)
            check(dist(base(r), base(initial)) <= .003, "底盘已移动")

    def capture(self, seq):
        def guard(a, b):
            self._stationary(a)
            self._stationary(b)
            unchanged(a, b, self.cal, warnings=self.warnings, held=(self.side,))
        self.captured = monotonic()
        _, images, self.observed = self.http.capture(seq, guard=guard)
        times = {name: frame.timestamp_s for name, frame in images.frames.items()}
        check(all(times[name] > stamp for name, stamp in self.frame_times.items()),
              "夹持估计需要新画面，相机时间戳未更新")
        self.frame_times = times
        return snapshot(images, self.observed, self.side)

    def recheck(self):
        status = self.http.ready(required=REQUIRED)
        self._stationary(status)
        unchanged(self.observed, status, self.cal, warnings=self.warnings, held=(self.side,))
        check(monotonic()-self.captured < 60., "视觉规划已过期")
        check_capture_pose(endpoint(status, self.side), endpoint(self.observed, self.side),
                           self.cal["tcp_offset_m"][self.side])
        return status

    def move(self, target):
        before = self.recheck()
        deadline = monotonic()+25.
        try:
            with self.lock:
                self.active()
                self.adjusting = True
                job_id = submit_pose(self.http, self.side, target)
        except ConsolePose502:
            # Never hold the emergency-stop lock during the read-only recovery.
            try:
                job_id = recover_pose_502(self.http, before, self.side, target, self.cal, self.warnings,
                                          self.active, self._held, deadline)
            except PosePlanRejected:
                self.adjusting = False
                raise
        previous = None
        cutoff = before["time"]
        while monotonic() < deadline:
            status = self.http.status()
            self.active()
            self._held(status)
            job = status.get("job") or {}
            job_id = job_id or job.get("id")
            check(job_id != (before.get("job") or {}).get("id"), "未确认新末端任务")
            check_pose_job(job, job_id, self.side)
            if job["state"] == "succeeded" and not status.get("arm_poll_paused"):
                status = self.http.ready(required=REQUIRED)
                current = status.get("job") or {}
                check_pose_job(current, job_id, self.side)
                stamps = [fresh_stamp(status, key) for key in (self.side+"_pose", self.side+"_joints", "health")]
                if (current["state"] == "succeeded" and current["finished"] >= before["time"]
                        and min(stamps) > max(current["finished"], cutoff)):
                    self._stationary(status)
                    actual = endpoint(status, self.side)
                    if previous is not None:
                        check_pose(actual, previous, self.cal["tcp_offset_m"][self.side], .001, .3,
                                   reason="任务完成后两次实测位姿未稳定")
                        self.adjusting = False
                        return actual, np.deg2rad(joint_degrees(status, self.side))
                    previous, cutoff = actual, max(stamps)
            sleep(.1)
        raise RobotTimeout("微调任务超时")

    def read_joints(self):
        result = self.arm.get_joint_states(timeout=.04)
        values = tuple(result.position)
        names = tuple(result.name)
        if names:
            check(names == tuple(f"{self.side}_arm_joint{i}" for i in range(1, 7)), "SDK 持瓶臂关节顺序不符")
        return tuple(vector(values, 6).tolist())

    def send(self, target):
        with self.lock:
            self.active()
            result = self.arm.set_joint_positions(self.command(positions=list(target)), timeout=.04)
            check(result.is_success is True, "SDK 拒绝关节指令")

    def measure(self, after_motion=False):
        deadline = monotonic()+3.
        cutoff = None
        while True:
            status = self.http.ready(required=REQUIRED)
            self.active()
            self._held(status)
            if not after_motion:
                break
            if cutoff is None:
                cutoff = status["time"]
            if (min(fresh_stamp(status, k) for k in (self.side+"_joints", self.side+"_pose", "health")) > cutoff
                    and status["readings"]["health"]["execution"]["arm_state_"+self.side] == "idle"
                    and max(map(abs, status["readings"][self.side+"_joints"]["velocity"])) < .05):
                break
            check(monotonic() < deadline, "旋转后未确认停稳")
            sleep(.05)
        self._stationary(status)
        q = self.read_joints()
        check(np.max(abs(np.deg2rad(joint_degrees(status, self.side))-q)) <= radians(.5),
              "SDK 和控制台关节反馈不符")
        return endpoint(status, self.side), q


@contextmanager
def monitored(http, cal, arm, command, *, warnings=frozenset(), carry=None, side="left"):
    # The driver owns emergency stop, including failures while a caller is idle.
    with http.control(motion=False, lease_timeout_s=4.):
        initial = http.ready(required=REQUIRED)
        stationary(initial, cal, warnings=warnings)
        driver = LiveDriver(http, cal, arm, command, initial, warnings, carry, side)
        done = Event()
        thread = Thread(target=driver.monitor, args=(done,), daemon=True)
        thread.start()
        try:
            yield driver
            driver.active()
        except BaseException:
            driver.stop()
            raise
        finally:
            done.set()
            thread.join()
            driver.closed = True


def calibration(path):
    cal = load_calibration(path)
    check_calibration(cal)
    return cal


DEFAULT_CAL = DEFAULT_CALIBRATION_DIR/"common.json"
DEFAULT_REFERENCE = reference_directory(DEFAULT_CALIBRATION_DIR, "left")


def measured_arm(driver, cal, side):
    head = driver.anchor["readings"]["head"]
    arm = ArmModel(vector(cal["neutral_origin_m"][side]), vector(cal["tcp_offset_m"][side]),
                   cal["lift_m"], (head["pitch"], head["yaw"]), side)
    driver.measure()
    return arm


def align_prepared(driver, planner, cal, *, side, approach_only):
    """Use the same measured starting pose and alignment loop on either lease."""
    verify_prepared(driver.anchor, side)
    arm = measured_arm(driver, cal, side)
    return align(driver, planner, arm, approach_only=approach_only), arm


@contextmanager
def open_pour(server, directory=None, *, client, model, calibration_path=DEFAULT_CAL,
              sdk_port=50051, side="left", approach_only=False, confirmation: ConfirmationPolicy = HumanConfirmation(),
              approach_output=None):
    """After preparation, yield a TiltController or just the final ApproachResult. No automatic return."""
    import grpc
    from x2robot import sdk

    check(approach_only or not isinstance(confirmation, ConfirmationFree), "免确认仅适用于 J6 粗调")
    cal = calibration(calibration_path)
    if directory is None:
        directory = reference_directory(DEFAULT_CALIBRATION_DIR, side)
    ref = Reference.load(directory, cal).for_arm(side)
    planner = PivotPlanner(client, model, ref, cal)
    http = PickHTTP(server)
    warnings = precheck(http, cal, prepared=True, side=side, confirmation=confirmation)
    with grpc.insecure_channel(f"{http.host}:{sdk_port}",
                               options=(("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0))) as channel:
        kind = sdk.SystemStub(channel).get_model_type(timeout=2.).model_type
        check(sdk.RobotModelType(kind).name == "EX001", "机型不匹配")
        stub = sdk.LeftArmControllerStub if side == "left" else sdk.RightArmControllerStub
        with monitored(http, cal, stub(channel), sdk.JointPositions,
                       warnings=warnings, side=side) as driver:
            result, arm = align_prepared(driver, planner, cal, side=side, approach_only=approach_only)
            if approach_output is not None:
                record = dict(host=http.host, side=side, calibration=cal["id"], head=arm.head,
                              warnings=sorted(warnings), joints_deg=result.joints_deg, rim_m=result.rim_m,
                              bottle=asdict(result.bottle))
                with approach_output.open("x", encoding="utf-8") as stream:
                    json.dump(record, stream, allow_nan=False)
            yield result if approach_only else TiltController(driver, arm, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--reference", type=Path, help="默认按持瓶臂选用 calibration/pour 或 calibration/pour_right")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--server", help="控制台 HOST:8088")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--approach-output", type=Path, help="为本轮串行倾倒保存持瓶几何和实测关节")
    parser.add_argument("--confirmation-mode", choices=("human", "free"), default="human",
                        help="J6 粗调时，free 表示现场已核实常驻误报，跳过 verified 输入，保留状态复核")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--tilt", nargs=2, type=float, action="append", metavar=("DEG", "DEG_PER_S"),
                        help="瓶身绝对倾角 30–90°，角速度 5–20°/s，可重复指定")
    motion.add_argument("--approach-only", action="store_true",
                        help=f"仅粗调至 J6 倾倒起点，按瓶身 {J6_POUR_TILT_DEG}° 预测出液位置，不执行倾倒")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读复核准备姿态、健康和持瓶反馈，不接管或调用 GPT")
    mode.add_argument("--capture", action="store_true", help="只读记录参考位姿和四图")
    mode.add_argument("--execute", action="store_true", help="确认持瓶爪持瓶、全程净空、急停值守，立即执行")
    args = parser.parse_args(argv)
    if args.approach_output and not (args.execute and args.approach_only):
        parser.error("--approach-output 需要 --approach-only --execute")
    if args.reference is None:
        args.reference = reference_directory(DEFAULT_CALIBRATION_DIR, args.arm)
    if args.confirmation_mode == "free" and not (args.execute and args.approach_only):
        parser.error("--confirmation-mode free 仅适用于 --approach-only --execute")
    if (args.check or args.capture or args.execute) and not args.server:
        parser.error("检查、采集或执行需要 --server")
    if (args.capture or args.check) and (args.tilt or args.approach_only):
        parser.error("只读模式不接受 --tilt 或 --approach-only")
    if args.capture and args.reference.exists():
        parser.error("采集请用 --reference 指定新目录，避免覆盖已有参考")
    if args.execute and not (args.tilt or args.approach_only):
        parser.error("执行需要指定 --approach-only 或 --tilt")
    if args.execute and not (args.model and os.getenv("OPENAI_API_KEY")):
        parser.error("执行需要 --model 或 OPENAI_MODEL，以及 OPENAI_API_KEY")
    for command in args.tilt or ():
        validate_motion(*command)
    cal = calibration(args.calibration)
    if args.check:
        Reference.load(args.reference, cal).for_arm(args.arm)
        precheck(PickHTTP(args.server), cal, prepared=True, side=args.arm)
        print("准备姿态只读检查通过。未申请控制权、调用 GPT 或验证旋转轨迹。")
    elif args.capture:
        capture_reference(PickHTTP(args.server), cal, args.reference, args.arm)
        print("已记录参考，请补充 reference.json 的 bottle 字段")
    elif args.execute:
        from openai import OpenAI
        confirmation = ConfirmationFree() if args.confirmation_mode == "free" else HumanConfirmation()
        with OpenAI(timeout=40., max_retries=0) as client, open_pour(
                args.server, args.reference, client=client, model=args.model, calibration_path=args.calibration,
                side=args.arm, approach_only=args.approach_only, confirmation=confirmation,
                approach_output=args.approach_output) as ctrl:
            if args.approach_only:
                p = ctrl.preview
                error = np.subtract(p.pour_lip_m, ctrl.rim_m)*1000
                print(f"[approach] J6 起点几何预检通过，粗调 {ctrl.moves} 步，当前估算瓶身倾角 {ctrl.angle_deg:.2f}°，"
                      f"持瓶臂实测 {ctrl.pose}。\n固定 J1–J5，预测 J6 {p.start_j6_deg:.2f}° → {p.end_j6_deg:.2f}°"
                      f" 时瓶身倾角 {p.pour_tilt_deg}°，瓶口最低点距筒口中心水平 {np.linalg.norm(error[:2]):.2f} mm，"
                      f"高 {error[2]:.2f} mm。原位结束，未执行倾倒，未验证液流。", flush=True)
                return
            b = ctrl.pivot.bottle
            print("本次夹持轴向距离 (mm)", round(b.grip_to_mouth_m*1000, 2),
                  "末端系偏心 (mm)", np.round(np.array(b.lateral_local_m)*1000, 2),
                  "末端系瓶轴", np.round(b.axis_local, 5), flush=True)
            print("支点持瓶臂零位系 (m)", ctrl.pivot.point, "各段预计秒数", ctrl.preflight(args.tilt), flush=True)
            for angle, speed in args.tilt:
                print(ctrl.tilt_to(angle, speed), flush=True)
    elif not args.tilt and not args.approach_only:
        view = View.load(args.reference, cal)
        print("离线视觉参考检查通过，未验证瓶身几何或运动。", args.reference)
        print(view.left, view.right)
        print({k: v.shape for k, v in view.images.frames.items()})
    else:
        ref = Reference.load(args.reference, cal).for_arm(args.arm)
        print("仅离线检查参考与输入，未连接设备或调用 GPT。先验估算示教倾角", ref.bottle.angle(ref.view.pose),
              f"仅预备 J6 倾倒，预计出液倾角 {J6_POUR_TILT_DEG}°" if args.approach_only else args.tilt)


if __name__ == "__main__":
    main()
