"""真机底盘测试共用的控制台接口，负责定位 RPC、状态读取和里程计停稳检查。"""

import json
from math import atan2, hypot, isfinite

from grab_and_move.console_feedback import TelemetryUnavailable
from grab_and_move.pour_console import PourConsole
from grab_and_move.route_execution import wait_stationary
from grab_and_move.routes import BaseGoal
from robot.errors import RobotError


class HeartbeatTimeout(TimeoutError):
    """Only a timed-out heartbeat, never a denial or a read-only failure."""


class ChassisConsole(PourConsole):
    def heartbeat(self, *, timeout_s):
        self.heartbeat_pending = True
        try:
            reply = super().heartbeat(timeout_s=timeout_s)
        except TimeoutError as exc:
            raise HeartbeatTimeout(f"控制台 control/heartbeat 超时（{timeout_s:g} 秒）") from exc
        if (not isinstance(reply, dict) or reply.get("error") or reply.get("errors")
                or any(reply[k] is not True for k in ("ok", "success", "is_success", "mine") if k in reply)):
            raise RobotError("控制台拒绝心跳，禁止续跑")
        self.heartbeat_pending = False
        return reply

    def report(self, message):
        print(message, flush=True)

    def authorize_drive(self):
        """Standalone trials rely on the console lease. A staged runtime also checks its grant."""
        if not self._token:
            raise RobotError("底盘未取得控制权")

    def rpc(self, key, *, timeout_s=1., **data):
        return self._call("rpc", {"key": key, "data": data}, timeout_s=timeout_s)

    def check_load(self, execution):
        if execution["is_holding_object"] is True:
            raise RobotError("空爪模式检测到持物")

    def motion_flags(self, *, for_drive=True):
        state = json.loads(self.rpc("RobotStatus/GetRobotStatus")["json"])
        safety, motion, execution = state["safety"], state["motion"], state["execution"]
        components = safety["component_health"]
        # Same EX001 component policy as live_move. Live faults always abort.
        if (safety["emergency_stop_active"] is not False or safety["fault_alerts"]
                or state["health"]["active_error_count"] != 0
                or any(components.get(k) != "ok" for k in ("chassis", "head", "left_arm", "right_arm"))
                or state["energy"]["has_power_fault"] is not False
                or any(execution["arm_state_" + side] != "idle" for side in ("left", "right"))
                or motion.get("is_path_blocked") or motion.get("blocked_reason")):
            raise RobotError("底盘、负载、健康或避障检查未通过")
        if for_drive and state["energy"].get("is_charging") is not False:
            raise RobotError("正在充电或充电状态未知，禁止底盘行驶")
        flags = motion["is_moving"], motion["is_navigating"]
        if any(type(f) is not bool for f in flags):
            raise RobotError("运动状态未知")
        self.check_load(execution)
        return flags

    def feedback(self, *, for_drive=True):
        status = self.status()
        if (status.get("connected") is not True or status.get("telemetry_paused")
                or status["drive"].get("enabled") is not False
                or (status.get("job") or {}).get("state") in ("running", "pending")):
            raise RobotError("控制台不就绪")
        flags = self.motion_flags(for_drive=for_drive)
        odom = self.rpc("ChassisController/GetOdometry")
        try:
            stamp = odom["header"]["stamp"]
            ts = stamp["sec"] + stamp["nanosec"] * 1e-9
            pose = odom["pose"]["pose"]
            x, y = pose["position"]["x"], pose["position"]["y"]
            a, b, c, d = (pose["orientation"][k] for k in "xyzw")
            age = status["time"] - ts
        except (KeyError, TypeError) as exc:
            raise TelemetryUnavailable("里程计反馈缺失") from exc
        if (odom["header"].get("frame_id") != "odom" or not all(map(isfinite, (x, y, age)))
                or not .98 <= hypot(a, b, c, d) <= 1.02):
            raise RobotError("里程计坐标系或位姿无效")
        if abs(age) > .5:
            raise TelemetryUnavailable(f"里程计反馈过期（帧龄 {age:.3f} 秒）")
        yaw = atan2(2*(d*c+a*b), 1-2*(b*b+c*c))
        return ts, BaseGoal(x, y, yaw), flags

    def stationary(self, *, for_drive=True):
        """定位启动前和断流时也能用里程计独立确认停稳。"""
        stamp = None

        def read():
            nonlocal stamp
            ts, pose, (moving, navigating) = self.feedback(for_drive=for_drive)
            if navigating:
                raise RobotError("底盘已有导航任务")
            if stamp is not None and not 0 < ts-stamp < 1:
                raise RobotError("停稳检查期间里程计时间戳未递增或断帧")
            stamp = ts
            return pose, moving

        end = wait_stationary(read)
        return stamp, end
