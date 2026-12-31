"""移动前后与倒液姿态共用的 8088 HTTP 客户端，无 SDK 连接。"""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
import logging
from math import radians
from time import monotonic, sleep
from urllib.parse import urlsplit

from robot.errors import RobotError, RobotTimeout, TransientReadError

from .console_feedback import fresh_stamp


class JointJobConflict(RobotError):
    """The console explicitly rejected submission with HTTP 409."""


class ConsoleHTTPError(RobotError):
    """Expose the status code without including credentials or response bodies."""

    def __init__(self, operation, status):
        super().__init__(f"控制台 {operation} HTTP {status}")
        self.operation = operation
        self.status = status


class ControlLost(RobotError):
    """查询状态时发现本会话不再持有控制权。"""


class ModeFeedbackTimeout(RobotTimeout):
    """Only the manipulator mode was unavailable in the final status snapshot."""


class ReleaseDenied(ConsoleHTTPError):
    """释放返回 403。由姿态联测核对最后已应答的任务，其余调用方仍按异常处理。"""

    def __init__(self, job_id, prior):
        super().__init__("control/release", 403)
        self.job_id = job_id
        self.prior = prior


class PourConsole:
    # 部分总控适配器由外层维护租约，不初始化独立 HTTP 会话。
    heartbeat_pending = False

    def __init__(self, server: str, console_port: int | None = None):
        address = urlsplit(server if "://" in server else "//" + server)
        if not address.hostname or address.scheme not in ("", "http", "x2"):
            raise ValueError("需要控制台主机名或 HOST:PORT")
        self.host = address.hostname
        # Accept the previous SDK CLI syntax, but never open a gRPC connection.
        self.port = console_port if console_port is not None else (
            8088 if address.port in (None, 50051) or address.scheme == "x2" else address.port
        )
        if not 1 <= self.port <= 65535:
            raise ValueError("控制台端口无效")
        self._token = None
        self._submitted_job_id = None
        self._next_pulse = 0.

    def _call(self, path, body=None, *, timeout_s=1.):
        conn = HTTPConnection(self.host, self.port, timeout=timeout_s)
        operation = body.get("key", path) if path == "rpc" and isinstance(body, dict) else path
        feedback = (path == "status" and body is None) or (
            path == "rpc" and operation in ("RobotStatus/GetRobotStatus", "ChassisController/GetOdometry"))
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["x-control-token"] = self._token
        try:
            payload = None if body is None else json.dumps(body, allow_nan=False).encode()
            conn.request("GET" if body is None else "POST", "/api/" + path, payload, headers)
            response = conn.getresponse()
            if path == "joints" and response.status == 409:
                raise JointJobConflict("控制台关节任务冲突 HTTP 409")
            if not 200 <= response.status < 300:
                if feedback and response.status in (502, 503, 504):
                    raise TransientReadError(f"控制台 {operation} HTTP {response.status}")
                raise ConsoleHTTPError(operation, response.status)
            data = json.load(response)
            if not isinstance(data, dict) or data.get("error") or data.get("ok") is False:
                raise RobotError(f"控制台拒绝 {path}")
            return data
        except (TimeoutError, ConnectionError) as exc:
            if feedback:
                raise TransientReadError(f"控制台 {operation} 通信失败，{exc}") from exc
            if isinstance(exc, TimeoutError):
                raise TimeoutError(f"控制台 {operation} 超时（{timeout_s:g} 秒）") from exc
            raise
        finally:
            conn.close()

    def heartbeat(self, *, timeout_s):
        reply = self._call("control/heartbeat", {}, timeout_s=timeout_s)
        # 显式心跳也推迟下一次自动心跳。总控禁用自动心跳时保留 inf。
        self._next_pulse = max(self._next_pulse, monotonic()+1.)
        return reply

    def status(self, *, lift=False):
        # Every motion wait polls this endpoint at 0.2 s intervals.
        # 心跳结果未确认时，故障清理也只能查状态，不能隐式补发。
        if self._token and not self.heartbeat_pending and monotonic() >= self._next_pulse:
            self.heartbeat(timeout_s=1.)
        status = self._call("status?page=lift-head" if lift else "status?page=arms")
        if self._token and status.get("mine") is not True:
            raise ControlLost("控制台控制权已丢失")
        if (status.get("estopped") is not False or status.get("fault")
                or status.get("recovery_only") or (status.get("drive") or {}).get("active")):
            raise RobotError("控制台急停、故障、恢复模式或底盘正在驾驶")
        return status

    def ready(self, *, required=(), optional=()):
        """唤醒遥测。各通道异步刷新，等到同一份状态中的指定读数都有效。"""
        deadline = monotonic() + (5. if required or optional else 3.)
        # 仅访问 arms 页时，空闲后的升降读数可能一直停留在旧缓存。
        need_lift = "lift" in required or "lift" in optional
        lift = need_lift
        while True:
            status = self.status(lift=True) if lift else self.status()
            lift = need_lift and not lift
            expired = monotonic() >= deadline
            if status.get("connected") is True and not status.get("telemetry_paused"):
                pending = []
                mode_error = None
                for key in (*required, *optional):
                    if key.endswith("_joints") and status.get("arm_poll_paused"):
                        pending.append(key)
                        continue
                    try:
                        fresh_stamp(status, key)
                    except RobotError as exc:
                        pending.append(key)
                        if key == "mode":
                            mode_error = exc
                if not pending:
                    return status
                # 只缺一类反馈时直接唤醒对应页面，同时缺两类时沿用上面的交替轮询。
                if pending == ["lift"]:
                    lift = True
                elif all(key == "mode" or key.endswith(("_grip", "_joints")) for key in pending):
                    lift = False
                if expired:
                    missing = [key for key in pending if key in required]
                    if missing == ["mode"] and mode_error is not None:
                        raise ModeFeedbackTimeout(f"等待控制台反馈超时，{mode_error}") from mode_error
                    if missing:
                        raise RobotTimeout(f"等待控制台反馈超时，缺失或过期项 {', '.join(missing)}")
                    return status
            elif expired:
                raise RobotError("控制台未连接或遥测暂停")
            sleep(.2)

    @contextmanager
    def control(self, *, motion=True, lease_timeout_s=None):
        """非运动配置请求只归还控制权，避免出错时触发全机停止。"""
        if self._token:
            raise RobotError("控制台会话已启动")
        status = self.ready()
        if (status.get("owned") is not False
                or (status.get("job") or {}).get("state") in ("pending", "running")):
            raise RobotError("控制台已被占用或有未完成任务")
        lease_timeout = lease_timeout_s if lease_timeout_s is not None else (1. if motion else 5.)
        reply = self._call("control/acquire", {}, timeout_s=lease_timeout)
        token = reply.get("token")
        if not isinstance(token, str) or not token:
            raise RobotError("未取得控制台令牌")
        self._token = token
        self._next_pulse = 0.
        self.heartbeat_pending = False
        self._submitted_job_id = None
        prior = None
        try:
            if reply.get("recovery_only"):
                raise RobotError("控制台仅允许恢复")
            yield
        except BaseException as exc:
            prior = exc
            # Includes Ctrl+C and ambiguous POST timeouts. Never retry a motion.
            if motion:
                try:
                    self._call("stop", {})
                except Exception:
                    logging.exception("控制台停止请求失败，请现场核实")
            raise
        finally:
            try:
                self._call("control/release", {}, timeout_s=lease_timeout)
            except ConsoleHTTPError as release:
                if release.status != 403:
                    raise
                # 不能让清理阶段的 403 掩盖急停、夹持异常、任务失败、人工中止等。
                if prior is not None and not (
                        isinstance(prior, (ControlLost, TransientReadError))
                        or (isinstance(prior, ConsoleHTTPError) and prior.status == 403
                            and prior.operation == "control/heartbeat")):
                    logging.warning("归还控制权时另有异常，%s，保留原故障", release)
                    raise prior from release
                raise ReleaseDenied(self._submitted_job_id, prior) from release
            finally:
                self._token = None
                self._submitted_job_id = None

    def _submit_job(self, path, body):
        if not self._token:
            raise RobotError("尚未取得控制台控制权")
        self._submitted_job_id = None  # 新请求应答不明时不能使用上一条任务。
        reply = self._call(path, body)
        job = reply.get("job", reply)
        self._submitted_job_id = reply.get("job_id") or (job.get("id") if isinstance(job, dict) else job)
        return self._submitted_job_id

    def joints(self, side, target, speed):
        return self._submit_job("joints", {"side": side, "targets": [list(target)], "speed": speed})

    def joint_home(self, side):
        """与网页 jointHome 一致，单臂六关节回零，面板默认 5°/s。"""
        if side not in ("right", "left"):
            raise ValueError("无效的回零侧")
        return self._submit_job("joints", {
            "sides": [side], "targets": [[0.] * 6], "speed": radians(5.),
        })

    def lift(self, height_m: float):
        """控制台升降绝对高度，面板默认 5 cm/s。"""
        if not 0. <= height_m <= .78:
            raise ValueError("升降目标超出控制台范围")
        return self._submit_job("lift", {"target": height_m, "speed": .05})
