"""Exclusive onboard console lease. No homing, recovery or takeover."""
from http.client import HTTPConnection
import json
import threading
import time


class ConsoleLease:
    def __init__(self, host, port, record):
        self.host, self.port, self.record = host, port, record
        self.token = None
        self.last = 0.
        self.done = threading.Event()
        self.worker = None
        self.before_acquire = None

    def call(self, path, post=False):
        conn = HTTPConnection(self.host, self.port, timeout=2)
        try:
            headers = {"Content-Type": "application/json"}
            if self.token:
                headers["x-control-token"] = self.token
            conn.request("POST" if post else "GET", "/api/"+path,
                         body=b"{}" if post else None, headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Console {path} returned {response.status}")
            result = json.load(response)
            if result.get("error") or result.get("ok") is False:
                raise RuntimeError(f"Console {path} rejected")
            return result
        finally:
            conn.close()

    def available(self):
        # A read-only status query wakes consoles that pause telemetry when idle.
        # Never POST, acquire, or clear a fault while waiting for fresh data.
        previous = None
        stable = 0
        for attempt in range(9):
            status = self.call("status")
            if (status.get("owned") is not False or status.get("estopped") is not False
                    or status.get("fault") or status.get("recovery_only")
                    or status.get("drive", {}).get("active")
                    or (status.get("job") or {}).get("state") in ("pending", "running")):
                raise RuntimeError("Console busy, estopped, faulted or already owned")
            paused = status.get("telemetry_paused") is True
            connected = status.get("connected") is True
            if attempt == 0 and not paused:
                if not connected:
                    raise RuntimeError("Console offline")
                return
            stamp = status.get("sample_time")
            if type(stamp) not in (float, int) or not 0 < stamp < float("inf"):
                raise RuntimeError("Missing console sample timestamp")
            if previous is not None and stamp < previous:
                raise RuntimeError("Console timestamp reversed")
            if paused or not connected or status.get("errors"):
                stable = 0
            elif previous is not None and stamp > previous:
                stable += 1
                if stable >= 2:
                    self.record("console_telemetry_ready", sample_time=stamp)
                    return
            previous = stamp
            if not attempt:
                self.record("console_telemetry_paused", sample_time=stamp)
            time.sleep(.4)
        raise RuntimeError("Console telemetry did not resume with fresh feedback")

    def __enter__(self):
        self.available()
        if self.before_acquire is not None:
            self.before_acquire()
        result = self.call("control/acquire", True)
        self.token = result.get("token")
        if not self.token:
            raise RuntimeError("No control token")
        try:
            if result.get("recovery_only"):
                raise RuntimeError("Recovery-only lease")
            self.pulse()
            controllers = self.call("controllers")
            self.record("controllers", controllers=controllers)
            required = ["lift_absolute_movej_controller"] + [
                f"{side}_{kind}_controller" for side in ("left", "right")
                for kind in ("arm_joint", "gripper")]
            if any(controllers.get(name) != "active" for name in required):
                raise RuntimeError("Inactive SDK controller")
            self.worker = threading.Thread(target=self.heartbeat, daemon=True)
            self.worker.start()
            return self
        except BaseException:
            self.release()
            raise

    def pulse(self):
        self.call("control/heartbeat", True)
        self.last = time.monotonic()

    def heartbeat(self):
        while not self.done.wait(2):
            try:
                self.pulse()
            except Exception as exc:
                self.done.set()
                self.record("lease_failure", error=str(exc))
                return

    def check(self):
        if not self.token or self.done.is_set() or time.monotonic()-self.last > 4:
            raise RuntimeError("Lost console lease")

    def release(self):
        self.done.set()
        if self.worker:
            self.worker.join(3)
        if self.token:
            try:
                self.call("control/release", True)
            finally:
                self.token = None

    def __exit__(self, *args):
        self.release()
