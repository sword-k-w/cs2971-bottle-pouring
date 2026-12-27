"""Keep one exclusive base reservation across stationary console handoffs."""

from contextlib import contextmanager
from threading import get_ident

from .errors import RobotError
from .x1_runtime import _Robot


class X1Route:
    """Only the owner may change leases. The independent stop may run on another thread."""

    def __init__(self, devices):
        if not isinstance(devices, _Robot) or devices.phase not in ("grasp", "reset"):
            raise RobotError("requires_x1_route_stage")
        self.devices = devices
        self.runtime = devices._runtime
        self.connection = self.runtime._connection
        self.session = self.runtime._session
        self.ctx = None
        self.owned = True

    @contextmanager
    def reserve(self, *, timeout_s):
        obs = self.devices.get_observation(required=(), timeout_s=1.)
        control = self.runtime._control_manager
        with control.lock:
            self.session.check()
            ctx = self.devices.create_action_context(observation_id=obs.observation_id,
                                                     capture_seq=obs.capture_seq, timeout_s=timeout_s)
            error = control.check(self.devices._grant, ctx, "base", submit=True)
            if error:
                raise RobotError(error.code)
            control.dispatch(ctx)
            self.ctx = ctx
            self.owner = get_ident()
        try:
            yield self
            self.authorize()
        except BaseException:
            self.runtime.stop(reason="route_failed")
            raise
        finally:
            self.ctx = None
            control.complete(ctx)

    def _check(self):
        if self.ctx is None or self.owner != get_ident():
            raise RobotError("inactive_route")
        self.runtime._action_remaining(self.ctx)

    def authorize(self):
        self._check()
        if not self.owned:
            raise RobotError("route_without_control")

    def authorize_drive(self):
        self.authorize()
        report = self.runtime.latest_sample
        state = report.feedback if report is not None else None
        if (state is None or state.session_id != self.devices.session_id or state.health != "OK"
                or not state.base.velocity_ready or state.base.odometry is None
                or state.base.route_motion[0] is None or state.base.route_motion[1] is not False):
            raise RobotError("unverified_velocity_feedback")

    def change(self, *, acquire, timeout_s):
        self._check()
        operation = self.connection.acquire_route if acquire else self.connection.release_route
        self.session.route_handoff(self.ctx, acquire=acquire, change=lambda: operation(timeout_s))
        self.owned = acquire
        self._check()

    def request(self, path, body, timeout_s):
        if path == "stop":
            if self.ctx is None or not self.owned:
                raise RobotError("inactive_route")
            return self.connection.route_request(path, body, timeout_s)
        self._check()
        if path == "control/heartbeat" or (body and body.get("key") == "Navigation/StartLocalization"):
            self.authorize()
        reply = self.connection.route_request(path, body, timeout_s)
        self._check()
        return reply
