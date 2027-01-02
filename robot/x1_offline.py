"""Offline read-only adapter for archived Quantum X1 device samples.

One archived polling round (the format recorded by the field snapshot tooling)
is adapted into public ``RobotFeedback`` without any SDK, socket or hardware
access. Live sessions must use a real backend; this module only analyzes
samples that were already collected.

- Joints, grippers and lift are extracted from the full joint message by
  name, so the order of names in the message never matters.
- Arm poses come from an injected forward-kinematics callable computing the
  inner grasp pad center under ``chassis_base_link``. The adapter validates
  the result instead of trusting the SDK's neutral-frame end-effector pose.
- Original warnings (motor status timeouts, unmapped component faults,
  missing device timestamps), unknown gripper contact and the sampling time
  source of every device are kept on the result. Sample times are host
  receive times from the archive; device stamps, when present, are preserved
  as provenance but never used for synchronization. Component keys listed in
  ``AdapterLimits.benign_component_faults`` report ``OK`` health while the
  raw error stays in the warnings; devices in ``accepted_missing_health``
  (the lift has no component report) may be accepted likewise. The defaults
  are strict.
- A round is rejected when a trustworthy pose cannot be established (missing,
  out-of-range or contradictory readings, invalid kinematics output) or when
  the samples are stale or in the future. Host receive skew is rejected by
  default and can be advisory when each sample's age is checked. Idle arm states
  are never treated as measured standstill, and missing health is never
  filled with simulated values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import atan2, cos, isfinite, sin, sqrt
from types import MappingProxyType
from typing import cast

from ._checks import index, text
from .feedback import (
    ArmState,
    BaseState,
    Contact,
    GripperState,
    HeadState,
    Health,
    LiftState,
    RobotFeedback,
)
from .types import Arm, JointPositions, Pose, Vector3

PinchPose = Callable[[Arm, JointPositions, float], tuple[Vector3, tuple[float, float, float, float]]]

# Path joint limits and gripper range mirrored from
# 872abfb:exp/grasp/x1_real_kinematics.py. Offline reference values only.
REFERENCE_JOINT_LOWER = (-2.70, -0.002, -2.76, -1.53, -1.36, -1.71)
REFERENCE_JOINT_UPPER = (2.70, 3.36, 0.002, 1.53, 1.36, 1.71)
REFERENCE_GRIPPER_RANGE = (0.0, 1.48)

ARMS: tuple[Arm, Arm] = ("left", "right")
_COMPONENT_DEVICES = (
    ("left_arm", "left_arm"), ("right_arm", "right_arm"),
    ("left_gripper", "left_gripper"), ("right_gripper", "right_gripper"),
    ("chassis", "base"), ("head", "head"),
)
_ERROR_KEYS = (
    "left_arm_motor", "right_arm_motor", "left_gripper_motor", "right_gripper_motor",
    "lift_motor", "head_motor", "global_position", "relative_position",
)


@dataclass(frozen=True)
class AdapterLimits:
    """Tolerances for one offline adapter. Values come from the deployment or test."""

    sync_tolerance_s: float
    joint_tolerance_rad: float
    lift_tolerance_m: float
    joint_lower: tuple[float, ...]
    joint_upper: tuple[float, ...]
    gripper_min_rad: float
    gripper_max_rad: float
    max_age_s: float | None = None
    benign_component_faults: tuple[str, ...] = ()
    accepted_missing_health: tuple[str, ...] = ()
    sync_warning_only: bool = False
    split_base_reads: bool = False

    def __post_init__(self) -> None:
        if type(self.sync_warning_only) is not bool:
            raise ValueError("Expected boolean sync_warning_only")
        if type(self.split_base_reads) is not bool:
            raise ValueError("Expected boolean split_base_reads")
        for name, value in (("sync_tolerance_s", self.sync_tolerance_s),
                            ("joint_tolerance_rad", self.joint_tolerance_rad),
                            ("lift_tolerance_m", self.lift_tolerance_m)):
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f"Expected nonnegative {name}")
        for name, bounds in (("joint_lower", self.joint_lower), ("joint_upper", self.joint_upper)):
            if not isinstance(bounds, tuple) or len(bounds) != 6:
                raise ValueError(f"Expected six {name} bounds")
            for value in bounds:
                if type(value) not in (float, int) or not isfinite(value):
                    raise ValueError(f"Expected finite {name} bounds")
        if not (self.gripper_min_rad < self.gripper_max_rad):
            raise ValueError("Expected ordered gripper range")
        if self.max_age_s is not None and (type(self.max_age_s) not in (float, int)
                                           or not isfinite(self.max_age_s)
                                           or self.max_age_s < 0):
            raise ValueError("Expected nonnegative max_age_s")
        for name, keys in (("benign_component_faults", self.benign_component_faults),
                           ("accepted_missing_health", self.accepted_missing_health)):
            if not isinstance(keys, tuple) or \
                    any(not isinstance(key, str) or not key.strip() for key in keys):
                raise ValueError(f"Expected {name} keys")


@dataclass(frozen=True)
class LiftPair:
    """Host receive times and heights from the two independent SDK reads."""

    joint_m: float
    lift_m: float
    joint_received_s: float
    lift_received_s: float

    @property
    def skew_ms(self) -> float:
        return abs(self.lift_received_s - self.joint_received_s) * 1000


@dataclass(frozen=True)
class OfflineFeedback:
    """Adapted round. Rejections mean no usable feedback was produced."""

    feedback: RobotFeedback | None
    rejections: tuple[str, ...]
    warnings: tuple[str, ...]
    time_sources: Mapping[str, str]
    lift_pair: LiftPair | None = None
    cached: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name, values in (("rejections", self.rejections), ("warnings", self.warnings)):
            if not isinstance(values, tuple) or any(not isinstance(v, str) or not v.strip()
                                                    for v in values):
                raise ValueError(f"Expected immutable {name} text")
        if self.feedback is not None and self.rejections:
            raise ValueError("Rejected rounds must not carry feedback")
        if not isinstance(self.time_sources, Mapping):
            raise TypeError("Expected time source provenance")
        if not isinstance(self.cached, frozenset) or \
                any(not isinstance(name, str) for name in self.cached):
            raise ValueError("Expected frozenset of cached source names")

    @property
    def usable(self) -> bool:
        return self.feedback is not None


class X1OfflineAdapter:
    """Adapt one archived read-only polling round into public feedback."""

    def __init__(self, pinch_pose: PinchPose, limits: AdapterLimits) -> None:
        self._pinch_pose = pinch_pose
        self._limits = limits

    def adapt(self, round_data: Mapping[str, object], session_id: str, sample_seq: int, *,
              now_s: float | None = None) -> OfflineFeedback:
        text(session_id, "session_id")
        index(sample_seq, "sample_seq")
        if not isinstance(round_data, Mapping):
            raise TypeError("Expected a mapping of device samples")
        if now_s is not None and (type(now_s) not in (float, int) or not isfinite(now_s)):
            raise ValueError("Expected finite now_s")
        warnings: set[str] = set()
        rejections: set[str] = set()
        sources: dict[str, str] = {}
        times: dict[str, float] = {}
        cached_names: set[str] = set()

        def sample(name: str, *, required: bool) -> Mapping | None:
            device_entry = round_data.get(name)
            if device_entry is None:
                if required:
                    rejections.add(f"missing_{name}_sample")
                return None
            if not isinstance(device_entry, Mapping):
                raise TypeError(f"Malformed {name} sample")
            if device_entry.get("cached") is True:
                cached_names.add(name)
            msg = device_entry.get("msg")
            if not isinstance(msg, Mapping):
                raise TypeError(f"Malformed {name} message")
            received = device_entry.get("received")
            if not isinstance(received, (int, float)) or not isfinite(received):
                rejections.add(f"missing_sample_time:{name}")
                return msg
            started = device_entry.get("start")
            if started is not None and (not isinstance(started, (int, float))
                                        or not isfinite(started) or started > received + 1e-6):
                rejections.add(f"invalid_sample_time:{name}")
            times[name] = float(received)
            sources[name] = "device" if _has_device_stamp(msg) else "host_receive"
            return msg

        joints = sample("joints", required=True)
        status = sample("start", required=True)
        head = sample("head", required=True)
        lift_entry = sample("lift", required=False)
        odom = sample("odom", required=False)
        side_joints = {side: sample(f"{side}_joints", required=False) for side in ARMS}

        # Full joint message: extract every needed value by name.
        readings: dict[str, float] = {}
        velocities: dict[str, float] = {}
        if joints is not None:
            names, positions = joints.get("name"), joints.get("position")
            if not (isinstance(names, list) and isinstance(positions, list)
                    and len(names) == len(positions)
                    and all(isinstance(n, str) and n.strip() for n in names)):
                rejections.add("joint_name_mismatch")
            elif len(set(names)) != len(names):
                rejections.add("duplicate_joint_names")
            else:
                if any(type(p) not in (int, float) or not isfinite(p) for p in positions):
                    rejections.add("non_finite_joint_reading")
                else:
                    readings = dict(zip(names, positions))
                raw_velocities = joints.get("velocity")
                if raw_velocities is not None:
                    if not isinstance(raw_velocities, list) or len(raw_velocities) != len(names):
                        rejections.add("joint_velocity_mismatch")
                    elif any(type(v) not in (int, float) or not isfinite(v)
                             for v in raw_velocities):
                        rejections.add("non_finite_joint_reading")
                    else:
                        velocities = dict(zip(names, raw_velocities))
            if joints.get("header") is None:
                warnings.add("joints message has no device timestamp")

        # Arms by joint name, in the message's own order.
        arms: dict[Arm, tuple[JointPositions, JointPositions | None]] = {}
        for side in ARMS:
            joint_names = [f"{side}_arm_joint{i}" for i in range(1, 7)]
            if any(name not in readings for name in joint_names):
                rejections.add(f"missing_arm_joints:{side}")
                continue
            q = cast(JointPositions,
                     tuple(float(readings[name]) for name in joint_names))
            for lower, upper, value in zip(self._limits.joint_lower,
                                           self._limits.joint_upper, q):
                if not (lower <= value <= upper):
                    rejections.add(f"joint_out_of_range:{side}")
                    break
            vel = cast(JointPositions,
                       tuple(float(velocities[name]) for name in joint_names)) if velocities else None
            arms[side] = (q, vel)

        # Per-arm samples only corroborate the atomic full message.
        for side, entry in side_joints.items():
            if entry is None or side not in arms:
                continue
            names, positions = entry.get("name"), entry.get("position")
            if not (isinstance(names, list) and isinstance(positions, list)
                    and len(names) == len(positions)
                    and all(isinstance(n, str) for n in names)
                    and len(set(names)) == len(names)
                    and all(type(p) in (int, float) and isfinite(p) for p in positions)):
                warnings.add(f"malformed {side}_joints sample")
                continue
            per_side = dict(zip(names, positions))
            expected = [f"{side}_arm_joint{i}" for i in range(1, 7)]
            if any(name not in per_side for name in expected):
                warnings.add(f"{side}_joints sample does not cover all arm joints")
                continue
            if any(abs(a - float(per_side[name])) > self._limits.joint_tolerance_rad
                   for name, a in zip(expected, arms[side][0])):
                rejections.add(f"contradictory_arm_joints:{side}")

        # Lift height feeds the kinematics of both arms.
        lift_joint = readings.get("lift_joint")
        lift_position = None
        if lift_entry is not None:
            measured = lift_entry.get("position")
            if measured is None or type(measured) not in (int, float) or not isfinite(measured):
                rejections.add("non_finite_lift_reading")
            else:
                lift_position = float(measured)
        lift_pair = None
        if lift_joint is None and lift_position is None:
            rejections.add("missing_lift_reading")
        elif lift_joint is not None and lift_position is not None:
            if "joints" in times and "lift" in times:
                lift_pair = LiftPair(lift_joint, lift_position, times["joints"], times["lift"])
            if abs(lift_joint - lift_position) > self._limits.lift_tolerance_m:
                rejections.add("contradictory_lift_readings")
        lift_m = lift_joint if lift_joint is not None else lift_position

        # Grippers: raw opening as reported, contact only from the holding flag.
        gripper_openings: dict[Arm, float] = {}
        for side in ARMS:
            name = f"{side}_arm_gripper"
            if name not in readings:
                rejections.add(f"missing_gripper_reading:{side}")
                continue
            opening = float(readings[name])
            if not (self._limits.gripper_min_rad <= opening <= self._limits.gripper_max_rad):
                warnings.add(f"{side} gripper opening {opening} rad outside "
                             f"[{self._limits.gripper_min_rad}, {self._limits.gripper_max_rad}]")
            gripper_openings[side] = opening
        execution = _nested(status, "execution")
        holding = execution.get("is_holding_object")
        contact: Contact = "UNKNOWN"
        if holding is True:
            contact = "CANDIDATE"
        elif holding is False:
            contact = "NONE"
        else:
            warnings.add("is_holding_object missing")
        if execution.get("gripper_force") is None:
            warnings.add("gripper_force missing")

        # Health only from measured component reports; unreported stays UNKNOWN.
        # Keys listed as benign keep the raw report as a warning and do not block.
        # Devices listed as accepted_missing_health may have no component report.
        safety = _nested(status, "safety")
        component = _nested(safety, "component_health")
        health_by_device: dict[str, Health] = {"lift": "UNKNOWN"}
        for key, device in _COMPONENT_DEVICES:
            component_value = component.get(key)
            if component_value == "ok" or (component_value == "error"
                                           and key in self._limits.benign_component_faults):
                health_by_device[device] = "OK"
                if component_value == "error":
                    warnings.add(f"component_health: {key}=error (known benign)")
            elif component_value == "error":
                health_by_device[device] = "FAULT"
            elif component_value is None and device in self._limits.accepted_missing_health:
                health_by_device[device] = "OK"
                warnings.add(f"component_health: {key} unreported (accepted)")
            else:
                health_by_device[device] = "UNKNOWN"
                if component_value is not None:
                    warnings.add(f"component_health: {key}={component_value}")
        if "lift" in self._limits.accepted_missing_health:
            health_by_device["lift"] = "OK"
            warnings.add("lift: no component_health entry (accepted)")
        for key, value in component.items():
            if key not in dict(_COMPONENT_DEVICES) and value != "ok":
                suffix = " (known benign)" if key in self._limits.benign_component_faults else ""
                warnings.add(f"component_health: {key}={value}{suffix}")
        emergency = safety.get("emergency_stop_active") is True
        if emergency:
            warnings.add("emergency_stop_active")
        fault_alerts = safety.get("fault_alerts")
        if isinstance(fault_alerts, list) and fault_alerts:
            warnings.add(f"fault_alerts: {len(fault_alerts)} active")
        health = _nested(status, "health")
        active_errors = health.get("active_error_count")
        if active_errors:
            warnings.add(f"active_error_count: {active_errors}")

        # General supervision keeps the ambiguous vendor flags unknown (see
        # docs/x1-device.md). Route execution also checks the raw pair alongside
        # map pose or odometry. A partial or malformed pair cannot authorize a route.
        motion = _nested(status, "motion")
        base_moving = base_navigating = None
        energy = _nested(status, "energy")
        # Match ChassisConsole's checks even when a site allows component
        # warnings elsewhere. Charging only prevents actual chassis travel.
        route_safe = (
            safety.get("emergency_stop_active") is False and fault_alerts == [] and active_errors == 0
            and all(component.get(k) == "ok" for k in ("chassis", "head", "left_arm", "right_arm"))
            and energy.get("has_power_fault") is False
            and not motion.get("is_path_blocked") and not motion.get("blocked_reason")
            and all(execution.get(f"arm_state_{side}") == "idle" for side in ("left", "right"))
        )
        for field in ("is_moving", "is_navigating"):
            motion_value = motion.get(field)
            if motion_value is True:
                warnings.add(f"base reports {field} (ignored)")
            elif motion_value is not None and type(motion_value) is not bool:
                warnings.add(f"unexpected motion.{field} value")
        odometry = None
        base_time = times.get("start")
        if odom is None:
            warnings.add("odometry missing")
        else:
            try:
                pose_msg = odom["pose"]["pose"]
                x, y = pose_msg["position"]["x"], pose_msg["position"]["y"]
                quat = pose_msg["orientation"]
                yaw = atan2(2 * (quat["w"] * quat["z"] + quat["x"] * quat["y"]),
                            1 - 2 * (quat["y"] ** 2 + quat["z"] ** 2))
                if all(type(v) in (int, float) and isfinite(v) for v in (x, y, yaw)):
                    odometry = (float(x), float(y), float(yaw))
                else:
                    warnings.add("non-finite odometry")
            except (KeyError, TypeError):
                warnings.add("unusable odometry sample")
            base_time = times.get("odom", base_time)

        # Head pose is required; nothing can be filled in when it is absent.
        head_yaw = head_pitch = None
        if head is not None:
            head_yaw, head_pitch = head.get("yaw"), head.get("pitch")
        if head_yaw is None or head_pitch is None:
            rejections.add("missing_head_reading")
        elif any(type(v) not in (int, float) or not isfinite(v)
                 for v in (head_yaw, head_pitch)):
            rejections.add("non_finite_head_reading")
            head_yaw = head_pitch = None

        # Preserve original error reports from the archive.
        for key in _ERROR_KEYS:
            report = round_data.get(key)
            if isinstance(report, Mapping) and isinstance(report.get("error"), str) \
                    and report["error"].strip():
                warnings.add(f"{key}: {report['error']}")

        # Injected forward kinematics under chassis_base_link.
        poses: dict[Arm, Pose] = {}
        if lift_m is not None:
            for side, (q, _velocities) in arms.items():
                try:
                    position, quaternion = self._pinch_pose(side, q, lift_m)
                    poses[side] = Pose(position, quaternion)
                except Exception:  # noqa: BLE001 - injected kinematics may reject any input
                    rejections.add(f"invalid_pinch_pose:{side}")

        # Synchronization uses host receive times; device clocks stay unverified.
        # Cached entries only fill in devices the round did not read: they are
        # exempt from sync, age and future checks and reported as a warning.
        if times:
            fresh_times = {name: value for name, value in times.items()
                           if name not in cached_names}
            if fresh_times:
                span = max(fresh_times.values()) - min(fresh_times.values())
                if span > self._limits.sync_tolerance_s:
                    if not (self._limits.sync_warning_only and now_s is not None
                            and self._limits.max_age_s is not None):
                        rejections.add("sampling_out_of_sync")
                    warnings.add(f"sample span {span:.3f}s exceeds "
                                 f"{self._limits.sync_tolerance_s}s tolerance")
                if now_s is not None:
                    if max(fresh_times.values()) > now_s:
                        rejections.add("future_sample")
                    if self._limits.max_age_s is not None and \
                            any(t < now_s - self._limits.max_age_s
                                for t in fresh_times.values()):
                        rejections.add("stale_sample")
            if cached_names:
                warnings.add("cached readings: " + ", ".join(sorted(cached_names)))

        device_sources = {
            "left_arm": sources.get("joints", "missing"),
            "right_arm": sources.get("joints", "missing"),
            "left_gripper": sources.get("joints", "missing"),
            "right_gripper": sources.get("joints", "missing"),
            "lift": sources.get("joints" if lift_joint is not None else "lift", "missing"),
            "base": sources.get("odom", sources.get("start", "missing")),
            "head": sources.get("head", "missing"),
        }
        result = OfflineFeedback(
            None, tuple(sorted(rejections)), tuple(sorted(warnings)),
            MappingProxyType(device_sources), lift_pair, frozenset(cached_names),
        )
        if rejections:
            return result

        assert joints is not None and status is not None and head is not None
        assert head_yaw is not None and head_pitch is not None and lift_m is not None
        joints_time = times["joints"]
        overall: Health = "UNKNOWN"
        if emergency or "FAULT" in health_by_device.values():
            overall = "FAULT"
        elif all(v == "OK" for v in health_by_device.values()):
            overall = "OK"
        feedback = RobotFeedback(
            session_id=session_id,
            sample_seq=sample_seq,
            sampled_at_s=joints_time,
            arms={
                side: ArmState(
                    q, poses[side], velocities,
                    sampled_at_s=joints_time, is_moving=None,
                    health=health_by_device[f"{side}_arm"],
                ) for side, (q, velocities) in arms.items()
            },
            grippers={
                side: GripperState(
                    gripper_openings[side], contact,
                    sampled_at_s=joints_time, is_moving=None,
                    health=health_by_device[f"{side}_gripper"],
                ) for side in ("left", "right")
            },
            lift=LiftState(
                lift_m, sampled_at_s=times.get("joints" if lift_joint is not None else "lift",
                                               joints_time), is_moving=None,
                health=health_by_device["lift"],
            ),
            base=BaseState(
                base_navigating, odometry,
                sampled_at_s=base_time if base_time is not None else joints_time,
                is_moving=base_moving, health=health_by_device["base"],
                route_status_at_s=None if "start" in cached_names else times["start"],
                route_safe=route_safe,
                velocity_ready=route_safe and energy.get("is_charging") is False,
                route_flags=(motion["is_moving"], motion["is_navigating"])
                if all(type(motion.get(k)) is bool for k in ("is_moving", "is_navigating")) else None,
            ),
            head=HeadState(
                head_yaw, head_pitch,
                sampled_at_s=times["head"], is_moving=None, health=health_by_device["head"],
            ),
            health=overall,
        )
        return OfflineFeedback(feedback, (), tuple(sorted(warnings)),
                               MappingProxyType(device_sources), lift_pair,
                               frozenset(cached_names))


def _has_device_stamp(msg: Mapping) -> bool:
    header = msg.get("header")
    if not isinstance(header, Mapping):
        return False
    stamp = header.get("stamp")
    if not isinstance(stamp, Mapping):
        return False
    sec = stamp.get("sec")
    if not isinstance(sec, (int, float)) or isinstance(sec, bool):
        return False
    return isfinite(sec)


def _nested(msg: Mapping | None, key: str) -> Mapping:
    if msg is None:
        return {}
    value = msg.get(key)
    return value if isinstance(value, Mapping) else {}


_Row = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
_IDENTITY: _Row = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_GRASP_CENTER_M = (0.150, 0.0, -0.010)


def _rotation(axis: str, angle: float) -> _Row:
    c, s = cos(angle), sin(angle)
    if axis == "z":
        return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    if axis == "y":
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _matmul(a: _Row, b: _Row) -> _Row:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )  # type: ignore[return-value]


def _apply(rot: _Row, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(rot[i][k] * v[k] for k in range(3)) for i in range(3))  # type: ignore[return-value]


def _shift(rot: _Row, pos: tuple[float, float, float], delta: tuple[float, float, float],
           delta_rot: _Row = _IDENTITY) -> tuple[_Row, tuple[float, float, float]]:
    shifted = cast(tuple[float, float, float],
                   tuple(p + d for p, d in zip(pos, _apply(rot, delta))))
    return _matmul(rot, delta_rot), shifted


def _quat_xyzw(rot: _Row) -> tuple[float, float, float, float]:
    trace = rot[0][0] + rot[1][1] + rot[2][2]
    if trace > 0:
        s = sqrt(trace + 1.0) * 2
        return ((rot[2][1] - rot[1][2]) / s, (rot[0][2] - rot[2][0]) / s,
                (rot[1][0] - rot[0][1]) / s, s / 4)
    if rot[0][0] > rot[1][1] and rot[0][0] > rot[2][2]:
        s = sqrt(1.0 + rot[0][0] - rot[1][1] - rot[2][2]) * 2
        return (s / 4, (rot[0][1] + rot[1][0]) / s, (rot[0][2] + rot[2][0]) / s,
                (rot[2][1] - rot[1][2]) / s)
    if rot[1][1] > rot[2][2]:
        s = sqrt(1.0 + rot[1][1] - rot[0][0] - rot[2][2]) * 2
        return ((rot[0][1] + rot[1][0]) / s, s / 4, (rot[1][2] + rot[2][1]) / s,
                (rot[0][2] - rot[2][0]) / s)
    s = sqrt(1.0 + rot[2][2] - rot[0][0] - rot[1][1]) * 2
    return ((rot[0][2] + rot[2][0]) / s, (rot[1][2] + rot[2][1]) / s, s / 4,
            (rot[1][0] - rot[0][1]) / s)


def reference_pinch_pose(side: Arm, q: JointPositions, lift_m: float
                         ) -> tuple[Vector3, tuple[float, float, float, float]]:
    """Pinch center under chassis_base_link, mirrored from the team's kinematics.

    Chain parameters follow ``872abfb:exp/grasp/x1_real_kinematics.py``. This is
    an offline reference only; it is not a calibration and was not verified on
    the real robot.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Invalid arm side: {side}")
    if not isinstance(q, tuple) or len(q) != 6 or any(type(v) not in (int, float) or not isfinite(v)
                                                    for v in q):
        raise ValueError("Expected six finite joint positions")
    if type(lift_m) not in (int, float) or not isfinite(lift_m):
        raise ValueError("Expected finite lift height")
    y0 = 0.266 if side == "left" else -0.266
    rot, pos = _IDENTITY, (-0.0385, 0.0, 0.360 + float(lift_m))
    for delta, axis, angle in (
        ((0.2305, y0, 0.0), "", 0.0),
        ((0.0, 0.0, 0.0613), "z", q[0]),
        ((0.025, 0.0, 0.0542), "y", q[1]),
        ((-0.260, 0.0, 0.0), "y", q[2]),
        ((0.2315, 0.0, 0.075), "y", q[3]),
        ((0.0825, 0.0, 0.085), "z", q[4]),
        ((0.0395, 0.0, -0.0945), "x", q[5]),
    ):
        rot, pos = _shift(rot, pos, delta, _IDENTITY if axis == "" else _rotation(axis, angle))
    pinch = cast(Vector3, tuple(p + d for p, d in zip(pos, _apply(rot, _GRASP_CENTER_M))))
    return pinch, _quat_xyzw(rot)
