"""Offline adapter tests on synthetic samples. No live data, SDK, sockets or calibration."""

import unittest
from dataclasses import replace

from robot.x1_offline import (
    REFERENCE_GRIPPER_RANGE,
    REFERENCE_JOINT_LOWER,
    REFERENCE_JOINT_UPPER,
    AdapterLimits,
    X1OfflineAdapter,
    reference_pinch_pose,
)

ARM_SIDES = ("left", "right")
JOINT_NAMES = (
    ["left_arm_gripper"] + [f"left_arm_joint{i}" for i in range(1, 7)]
    + ["lift_joint"] + ["right_arm_gripper"] + [f"right_arm_joint{i}" for i in range(1, 7)]
    + ["left_wheel_joint", "right_wheel_joint", "head_pitch_joint", "head_yaw_joint"]
)
# Within the reference path limits, including the J3 zero zone (upper bound 0.002).
LEFT_POSITIONS = (0.01, 0.02, -0.005, 0.03, 0.04, 0.05)
RIGHT_POSITIONS = (0.11, 0.12, -0.015, 0.13, 0.14, 0.15)
ZERO_VELOCITIES = [0.0] * 19

LIMITS = AdapterLimits(
    sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
)
STALE_LIMITS = AdapterLimits(
    sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
    max_age_s=5.0,
)


def synthetic_pinch(side, q, lift_m):
    """Deterministic kinematics so tests can assert joint order and lift linkage."""
    y = 0.266 if side == "left" else -0.266
    return (0.4 + q[1] + lift_m, y + q[0], 0.9 + q[2]), (0.0, 0.0, 0.0, 1.0)


def status_msg(**overrides):
    msg = {
        "execution": {"is_holding_object": None, "arm_state_left": "idle",
                      "arm_state_right": "idle", "gripper_force": None},
        "health": {"active_error_count": 0},
        "motion": {"is_moving": False, "is_navigating": False},
        "safety": {
            "component_health": {key: "ok" for key in (
                "body", "chassis", "head", "left_arm", "right_arm",
                "left_gripper", "right_gripper")},
            "emergency_stop_active": False,
            "fault_alerts": [],
        },
    }
    msg.update(overrides)
    return msg


def joints_msg(names=JOINT_NAMES, positions=None, velocities=None):
    positions = [0.1, *LEFT_POSITIONS, 0.78, 0.1, *RIGHT_POSITIONS, 0, 0, 0, 0] \
        if positions is None else list(positions)
    return {
        "header": None,
        "name": list(names),
        "position": positions,
        "velocity": list(velocities) if velocities is not None else ZERO_VELOCITIES,
    }


def odom_msg(x=0.5, y=0.0, z_quat=0.0, w_quat=1.0):
    return {
        "header": {"stamp": {"sec": 1000, "nanosec": 0}},
        "pose": {"pose": {
            "position": {"x": x, "y": y, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": z_quat, "w": w_quat},
        }},
    }


def device(msg, at):
    return {"start": at - 0.005, "received": at, "ms": 5.0, "msg": msg}


def side_joints_msg(side, positions):
    return {"header": None, "name": [f"{side}_arm_joint{i}" for i in range(1, 7)],
            "position": list(positions), "velocity": [0.0] * 6}


def make_round(t=100.0, **extra):
    data = {
        "start": device(status_msg(), t - 0.02),
        "joints": device(joints_msg(), t),
        "head": device({"pitch": 0.0, "yaw": 0.0}, t + 0.01),
        "lift": device({"position": 0.78}, t + 0.02),
        "odom": device(odom_msg(), t + 0.03),
    }
    data.update(extra)
    return data


def adapt(round_data, *, now_s=None, pinch_pose=synthetic_pinch, limits=LIMITS):
    return X1OfflineAdapter(pinch_pose, limits).adapt(round_data, "offline-test", 3, now_s=now_s)


class AdapterLimitsTests(unittest.TestCase):
    def test_invalid_limits_rejected(self):
        base = {
            "sync_tolerance_s": 1.0, "joint_tolerance_rad": 0.01, "lift_tolerance_m": 0.005,
            "joint_lower": REFERENCE_JOINT_LOWER, "joint_upper": REFERENCE_JOINT_UPPER,
            "gripper_min_rad": 0.0, "gripper_max_rad": 1.48,
        }
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "sync_tolerance_s": -1})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "joint_lower": (-2.7, 0.0, -2.7)})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "joint_upper": (1.0, "high", 2.0, 3.0, 4.0, 5.0)})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "gripper_min_rad": 1.5})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "max_age_s": -0.1})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "benign_component_faults": ["body"]})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "benign_component_faults": ("",)})
        with self.assertRaises(ValueError):
            AdapterLimits(**{**base, "accepted_missing_health": "lift"})


class AdapterTests(unittest.TestCase):
    def test_vendor_motion_flags_are_ignored_but_reported(self):
        start = device(status_msg(motion={"is_moving": True, "is_navigating": True}), 99.98)
        result = adapt(make_round(start=start))
        self.assertTrue(result.usable)
        self.assertIsNone(result.feedback.base.is_moving)
        self.assertIsNone(result.feedback.base.is_navigating)
        self.assertEqual(result.feedback.base.route_motion, (True, True))
        self.assertIn("base reports is_moving (ignored)", result.warnings)
        self.assertIn("base reports is_navigating (ignored)", result.warnings)

    def test_usable_round_maps_every_field(self):
        result = adapt(make_round())
        self.assertTrue(result.usable)
        self.assertEqual(result.rejections, ())
        feedback = result.feedback
        self.assertEqual(feedback.session_id, "offline-test")
        self.assertEqual(feedback.sample_seq, 3)
        # Joint names select both arms regardless of message layout.
        self.assertEqual(feedback.arms["left"].positions_rad, LEFT_POSITIONS)
        self.assertEqual(feedback.arms["right"].positions_rad, RIGHT_POSITIONS)
        self.assertEqual(feedback.arms["left"].velocities_rad_s, (0,) * 6)
        # Injected kinematics receives the named order and the lift height.
        self.assertEqual(feedback.arms["left"].tcp_pose.position_m,
                         (0.4 + 0.02 + 0.78, 0.266 + 0.01, 0.9 - 0.005))
        self.assertEqual(feedback.arms["right"].tcp_pose.position_m,
                         (0.4 + 0.12 + 0.78, -0.266 + 0.11, 0.9 - 0.015))
        # Lift from the joint name, gripper opening as reported, contact unknown.
        self.assertEqual(feedback.lift.height_m, 0.78)
        self.assertEqual(feedback.grippers["left"].opening_rad, 0.1)
        self.assertEqual(feedback.grippers["left"].contact, "UNKNOWN")
        # Vendor motion flags are not trusted for gating: the base stays
        # unknown and only odometry anchors it (see docs/x1-device.md).
        self.assertIsNone(feedback.base.is_moving)
        self.assertIsNone(feedback.base.is_navigating)
        self.assertEqual(feedback.base.odometry, (0.5, 0.0, 0.0))
        # Lift health is never reported by the archive schema.
        self.assertEqual(feedback.lift.health, "UNKNOWN")
        self.assertEqual(feedback.health, "UNKNOWN")
        # Unknown motion never establishes measured movement.
        self.assertIsNone(feedback.arms["left"].is_moving)
        self.assertIsNone(feedback.grippers["right"].is_moving)
        self.assertTrue(feedback.stationary)
        # Host receive time anchors the atomic joint sample.
        self.assertEqual(feedback.sampled_at_s, 100.0)
        self.assertEqual(result.time_sources["left_arm"], "host_receive")
        self.assertEqual(result.time_sources["base"], "device")
        self.assertEqual(result.time_sources["head"], "host_receive")

    def test_permuted_joint_names_keep_the_named_order(self):
        calls = []

        def recording_pinch(side, q, lift_m):
            calls.append((side, q, lift_m))
            return synthetic_pinch(side, q, lift_m)

        names = list(JOINT_NAMES)
        positions = joints_msg()["position"]
        velocities = ZERO_VELOCITIES
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(
            names=names[::-1], positions=positions[::-1], velocities=velocities[::-1])
        result = adapt(round_data, pinch_pose=recording_pinch)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.arms["left"].positions_rad, LEFT_POSITIONS)
        self.assertEqual(result.feedback.arms["right"].positions_rad, RIGHT_POSITIONS)
        self.assertEqual(calls[0], ("left", LEFT_POSITIONS, 0.78))
        self.assertEqual(calls[1], ("right", RIGHT_POSITIONS, 0.78))

    def test_lift_linkage_reaches_both_arms(self):
        seen = []

        def recording_pinch(side, q, lift_m):
            seen.append(lift_m)
            return synthetic_pinch(side, q, lift_m)

        round_data = make_round()
        msg = joints_msg(positions=[0.1, *LEFT_POSITIONS, 0.9, 0.1, *RIGHT_POSITIONS,
                                    0, 0, 0, 0])
        round_data["joints"]["msg"] = msg
        round_data["lift"]["msg"] = {"position": 0.9}
        result = adapt(round_data, pinch_pose=recording_pinch)
        self.assertTrue(result.usable)
        self.assertEqual(seen, [0.9, 0.9])
        self.assertEqual(result.feedback.lift.height_m, 0.9)
        self.assertEqual(result.feedback.arms["left"].tcp_pose.position_m[0],
                         0.4 + 0.02 + 0.9)

    def test_lift_from_device_message_when_joint_name_absent(self):
        names = [n for n in JOINT_NAMES if n != "lift_joint"]
        positions = joints_msg()["position"][:7] + joints_msg()["position"][8:]
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(
            names=names, positions=positions, velocities=[0.0] * 18)
        result = adapt(round_data)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.lift.height_m, 0.78)
        self.assertEqual(result.time_sources["lift"], "host_receive")

    def test_contradictory_lift_readings_rejected(self):
        round_data = make_round()
        round_data["lift"]["msg"] = {"position": 0.79}
        result = adapt(round_data)
        self.assertFalse(result.usable)
        self.assertIn("contradictory_lift_readings", result.rejections)

    def test_missing_samples_rejected(self):
        self.assertIn("missing_joints_sample", adapt(make_round(joints=None)).rejections)
        self.assertIn("missing_start_sample", adapt(make_round(start=None)).rejections)
        self.assertIn("missing_head_sample", adapt(make_round(head=None)).rejections)

    def test_missing_joint_and_lift_rejected(self):
        names = [n for n in JOINT_NAMES if n != "left_arm_joint3"]
        positions = joints_msg()["position"][:3] + joints_msg()["position"][4:]
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(
            names=names, positions=positions, velocities=[0.0] * 18)
        result = adapt(round_data)
        self.assertIn("missing_arm_joints:left", result.rejections)
        self.assertIsNone(result.feedback)

    def test_missing_gripper_joint_rejected(self):
        names = [n for n in JOINT_NAMES if n != "right_arm_gripper"]
        positions = joints_msg()["position"][:8] + joints_msg()["position"][9:]
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(
            names=names, positions=positions, velocities=[0.0] * 18)
        self.assertIn("missing_gripper_reading:right", adapt(round_data).rejections)

    def test_missing_lift_reading_rejected(self):
        names = [n for n in JOINT_NAMES if n != "lift_joint"]
        positions = joints_msg()["position"][:7] + joints_msg()["position"][8:]
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(
            names=names, positions=positions, velocities=[0.0] * 18)
        round_data["lift"] = None
        self.assertIn("missing_lift_reading", adapt(round_data).rejections)

    def test_missing_head_reading_rejected(self):
        round_data = make_round()
        round_data["head"]["msg"] = {"pitch": 0.0}
        self.assertIn("missing_head_reading", adapt(round_data).rejections)
        round_data["head"]["msg"] = {"yaw": 0.0, "pitch": float("nan")}
        self.assertIn("non_finite_head_reading", adapt(round_data).rejections)

    def test_out_of_sync_samples_rejected(self):
        result = adapt(make_round(head=device({"pitch": 0.0, "yaw": 0.0}, 105.0)))
        self.assertIn("sampling_out_of_sync", result.rejections)
        self.assertIsNone(result.feedback)
        self.assertTrue(any("span" in warning for warning in result.warnings))

    def test_skew_is_advisory_only_with_per_reading_age_check(self):
        data = make_round(head=device({"pitch": 0.0, "yaw": 0.0}, 101.5))
        limits = replace(LIMITS, sync_warning_only=True)
        self.assertIn("sampling_out_of_sync", adapt(data, limits=limits, now_s=101.6).rejections)
        limits = replace(limits, max_age_s=2.0)
        self.assertIn("sampling_out_of_sync", adapt(data, limits=limits).rejections)
        self.assertTrue(adapt(data, limits=limits, now_s=101.6).usable)
        self.assertIn("future_sample", adapt(data, limits=limits, now_s=101.4).rejections)
        self.assertIn("stale_sample", adapt(data, limits=limits, now_s=102.0).rejections)

    def test_untimed_sample_rejected(self):
        round_data = make_round()
        entry = round_data["joints"]
        round_data["joints"] = {"msg": entry["msg"]}
        self.assertIn("missing_sample_time:joints", adapt(round_data).rejections)

    def test_stale_and_future_samples_rejected(self):
        result = adapt(make_round(), now_s=200.0, limits=STALE_LIMITS)
        self.assertIn("stale_sample", result.rejections)
        self.assertIn("future_sample", adapt(make_round(t=100.0), now_s=99.0).rejections)

    def test_out_of_range_joint_rejected(self):
        positions = joints_msg()["position"]
        positions[2] = 4.0  # left_arm_joint2 above the reference upper bound
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(positions=positions)
        self.assertIn("joint_out_of_range:left", adapt(round_data).rejections)

    def test_invalid_pinch_pose_rejected(self):
        def bad_position(side, q, lift_m):
            return (0.0, 0.0, float("nan")), (0.0, 0.0, 0.0, 1.0)

        def bad_quaternion(side, q, lift_m):
            return (0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)

        def raising(side, q, lift_m):
            raise ValueError("kinematics failed")

        for pinch_pose in (bad_position, bad_quaternion, raising):
            self.assertIn("invalid_pinch_pose:left",
                          adapt(make_round(), pinch_pose=pinch_pose).rejections)

    def test_contradictory_per_arm_sample_rejected(self):
        round_data = make_round()
        round_data["left_joints"] = device(
            side_joints_msg("left", tuple(v + 0.5 for v in LEFT_POSITIONS)), 100.04)
        self.assertIn("contradictory_arm_joints:left", adapt(round_data).rejections)
        round_data["left_joints"] = device(
            side_joints_msg("left", LEFT_POSITIONS), 100.04)
        self.assertTrue(adapt(round_data).usable)

    def test_warnings_and_fault_health_preserved(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "body": "error",
                                      "left_gripper": "error", "right_gripper": "error"}
        safety["emergency_stop_active"] = True
        safety["fault_alerts"] = ["alert"]
        round_data = make_round(
            start=device(status_msg(safety=safety,
                                    health={"active_error_count": 1}), 99.98),
            left_arm_motor={"error": "DEADLINE_EXCEEDED"},
            global_position={"error": "DEADLINE_EXCEEDED"},
        )
        result = adapt(round_data)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.health, "FAULT")
        self.assertEqual(result.feedback.grippers["left"].health, "FAULT")
        self.assertEqual(result.feedback.base.health, "OK")
        for warning in (
            "left_arm_motor: DEADLINE_EXCEEDED", "global_position: DEADLINE_EXCEEDED",
            "component_health: body=error", "emergency_stop_active",
            "fault_alerts: 1 active", "active_error_count: 1",
            "is_holding_object missing", "gripper_force missing",
            "joints message has no device timestamp",
        ):
            self.assertIn(warning, result.warnings)

    def test_unreported_component_health_stays_unknown(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {k: v for k, v in safety["component_health"].items()
                                      if k != "left_arm"}
        round_data = make_round(start=device(status_msg(safety=safety), 99.98))
        result = adapt(round_data)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.arms["left"].health, "UNKNOWN")
        self.assertEqual(result.feedback.health, "UNKNOWN")

    def test_benign_component_faults_do_not_block(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "body": "error",
                                      "left_gripper": "error", "right_gripper": "error"}
        round_data = make_round(start=device(status_msg(safety=safety), 99.98))
        benign = AdapterLimits(
            sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
            joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
            gripper_min_rad=REFERENCE_GRIPPER_RANGE[0],
            gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
            benign_component_faults=("body", "left_gripper", "right_gripper"),
        )
        result = adapt(round_data, limits=benign)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.grippers["left"].health, "OK")
        self.assertEqual(result.feedback.grippers["right"].health, "OK")
        self.assertIn("component_health: left_gripper=error (known benign)", result.warnings)
        self.assertIn("component_health: body=error (known benign)", result.warnings)
        # The default stays strict: the same round reports FAULT grippers.
        self.assertEqual(adapt(round_data).feedback.grippers["left"].health, "FAULT")

    def test_accepted_missing_health_ok_with_warning(self):
        accepting = AdapterLimits(
            sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
            joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
            gripper_min_rad=REFERENCE_GRIPPER_RANGE[0],
            gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
            accepted_missing_health=("lift",),
        )
        result = adapt(make_round(), limits=accepting)
        self.assertTrue(result.usable)
        self.assertEqual(result.feedback.lift.health, "OK")
        self.assertEqual(result.feedback.health, "OK")
        self.assertIn("lift: no component_health entry (accepted)", result.warnings)

    def test_holding_flag_maps_contact(self):
        round_data = make_round()
        execution = status_msg()["execution"]
        round_data["start"]["msg"] = status_msg(
            execution={**execution, "is_holding_object": True})
        self.assertEqual(adapt(round_data).feedback.grippers["left"].contact, "CANDIDATE")
        round_data["start"]["msg"] = status_msg(
            execution={**execution, "is_holding_object": False})
        self.assertEqual(adapt(round_data).feedback.grippers["left"].contact, "NONE")

    def test_gripper_opening_out_of_range_warns(self):
        positions = joints_msg()["position"]
        positions[0] = 5.0
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(positions=positions)
        result = adapt(round_data)
        self.assertTrue(result.usable)
        self.assertTrue(any("left gripper opening 5.0 rad" in warning
                            for warning in result.warnings))

    def test_missing_odometry_stays_absent(self):
        result = adapt(make_round(odom=None))
        self.assertTrue(result.usable)
        self.assertIsNone(result.feedback.base.odometry)
        self.assertIn("odometry missing", result.warnings)
        self.assertEqual(result.time_sources["base"], "host_receive")

    def test_duplicate_and_mismatched_joint_names_rejected(self):
        names = list(JOINT_NAMES)
        names[3] = names[2]
        round_data = make_round()
        round_data["joints"]["msg"] = joints_msg(names=names)
        self.assertIn("duplicate_joint_names", adapt(round_data).rejections)
        round_data["joints"]["msg"] = joints_msg(names=JOINT_NAMES,
                                                 positions=joints_msg()["position"][:-1])
        self.assertIn("joint_name_mismatch", adapt(round_data).rejections)
        round_data["joints"]["msg"] = joints_msg(
            names=JOINT_NAMES, velocities=[0.0] * 18)
        self.assertIn("joint_velocity_mismatch", adapt(round_data).rejections)

    def test_malformed_structure_raises(self):
        with self.assertRaises(TypeError):
            adapt("not a mapping")
        with self.assertRaises(TypeError):
            adapt(make_round(joints=["msg"]))
        with self.assertRaises(TypeError):
            adapt(make_round(start={"received": 1.0}))
        with self.assertRaises(ValueError):
            adapt(make_round(), now_s=float("nan"))

    def test_cached_entries_are_exempt_from_sync_and_stale(self):
        data = make_round(99.5)
        old = make_round(90.0)
        for name in ("joints", "lift", "head"):
            data[name] = {**old[name], "cached": True}
        result = adapt(data, now_s=100.5, limits=STALE_LIMITS)
        self.assertTrue(result.usable)
        self.assertEqual(result.cached, frozenset({"joints", "lift", "head"}))
        self.assertIn("cached readings: head, joints, lift", result.warnings)
        self.assertEqual(result.time_sources["base"], "device")

    def test_fresh_entries_keep_stale_rejection(self):
        result = adapt(make_round(95.0), now_s=100.5, limits=STALE_LIMITS)
        self.assertIn("stale_sample", result.rejections)


class ReferenceKinematicsTests(unittest.TestCase):
    def test_zero_joints_match_the_analytic_chain(self):
        position, quaternion = reference_pinch_pose("left", (0,) * 6, 0.78)
        for value, expected in zip(position, (0.4605, 0.266, 1.311)):
            self.assertAlmostEqual(value, expected, places=12)
        self.assertEqual(quaternion, (0.0, 0.0, 0.0, 1.0))
        position, _ = reference_pinch_pose("right", (0,) * 6, 0.78)
        for value, expected in zip(position, (0.4605, -0.266, 1.311)):
            self.assertAlmostEqual(value, expected, places=12)

    def test_rotated_joints_keep_unit_quaternions(self):
        for q in ((0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
                  (0.0, -0.3, 0.4, -0.2, 0.1, 0.2)):
            position, quaternion = reference_pinch_pose("left", q, 0.6)
            self.assertAlmostEqual(sum(v * v for v in quaternion), 1.0)
            self.assertEqual(len(position), 3)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            reference_pinch_pose("middle", (0,) * 6, 0.78)
        with self.assertRaises(ValueError):
            reference_pinch_pose("left", (0, 0, 0), 0.78)
        with self.assertRaises(ValueError):
            reference_pinch_pose("left", (0, 0, 0, 0, 0, float("nan")), 0.78)


if __name__ == "__main__":
    unittest.main()
