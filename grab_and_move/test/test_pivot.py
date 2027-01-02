"""All I/O is fake. Kinematics, image serialization and control use the actual implementations."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from openai import APITimeoutError
from scipy.spatial.transform import Rotation, Slerp

from robot.errors import RobotError
from grab_and_move.pick import PosePlanRejected
from grab_and_move.pick_confirmation import ConfirmationFree
from grab_and_move.pivot import (J6_POUR_TILT_DEG, PLAN_LIMITS, ArmModel, Bottle, GripFit, Pivot, make_pose, plan_tilt,
                                 preview_j6, rotation, validate_motion)
from grab_and_move.pivot_control import ApproachResult, TiltController, align, check_adjustment, check_move
from grab_and_move.pivot_gpt import PivotPlanner, Reference, View, reference_directory
from grab_and_move.prepare_pour import POUR_POSE_DEG, mirror_joints, pour_targets
from grab_and_move.test.live_pivot import (DEFAULT_CAL, DEFAULT_REFERENCE, calibration, capture_reference,
                                           main, monitored, open_pour, precheck)
from grab_and_move.test.test_live_pick import CAL, Console
from grab_and_move.test.test_pick_vision import answer, unpack


ARM = ArmModel(np.array([.3105, .266, .941]), np.array([.15, 0, -.01]), .4, (0., 0.))
BOTTLE = Bottle((0., 0., 0.), .100, .010, .16, .015, .016)
Q = np.deg2rad([0, 125, -73, -52, 0, 30])
POSE = ARM.fk(Q)
MOUTH, _ = BOTTLE.geometry(POSE, ARM.tcp)
LIP = MOUTH + .01*np.array([0., -np.cos(np.pi/6), -.5])
RIM = LIP+[0, 0, -.09]
J6_END = ARM.fk(np.r_[Q[:5], np.deg2rad(J6_POUR_TILT_DEG)])
J6_RIM = BOTTLE.lip_geometry(J6_END, ARM.tcp)[0]-[0., 0., .09]
PLAN = dict(direction_xy=[0, -1], pivot_m=LIP.tolist(), rim_m=RIM.tolist(), mouth_m=MOUTH.tolist())


def establish(**updates):
    return Pivot.establish(BOTTLE, ARM.tcp.tolist(), POSE, **(PLAN | updates))


class PivotTests(TestCase):
    def test_preparation_matches_holding_pose_and_observer_joints(self):
        cal = calibration(DEFAULT_CAL)
        for side, observer in (("left", "right"), ("right", "left")):
            with self.subTest(side=side):
                view = Reference.load(reference_directory(DEFAULT_CAL.parent, side), cal).view
                targets = pour_targets(side)
                self.assertEqual(list(targets), [side, observer])
                measured = view.right_joints_deg if observer == "right" else view.joints_deg
                self.assertEqual(targets[observer], measured)
                arm = replace(ARM, side=side, origin=np.array(cal["neutral_origin_m"][side]))
                q = np.deg2rad(targets[side])
                arm.check_joints(q)
                actual = arm.fk(q)
                if side == "left":
                    xyz = arm.fk(np.deg2rad((-3.9, 125.7, -73.7, -58.8, .2, 22.9))).position_m
                    rpy = (50., 0., 0.)
                else:
                    self.assertEqual(targets[side], view.right_joints_deg)
                    xyz = view.right.position_m
                    rpy = view.right.rpy_deg
                np.testing.assert_allclose(actual.position_m, xyz, atol=1e-9, rtol=0)
                np.testing.assert_allclose(actual.rpy_deg, rpy, atol=1e-9, rtol=0)

    def test_right_visual_reference_and_four_images(self):
        cal = calibration(DEFAULT_CAL)
        root = DEFAULT_CAL.parent
        self.assertEqual(reference_directory(root, "left"), DEFAULT_REFERENCE)
        directory = reference_directory(root, "right")
        self.assertEqual(directory, root/"pour_right")
        ref = Reference.load(directory, cal)
        self.assertEqual(ref.view.side, "right")
        self.assertIs(ref.for_arm("right"), ref)
        self.assertFalse(ref.mirrored)
        self.assertEqual(ref.view.images.frames["head_depth"].encoding, "depth_f32le_m")
        for side, target in (("right", ref.view.right_joints_deg), ("left", ref.view.joints_deg)):
            arm = replace(ARM, side=side, origin=np.array(cal["neutral_origin_m"][side]))
            actual = arm.fk(np.deg2rad(target))
            expected = getattr(ref.view, side)
            np.testing.assert_allclose(actual.position_m, expected.position_m, atol=1e-9)
            np.testing.assert_allclose(actual.rpy_deg, expected.rpy_deg, atol=1e-9)
        np.testing.assert_allclose(ref.view.right.position_m, (.358538729949, .021609378586, .030475061251))
        np.testing.assert_allclose(ref.view.right.rpy_deg, (-50.086187708923, 1.528171067147, -.445087116953))
        np.testing.assert_allclose(ref.view.left.position_m, (.482008146468, -.070742298868, .016121731425))
        self.assertAlmostEqual(ref.bottle.angle(ref.view.pose), 48.84, places=2)
        with patch.object(View, "load", wraps=View.load) as load:
            main(["--arm", "right", "--approach-only"])
            self.assertEqual(load.call_args.args[0], directory)

    def test_explicit_left_reference_can_still_mirror_j6_lip(self):
        left = Reference.load(DEFAULT_REFERENCE, calibration(DEFAULT_CAL))
        right = left.for_arm("right")
        right_arm = replace(ARM, side="right", origin=ARM.origin * [1, -1, 1])
        lq = POUR_POSE_DEG["left"]
        rq = mirror_joints(lq)
        np.testing.assert_allclose(rq, np.array(lq) * [-1, 1, 1, 1, -1, -1])
        expected = ARM.fk(np.deg2rad(lq)).mirrored()
        actual = right_arm.fk(np.deg2rad(rq))
        self.assertEqual(actual.frame, "right_zero")
        np.testing.assert_allclose(actual.position_m, expected.position_m, atol=1e-9)
        np.testing.assert_allclose(actual.rpy_deg, expected.rpy_deg, atol=1e-9)
        lp = preview_j6(ARM, left.bottle, list(lq))
        rp = preview_j6(right_arm, right.bottle, list(rq))
        self.assertLess(rp.end_j6_deg, rq[5])
        self.assertAlmostEqual(rp.end_j6_deg, -lp.end_j6_deg)
        np.testing.assert_allclose(rp.pour_lip_m, np.array(lp.pour_lip_m) * [1, -1, 1], atol=1e-9)

    def test_j6_prediction_uses_fitted_bottle_and_fixed_first_five_joints(self):
        bottle = replace(BOTTLE, upright_rpy_deg=(5., 0., 0.), lateral_local_m=(.003, 0., 0.))
        goal = ARM.fk(np.r_[Q[:5], np.deg2rad(J6_POUR_TILT_DEG + 5.)])
        lip, _ = bottle.lip_geometry(goal, ARM.tcp)
        with patch.object(ArmModel, "check_joints", wraps=ARM.check_joints) as checks:
            prediction = preview_j6(ARM, bottle, np.rad2deg(Q).tolist(), lip-[0., 0., .09])
        self.assertIsNone(prediction.problem)
        self.assertAlmostEqual(prediction.end_j6_deg, J6_POUR_TILT_DEG + 5.)
        np.testing.assert_allclose(prediction.pour_lip_m, lip, atol=1e-9)
        samples = np.array([call.args[0] for call in checks.call_args_list])
        np.testing.assert_allclose(samples[:, :5], np.tile(Q[:5], (len(samples), 1)))
        self.assertLessEqual(np.max(np.abs(np.diff(samples[:, 5]))), np.deg2rad(.5)+1e-9)
        self.assertAlmostEqual(np.rad2deg(samples[-1, 5]), J6_POUR_TILT_DEG + 5.)

    def test_j6_prediction_checks_sweep_clearance_and_start_tilt(self):
        # Place the simulated rim 10 mm below the lip at the predicted onset.
        rim = BOTTLE.lip_geometry(J6_END, ARM.tcp)[0] - [0., 0., .010]
        BOTTLE.check_gap(*BOTTLE.geometry(POSE, ARM.tcp), rim)
        self.assertIn("净空不足", preview_j6(ARM, BOTTLE, np.rad2deg(Q).tolist(), rim).problem)
        with self.assertRaisesRegex(RobotError, "已达到预计出液角"):
            preview_j6(ARM, BOTTLE, [0., 125., -73., -52., 0., J6_POUR_TILT_DEG + 1.5], J6_RIM)

    def test_sweep_preserves_prediction_and_stops_at_first_obstruction(self):
        joints = tuple(np.rad2deg(Q).tolist())
        preview = preview_j6(ARM, BOTTLE, joints, J6_RIM)
        result = ApproachResult(POSE, BOTTLE.angle(POSE), 0, preview, tuple(J6_RIM.tolist()), joints, BOTTLE)
        samples = []
        blocked = J6_POUR_TILT_DEG + 5.

        def check_sample(q):
            samples.append(q.copy())
            if abs(np.rad2deg(q[5]) - blocked) < 1e-6:
                raise RobotError("模拟机身净空不足")

        with patch.object(ArmModel, "check_joints", side_effect=check_sample):
            checked = result.with_j6_sweep(ARM, 55.)
        self.assertIs(checked.preview, preview)
        self.assertIsNone(result.sweep)
        self.assertIn("机身净空不足", checked.sweep.obstruction)
        self.assertAlmostEqual(checked.sweep.end_j6_deg, blocked - .5)
        np.testing.assert_allclose(np.array(samples)[:, :5], np.tile(Q[:5], (len(samples), 1)))
        np.testing.assert_allclose(np.rad2deg(np.array(samples)[:, 5]),
                                   np.arange(J6_POUR_TILT_DEG + .5, blocked + .1, .5))

    def test_j6_setup_cannot_command_the_pour_itself(self):
        joints = [0., 125., -73., -52., 0., J6_POUR_TILT_DEG - 1.5]
        view = SimpleNamespace(pose=ARM.fk(np.deg2rad(joints)), active_joints=joints)
        target = ARM.fk(np.r_[Q[:5], np.deg2rad(J6_POUR_TILT_DEG + .5)])
        with self.assertRaisesRegex(PosePlanRejected, "不得达到预计出液角"):
            check_move(ARM, BOTTLE, view, target, J6_RIM, PLAN_LIMITS["approach"], approach_only=True)

    def test_default_bottle_clearance_changes_at_twenty_mm(self):
        bottle = Reference.load(DEFAULT_REFERENCE, calibration(DEFAULT_CAL)).bottle
        self.assertEqual(bottle.upper_sections_m, ((.020, .0185),))
        self.assertEqual((bottle.lip_radius_m, bottle.body_radius_m, bottle.height_m), (.0185, .030, .130))
        # Horizontal bottle, cylinder just beyond its mouth. The narrow end clears
        # vertically and the wide body clears horizontally until the rim moves closer.
        mouth, axis = np.zeros(3), np.array([1., 0., 0.])
        rim = np.array([.030, 0., -.027])
        bottle.check_gap(mouth, axis, rim)
        with self.assertRaisesRegex(RobotError, "向下 0.0 mm，截面半径 18.5"):
            bottle.check_gap(mouth, axis, np.array([.030, 0., -.022]))
        with self.assertRaisesRegex(RobotError, "向下 20.0 mm，截面半径 30.0"):
            bottle.check_gap(mouth, axis, np.array([.027, 0., -.027]))

    def test_only_measured_sections_reduce_the_envelope(self):
        mouth, axis = np.zeros(3), np.array([1., 0., 0.])
        rim = np.array([0., 0., -.027])
        full = replace(BOTTLE, lip_radius_m=.0185, body_radius_m=.030, cylinder_outer_radius_m=.014)
        with self.assertRaisesRegex(RobotError, "截面半径 30.0"):
            full.check_gap(mouth, axis, rim)
        shaped = replace(full, upper_sections_m=[[.025, .019], [.052, .022]])
        shaped.check_gap(mouth, axis, rim)
        with self.assertRaisesRegex(RobotError, "向下 25.0 mm，截面半径 22.0"):
            shaped.check_gap(mouth, axis, np.array([0., 0., -.025]))
        with self.assertRaisesRegex(RobotError, "向下 52.0 mm，截面半径 30.0"):
            shaped.check_gap(mouth, axis, rim-[.005, 0., 0.])

    def test_invalid_sections_cannot_shrink_the_envelope(self):
        for sections in (None, [[0., .011]], [[.16, .011]], [[.03, .009]], [[.01, .016]],
                         [[.02, .012], [.02, .014]], [[.02, .012], [.03, .011]],
                         [[.02, float("nan")]], [[True, .012]], [[.02]]):
            with self.subTest(sections=sections), self.assertRaises(RobotError):
                replace(BOTTLE, upper_sections_m=sections)

    def test_approach_accepts_measured_motion_independently_of_tracking_error(self):
        start = make_pose(np.array(POSE.position_m)+[.008, 0, 0], rotation(POSE))
        def assess(stage, yaw, initial=start, dy=0.):
            x, y, z = POSE.position_m
            goal = replace(POSE, rpy_deg=(30., 0., yaw), position_m=(x, y+dy, z))
            return check_adjustment(ARM, BOTTLE, initial, goal, POSE, Q, RIM, stage)

        # Target errors are diagnostic even beyond the old 10 mm / 5 mm / 2° gates.
        for yaw, dy in [(1.99, .0049), (0., .0051), (2.1, 0.)]:
            self.assertAlmostEqual(assess("approach", yaw, dy=dy).pinch_m, .008)
        with self.assertRaisesRegex(RobotError, "转角偏差 1.378"):
            assess("fine", 1.378)
        with self.assertRaisesRegex(RobotError, "未产生有效变化"):
            assess("approach", 1.378, POSE)
        far = make_pose(np.array(POSE.position_m)+[.021, 0, 0], rotation(POSE))
        with self.assertRaisesRegex(RobotError, "步长超限"):
            assess("approach", 1.378, far)

    def test_grip_fit_averages_local_observations_across_poses(self):
        fit = GripFit(BOTTLE)
        actual = replace(BOTTLE, upright_rpy_deg=(2., -3., 8.), grip_to_mouth_m=.081)
        lateral = np.cross(actual.axis_local, [0., .004, 0.])
        actual = replace(actual, lateral_local_m=tuple(lateral.tolist()))
        for roll, error in [(18, -.001), (28, .001), (40, 0.)]:
            pose = make_pose(np.array([roll*.006, .04, .11]), Rotation.from_euler("xyz", [roll, 5, 4], degrees=True))
            mouth, axis = actual.geometry(pose, ARM.tcp)
            bottle = fit.observe(pose, ARM.tcp, mouth_m=(mouth+error*axis).tolist(), axis=axis.tolist())
        self.assertAlmostEqual(bottle.grip_to_mouth_m, .081)
        np.testing.assert_allclose(bottle.lateral_local_m, lateral, atol=1e-10)
        np.testing.assert_allclose(bottle.axis_local, actual.axis_local, atol=1e-10)
        np.testing.assert_allclose(bottle.geometry(POSE, ARM.tcp), actual.geometry(POSE, ARM.tcp), atol=1e-10)

    def test_grip_fit_rejects_impossible_observations(self):
        axis = BOTTLE.geometry(POSE, ARM.tcp)[1]
        for mouth, n in [(MOUTH, -axis), (MOUTH, .8*axis), (MOUTH, [0, 0, 0]),
                         (MOUTH + [.02, 0, 0], axis), (MOUTH+.07*axis, axis), (MOUTH-.11*axis, axis)]:
            with self.subTest(mouth=mouth, axis=n), self.assertRaises(RobotError):
                GripFit(BOTTLE).observe(POSE, ARM.tcp, mouth_m=mouth.tolist(), axis=list(map(float, n)))

    def test_default_visual_reference(self):
        view = View.load(DEFAULT_REFERENCE, calibration(DEFAULT_CAL))
        self.assertEqual(view.right_joints_deg, POUR_POSE_DEG["right"])
        self.assertEqual(view.images.frames["head_depth"].encoding, "depth_f32le_m")
        self.assertEqual(set(view.images.frames), {"head_rgb", "head_depth", "left_wrist_rgb", "right_wrist_rgb"})

    def test_fixed_lowest_lip_and_absolute_angles(self):
        pivot = establish()
        for angle in (0, 1.2, 29.56, 60, 89.99, 90):
            pose = pivot.pose_at(angle)
            mouth, n = BOTTLE.geometry(pose, ARM.tcp)
            self.assertAlmostEqual(BOTTLE.angle(pose), angle)
            lip = pose.position_m+rotation(pose).apply(pivot.lip_local)
            np.testing.assert_allclose(lip, LIP, atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(lip-mouth), BOTTLE.lip_radius_m)
            self.assertAlmostEqual((lip-mouth)@n, 0.)
            self.assertAlmostEqual(mouth[2]-lip[2], .01*np.sin(np.deg2rad(angle)))

    def test_already_tilted_not_zero_and_oblique_grip(self):
        bottle = replace(BOTTLE, upright_rpy_deg=(18., 0., 0.), height_m=.12)
        mouth, n = bottle.geometry(POSE, ARM.tcp)
        v = n*n[2]-[0, 0, 1]
        lip = mouth+.01*v/np.linalg.norm(v)
        pivot = Pivot.establish(bottle, ARM.tcp.tolist(), POSE, direction_xy=[0, -1],
                                pivot_m=lip.tolist(), rim_m=(lip+[0, 0, -.14]).tolist(),
                                mouth_m=mouth.tolist())
        self.assertAlmostEqual(pivot.verify(POSE, 12), 12)
        self.assertAlmostEqual(bottle.angle(pivot.pose_at(0)), 0)
        self.assertAlmostEqual(bottle.angle(pivot.pose_at(90)), 90)
        self.assertAlmostEqual(plan_tilt(pivot, ARM, Q.tolist(), 30., 12.5).times_s[-1], 1.44)

    def test_full_ik_round_trip(self):
        pivot = establish()
        path = plan_tilt(pivot, ARM, Q.tolist(), 90, 20)
        self.assertAlmostEqual(path.times_s[-1], 3.)
        for t in np.arange(0, 3., .04):
            self.assertAlmostEqual(pivot.verify(ARM.fk(path.at(t)), float(30+t*20)), 30+t*20, delta=.01)
        back = plan_tilt(pivot, ARM, path.joints[-1].tolist(), 30, 5)
        self.assertAlmostEqual(back.times_s[-1], 12., places=3)
        self.assertAlmostEqual(pivot.verify(ARM.fk(back.joints[-1]), 30), 30, places=3)

    def test_reject_bad_geometry_and_speed(self):
        for angle, speed in [(-1, 6), (0, 5), (29.99, 5), (91, 5), (30, 4.9), (30, 20.01), (True, 7),
                             (60, float("nan")), (float("inf"), 8)]:
            with self.assertRaises(ValueError):
                validate_motion(angle, speed)
        for change in [dict(direction_xy=[0, 1]), dict(rim_m=(LIP+[0, 0, -.01]).tolist()),
                       dict(pivot_m=(LIP+[.01, 0, 0]).tolist()), dict(mouth_m=[0, 0, 0]),
                       dict(direction_xy=[False, -1]), dict(direction_xy=[0, float("nan")])]:
            with self.assertRaises(RobotError):
                establish(**change)

    def test_lowest_point_and_plane_are_separate_checks(self):
        with self.assertRaisesRegex(RobotError, "中心上方"):
            establish(rim_m=(RIM+[0, -.004, 0]).tolist())
        with self.assertRaisesRegex(RobotError, "旋转平面"):
            establish(rim_m=(RIM+[.0025, 0, 0]).tolist())
        with self.assertRaisesRegex(RobotError, "高度"):
            establish(rim_m=(LIP+[0, 0, .002]).tolist())
        pivot = establish(rim_m=(RIM+[.001, -.002, 0]).tolist())
        self.assertAlmostEqual(abs((pivot.rim-pivot.point) @ pivot.axis), .001)

    def test_invalid_external_angles_rejected_before_io(self):
        driver = Mock()
        ctrl = TiltController(driver, ARM, establish())
        for angle in (0, 29.999, 90.001):
            with self.assertRaises(ValueError):
                ctrl.tilt_to(angle, 10)
            with self.assertRaises(ValueError):
                ctrl.preflight([(42, 10), (angle, 10)])
            with self.assertRaises(ValueError):
                main(["--tilt", str(angle), "10"])
        self.assertFalse(driver.mock_calls)

    def test_no_writes_for_unreachable_path(self):
        driver = Mock()
        driver.measure.return_value = (POSE, tuple(Q.tolist()))
        ctrl = TiltController(driver, ARM, establish())
        with patch("grab_and_move.pivot.solve_arm_ik", return_value=(None, {})):
            with self.assertRaisesRegex(RobotError, "不可达"):
                ctrl.tilt_to(75, 10)
        driver.send.assert_not_called()
        driver.stop.assert_called_once()
        with self.assertRaisesRegex(RobotError, "中止"):
            ctrl.tilt_to(30, 5)


class Sim(Console):
    def __init__(self):
        super().__init__()
        self.grips["left"] = .48
        self.q = Q
        self.positions["left"] = POSE
        self.component_errors = set()
        self.active_errors = 0
        self.commands = []

    def readings(self):
        status = super().readings()
        health = status["readings"]["health"]
        health["health"]["active_error_count"] = self.active_errors
        health["safety"]["component_health"].update(dict.fromkeys(self.component_errors, "error"))
        status["readings"]["left_joints"]["position"] = self.q.tolist()
        status["readings"]["right_joints"]["position"] = np.deg2rad(POUR_POSE_DEG["right"]).tolist()
        return status

    def get_joint_states(self, timeout):
        return SimpleNamespace(name=[], position=self.q.tolist())

    def set_joint_positions(self, command, timeout):
        self.commands.append(command.positions)
        self.q = np.array(command.positions)
        self.positions["left"] = ARM.fk(self.q)
        return SimpleNamespace(is_success=True)

    def _call(self, path, body=None, **kw):
        result = super()._call(path, body, **kw)
        if path == "pose" and not self.pose_failures:
            self.q = ARM.solve(self.positions["left"], self.q)
        return result


class SessionTests(TestCase):
    def setUp(self):
        self.http = Sim()
        self.cal = CAL | dict(tcp_offset_m=dict(left=ARM.tcp.tolist(), right=[.08, 0, 0]))
        self.root = Path(self.enterContext(TemporaryDirectory()))/"reference"
        capture_reference(self.http, self.cal, self.root)
        self.assertFalse(self.http.calls)
        path = self.root/"reference.json"
        data = json.loads(path.read_text())
        self.assertEqual(View.load(self.root, self.cal).right_joints_deg, tuple(data["right_joints_deg"]))
        with self.assertRaisesRegex(RobotError, "bottle"):
            Reference.load(self.root, self.cal)
        data["bottle"] = asdict(BOTTLE)
        path.write_text(json.dumps(data))
        self.ref = Reference.load(self.root, self.cal)
        self.api = Mock()
        self.api.chat.completions.create.side_effect = self.respond
        self.planner = PivotPlanner(self.api, "offline", self.ref, self.cal)
        self.session = monitored(self.http, self.cal, self.http, SimpleNamespace)

    def observation(self, data, bottle=BOTTLE, rim=RIM):
        pose = self.http.positions["left"]
        mouth, axis = bottle.geometry(pose, ARM.tcp)
        reply = dict(capture_seq=data["capture_seq"], frame="left_zero",
                     mouth_m=mouth.tolist(), axis=axis.tolist())
        if data["stage"] == "grip":
            return dict(**reply, action="observed")
        reply["rim_m"] = rim.tolist()
        if data["stage"] in ("fine", "pivot"):
            lip, normal = bottle.lip_geometry(pose, ARM.tcp)
            reply["pivot_m"] = lip.tolist()
            if data["stage"] == "pivot":
                reply.update(action="ready", direction_xy=[float(normal[1]), float(-normal[0])])
        return reply

    def respond(self, **request):
        data = unpack(request)
        content = request["messages"][1]["content"]
        self.assertEqual(sum(c["type"] == "image_url" for c in content), 8)
        self.assertIn("current", data)
        self.assertEqual(data["reference"]["left"]["position_m"], list(POSE.position_m))
        common = self.observation(data)
        stage = data["stage"]
        self.assertEqual(request["response_format"]["json_schema"]["name"], "pour_"+stage)
        if stage in ("grip", "pivot"):
            self.assertNotIn("estimated_mouth_m", data)
            self.assertNotIn("estimated_axis", data)
            self.assertNotIn("estimated_lip_m", data)
            return answer(common)
        if stage == "approach":
            target = data["current"]["left"]
            return answer(dict(**common, action="near", position_m=target["position_m"],
                               rpy_deg=target["rpy_deg"]))
        self.assertIn("estimated_lip_m", data)
        self.assertIn("plane_normal", data)
        return answer(dict(**common, action="move" if data["capture_seq"] == 3 else "aligned",
                           position_m=POSE.position_m, rpy_deg=POSE.rpy_deg))

    def offset(self):
        pose = replace(POSE, position_m=tuple(float(x) for x in np.array(POSE.position_m)+[.004, 0, 0]))
        self.http.q = ARM.solve(pose, Q)
        self.http.positions["left"] = pose

    def test_new_grip_per_session_drives_predictions_pivot_and_ik(self):
        prior = replace(BOTTLE, grip_to_mouth_m=.085)
        self.planner.ref = replace(self.ref, bottle=prior)
        for distance in (.080, .090, .110):
            actual = replace(BOTTLE, grip_to_mouth_m=distance, upright_rpy_deg=(4., 0., 0.),
                             lateral_local_m=(.004, 0., 0.))
            lip, _ = actual.lip_geometry(POSE, ARM.tcp)
            rim = lip - [0., 0., .09]
            stages = []

            def respond(**request):
                data = unpack(request)
                stage = data["stage"]
                stages.append(stage)
                reply = self.observation(data, actual, rim)
                if stage == "grip":
                    self.assertEqual(data["grip_prior"]["grip_to_mouth_m"], .085)
                if stage in ("approach", "fine"):
                    np.testing.assert_allclose(data["estimated_mouth_m"], reply["mouth_m"], atol=1e-10)
                    np.testing.assert_allclose(data["estimated_axis"], reply["axis"], atol=1e-10)
                    self.assertAlmostEqual(data["estimated_tilt_deg"], 26.)
                    reply.update(data["current"]["left"], action="near" if stage == "approach" else "aligned")
                if stage == "fine":
                    np.testing.assert_allclose(data["estimated_lip_m"], lip, atol=1e-10)
                if stage == "pivot":
                    self.assertNotIn("estimated_lip_m", data)
                    # A small independent residual must not pull the frozen fit toward the last frame.
                    reply["pivot_m"] = (lip + [0., 0., .001]).tolist()
                return answer(reply)

            self.api.chat.completions.create.side_effect = respond
            with monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                pivot = align(driver, self.planner, ARM)
            self.assertEqual(stages, ["grip", "approach", "fine", "pivot"])
            self.assertIs(self.planner.ref.bottle, prior)
            self.assertAlmostEqual(pivot.bottle.grip_to_mouth_m, distance)
            np.testing.assert_allclose(pivot.point, lip, atol=1e-10)
            path = plan_tilt(pivot, ARM, Q.tolist(), 90., 20.)
            self.assertAlmostEqual(path.times_s[-1], (90.-26.)/20.)
            for q, expected in zip(path.joints, path.angles_deg):
                pose = ARM.fk(q)
                self.assertAlmostEqual(actual.angle(pose), expected, delta=.01)
                np.testing.assert_allclose(actual.lip_geometry(pose, ARM.tcp)[0], lip, atol=1e-5)

    def test_mouth_position_scatter_does_not_abort_approach_or_full_alignment(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=J6_RIM if only else RIM)
            if data["stage"] == "approach":
                reply["mouth_m"] = (MOUTH + [0., 0., .006]).tolist()
                reply.update(data["current"]["left"], action="j6_ready" if only else "near")
            elif data["stage"] == "fine":
                reply.update(data["current"]["left"], action="aligned")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        for only in (True, False):
            with self.subTest(approach_only=only), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                result = align(driver, self.planner, ARM, approach_only=only)
                if only:
                    self.assertEqual(result.moves, 0)
                else:
                    # Only grip, approach and fine contribute to the frozen estimate.
                    np.testing.assert_allclose(result.point, LIP+[0., 0., .002], atol=1e-9)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_axis_scatter_does_not_abort_approach_or_full_alignment(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=J6_RIM if only else RIM)
            stage = data["stage"]
            # Opposite 3° errors must both contribute to the fitted axis.
            if stage in ("grip", "approach"):
                error = 3 if stage == "grip" else -3
                reply["axis"] = Rotation.from_euler("x", error, degrees=True).apply(reply["axis"]).tolist()
            if stage == "approach":
                reply.update(data["current"]["left"], action="j6_ready" if only else "near")
            elif stage == "fine":
                reply.update(data["current"]["left"], action="aligned")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        for only in (True, False):
            with self.subTest(approach_only=only), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                result = align(driver, self.planner, ARM, approach_only=only)
                if only:
                    self.assertAlmostEqual(result.angle_deg, BOTTLE.angle(POSE))
                else:
                    np.testing.assert_allclose(result.bottle.axis_local, BOTTLE.axis_local, atol=1e-9)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_reject_bad_axis_or_bad_final_lip(self):
        for stage, error in [("fine", "瓶轴与直立先验偏差过大"), ("pivot", "视觉下沿")]:
            def respond(**request):
                data = unpack(request)
                reply = self.observation(data)
                if data["stage"] in ("approach", "fine"):
                    reply.update(data["current"]["left"], action="near" if data["stage"] == "approach" else "aligned")
                if data["stage"] == stage:
                    if stage == "fine":
                        reply["axis"] = Rotation.from_euler("x", 16, degrees=True).apply(reply["axis"]).tolist()
                    else:
                        reply["pivot_m"] = (LIP + [0., 0., .004]).tolist()
                return answer(reply)

            self.api.chat.completions.create.side_effect = respond
            with self.subTest(stage=stage), self.assertRaisesRegex(RobotError, error), \
                    monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_duplicate_images_cannot_confirm_grip(self):
        with self.assertRaisesRegex(RobotError, "时间戳未更新"), self.session as driver:
            driver.capture(1)
            driver.capture(1)

    def test_no_fallback_when_first_grip_unobservable(self):
        self.api.chat.completions.create.side_effect = None
        self.api.chat.completions.create.return_value = answer(dict(
            capture_seq=1, frame="left_zero", action="stop", axis=[0]*3, mouth_m=[0]*3))
        with self.assertRaisesRegex(RobotError, "无法可靠规划"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_approach_timeout_retries_same_frame_without_repeating_movement(self):
        self.offset()
        self.api.timeout = 40.
        attempts = []

        def respond(**request):
            data = unpack(request)
            if data["stage"] == "approach":
                attempts.append((data["capture_seq"], request.get("timeout", self.api.timeout)))
                if len(attempts) <= 5:
                    raise APITimeoutError(request=Mock(headers={}))
            return self.respond(**request)

        self.api.chat.completions.create.side_effect = respond
        with patch("grab_and_move.pick_gpt.sleep"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(attempts, [(2, 40.)] + [(2, 15.)]*5)
        self.assertEqual(self.http.pose_count, 1)

    def test_capture_alignment_and_timed_commands(self):
        self.offset()
        clock = [0.]
        with self.session as driver:
            pivot = align(driver, self.planner, ARM)
            self.assertEqual(self.http.pose_count, 1)
            self.assertEqual(self.api.chat.completions.create.call_count, 5)
            ctrl = TiltController(driver, ARM, pivot)
            times = ctrl.preflight([(42.345, 15.5), (50, 20), (30, 5)])
            self.assertAlmostEqual(times[-1], 4., delta=.001)
            self.assertFalse(self.http.commands)
            with patch("grab_and_move.pivot_control.monotonic", side_effect=lambda: clock[0]), \
                 patch("grab_and_move.pivot_control.sleep", side_effect=lambda d: clock.__setitem__(0, clock[0]+d)):
                for angle, speed in [(42.345, 15.5), (50, 20), (30, 5)]:
                    result = ctrl.tilt_to(angle, speed)
                    self.assertAlmostEqual(result.angle_deg, angle, delta=.01)
                    self.assertAlmostEqual(result.planned_s, result.command_s)
            self.assertEqual(self.api.chat.completions.create.call_count, 5)
        self.assertIsNone(self.http._token)
        self.assertNotIn("stop", [p for p, _ in self.http.calls])

    def test_approach_residual_uses_fresh_measurement_not_a_repeat(self):
        self.offset()
        original = self.http._call
        def settle(path, body=None, **kwargs):
            result = original(path, body, **kwargs)
            if path == "pose":
                self.http.positions["left"], self.http.q = POSE, Q
            return result

        stages = []
        def respond(**request):
            data = unpack(request)
            stage = data["stage"]
            stages.append(stage)
            reply = self.observation(data)
            if data["capture_seq"] == 2:
                reply.update(action="move", position_m=POSE.position_m, rpy_deg=[30., 0., 1.378])
            elif stage in ("approach", "fine"):
                np.testing.assert_allclose(data["current"]["left"]["rpy_deg"], POSE.rpy_deg, atol=1e-8)
                reply.update(data["current"]["left"], action="near" if stage == "approach" else "aligned")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with patch.object(self.http, "_call", side_effect=settle), self.session as driver:
            pivot = align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual(stages, ["grip", "approach", "approach", "fine", "pivot"])
        np.testing.assert_allclose(pivot.point, LIP, atol=1e-9)
        self.assertFalse(self.http.commands)

    def test_preparation_to_recorded_reference(self):
        # Real start and reference poses. Synthetic bottle, rim and GPT decisions.
        ref = View.load(DEFAULT_REFERENCE, calibration(DEFAULT_CAL))
        self.planner.ref = replace(self.ref, view=replace(ref, images=self.ref.view.images))
        self.http.q = np.deg2rad(POUR_POSE_DEG["left"])
        start = self.http.positions["left"] = ARM.fk(self.http.q)
        goal = ref.left
        interp = Slerp([0, 1], Rotation.concatenate([rotation(start), rotation(goal)]))
        lip, normal = BOTTLE.lip_geometry(goal, ARM.tcp)
        rim = lip-[0, 0, .12]
        stages = []

        def respond(**request):
            data = unpack(request)
            stage, seq = data["stage"], data["capture_seq"]
            stages.append(stage)
            if seq == 1:
                self.assertAlmostEqual(data["reference_difference"]["rotation_deg"], 12.47612, places=4)
            reply = self.observation(data, rim=rim)
            if stage in ("grip", "pivot"):
                return answer(reply)
            if stage == "approach" and seq <= 7:
                t = (seq-1)/6
                position = (1-t)*np.array(start.position_m)+t*np.array(goal.position_m)
                target, action = make_pose(position, interp(t)), "move"
            else:
                target, action = goal, "near" if stage == "approach" else "aligned"
            return answer(dict(**reply, action=action, position_m=target.position_m, rpy_deg=target.rpy_deg))

        self.api.chat.completions.create.side_effect = respond
        with self.session as driver:
            pivot = align(driver, self.planner, ARM)
        np.testing.assert_allclose(pivot.point, lip, atol=1e-8)
        self.assertEqual(stages, ["grip"]+["approach"]*7+["fine", "pivot"])
        self.assertEqual(self.http.pose_count, 6)

    def test_replan_blocked_descent_in_both_stages(self):
        self.planner.ref = replace(self.ref, bottle=replace(BOTTLE, upper_sections_m=[[.02, .011]]))
        for blocked_stage, descent in (("approach", .010), ("fine", .006)):
            self.offset()
            count = self.http.pose_count
            attempts = []

            def respond(**request):
                data = unpack(request)
                stage = data["stage"]
                reply = self.observation(data, rim=LIP-[0., 0., .056])
                prompt = request["messages"][0]["content"]
                self.assertEqual(data["bottle"]["upper_sections_m"], [[.02, .011]])
                if stage == "approach":
                    self.assertIn("瓶身绝对倾角增大到 35°", prompt)
                    self.assertIn("夹爪", prompt)
                if stage in ("approach", "fine"):
                    reply.update(data["current"]["left"], action="near" if stage == "approach" else "aligned")
                if stage == blocked_stage:
                    attempts.append(data["capture_seq"])
                    if len(attempts) == 1:
                        reply["position_m"][2] -= descent
                        reply["action"] = "move"
                    elif len(attempts) == 2:
                        self.assertEqual(self.http.pose_count, count)
                        failure, = data["rejected_plans"]
                        self.assertEqual(failure["capture_seq"], attempts[0])
                        self.assertFalse(failure["motion_sent"])
                        self.assertRegex(failure["error"], "候选路径 .*% 处.*净空不足.*截面半径.*水平距离")
                        self.assertIn("先抬高", prompt)
                        reply.update(action="move", position_m=POSE.position_m, rpy_deg=POSE.rpy_deg)
                    else:
                        self.assertNotIn("rejected_plans", data)
                return answer(reply)

            self.api.chat.completions.create.side_effect = respond
            with self.subTest(stage=blocked_stage), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                pivot = align(driver, self.planner, ARM)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(self.http.pose_count, count+1)
            self.assertEqual(pivot.bottle.upper_sections_m, ((.02, .011),))

    def test_predicted_height_shortfall_replans_before_submitting(self):
        view = SimpleNamespace(pose=POSE, active_joints=np.rad2deg(Q))
        rim = LIP - [0., 0., .056]
        goal = make_pose(np.array(POSE.position_m) - [0., 0., .003], rotation(POSE))
        previous = make_pose(np.array(POSE.position_m) + [0., 0., .004], rotation(POSE))
        check_move(ARM, BOTTLE, view, goal, rim, PLAN_LIMITS["approach"])
        with self.assertRaisesRegex(PosePlanRejected, "上一步跟踪偏差.*-4.00 mm.*净空不足"):
            check_move(ARM, BOTTLE, view, goal, rim, PLAN_LIMITS["approach"], tracking=(previous, POSE))

    def test_executed_clearance_error_gets_fresh_review_but_no_unsafe_move(self):
        with self.assertRaisesRegex(RobotError, "重新采图后当前姿态仍未通过"):
            self.review_clearance(settled=False)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual(self.api.chat.completions.create.call_count, 3)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_executed_clearance_review_can_continue_from_reverified_pose(self):
        self.review_clearance(settled=True)
        self.assertEqual(self.http.pose_count, 2)
        self.assertNotIn("stop", [p for p, _ in self.http.calls])

    def review_clearance(self, *, settled):
        original, capture = self.http._call, self.http.capture
        rim = LIP - [0., 0., .056]

        def at_height(dz):
            pose = make_pose(np.array(POSE.position_m) + [0., 0., dz], rotation(POSE))
            self.http.positions["left"], self.http.q = pose, ARM.solve(pose, Q)

        def drift(path, body=None, **kwargs):
            result = original(path, body, **kwargs)
            if path == "pose" and self.http.pose_count == 1:
                at_height(-.0048)
            return result

        def fresh(seq, **kwargs):
            if seq == 3 and settled:
                at_height(-.0041)
            return capture(seq, **kwargs)

        def respond(**request):
            data = unpack(request)
            seq = data["capture_seq"]
            reply = self.observation(data, rim=rim)
            if seq == 2:
                reply.update(data["current"]["left"], action="move")
                reply["position_m"][2] -= .002
            elif seq == 3:
                last = data["last_move"]
                self.assertTrue(last["motion_sent"])
                self.assertEqual(last["capture_seq"], 2)
                self.assertIn("截面最低点", last["clearance_error"])
                self.assertAlmostEqual(last["actual"]["position_m"][2], POSE.position_m[2] - .0048)
                self.assertNotIn("rejected_plans", data)
                self.assertIn("上一步已经执行", request["messages"][0]["content"])
                if not settled:
                    # The new rim estimate alone would clear the obstruction.
                    reply["rim_m"][2] -= .003
                reply.update(action="move", position_m=POSE.position_m, rpy_deg=POSE.rpy_deg)
            elif data["stage"] in ("approach", "fine"):
                self.assertNotIn("clearance_error", data.get("last_move", {}))
                reply.update(data["current"]["left"], action="near" if data["stage"] == "approach" else "aligned")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with patch.object(self.http, "_call", side_effect=drift), \
                patch.object(self.http, "capture", side_effect=fresh), self.session as driver:
            align(driver, self.planner, ARM, approach_only=not settled)

    def test_blocked_start_stops_before_even_a_retryable_target(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=LIP-[0., 0., .040])
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="move")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "瓶身包络与量筒净空不足"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.api.chat.completions.create.call_count, 2)
        self.assertEqual(self.http.pose_count, 0)

    def test_replan_unsent_step_reports_reason_and_only_moves_to_new_target(self):
        self.offset()
        stages = []
        def respond(**request):
            data = unpack(request)
            stage = data["stage"]
            stages.append(stage)
            reply = self.observation(data)
            if stage == "approach":
                reply.update(data["current"]["left"], action="near")
            if stage == "fine":
                if data["capture_seq"] == 3:
                    reply.update(action="move", position_m=POSE.position_m, rpy_deg=[30., 0., 1.6])
                elif data["capture_seq"] == 4:
                    self.assertEqual(self.http.pose_count, 0)
                    self.assertIn("rejected_plans", request["messages"][0]["content"])
                    failure, = data["rejected_plans"]
                    self.assertFalse(failure["motion_sent"])
                    self.assertEqual(failure["capture_seq"], 3)
                    self.assertEqual(failure["target"]["rpy_deg"], [30., 0., 1.6])
                    self.assertIn("1.600°", failure["error"])
                    self.assertEqual(data["limits"]["step_deg"], 1.)
                    reply.update(action="move", position_m=POSE.position_m, rpy_deg=POSE.rpy_deg)
                else:
                    self.assertNotIn("rejected_plans", data)
                    self.assertTrue(data["last_move"]["motion_sent"])
                    reply.update(data["current"]["left"], action="aligned")
            if stage == "pivot":
                self.assertNotIn("rejected_plans", data)
                self.assertNotIn("last_move", data)
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(stages, ["grip", "approach", "fine", "fine", "fine", "pivot"])
        self.assertEqual(self.http.pose_count, 1)
        self.assertFalse(self.http.commands)

    def test_executed_step_using_headroom_is_reported_as_executed(self):
        start = make_pose(np.array(POSE.position_m)+[.016, 0., 0.], rotation(POSE))
        self.http.q = ARM.solve(start, Q)
        self.http.positions["left"] = start
        original = self.http._call
        def settle(path, body=None, **kw):
            result = original(path, body, **kw)
            if path == "pose":
                self.http.positions["left"], self.http.q = POSE, Q
            return result

        def respond(**request):
            data = unpack(request)
            reply = self.observation(data)
            if data["capture_seq"] == 2:
                reply.update(action="move", position_m=(np.array(POSE.position_m)+[.006, 0, 0]).tolist(),
                             rpy_deg=POSE.rpy_deg)
            elif data["stage"] == "approach":
                self.assertNotIn("rejected_plans", data)
                last = data["last_move"]
                self.assertTrue(last["motion_sent"])
                self.assertEqual(data["current"]["left"], last["actual"])
                self.assertNotEqual(data["current"]["left"], last["target"])
                self.assertAlmostEqual(last["planned"]["pinch_m"], .010)
                self.assertAlmostEqual(last["measured"]["pinch_m"], .016)
                self.assertIn("步长超限", last["tracking_note"])
                reply.update(data["current"]["left"], action="near")
            elif data["stage"] == "fine":
                reply.update(data["current"]["left"], action="aligned")
            return answer(reply)
        self.api.chat.completions.create.side_effect = respond
        with patch.object(self.http, "_call", side_effect=settle), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 1)

    def test_replans_are_bounded_without_submitting_any_motion(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data)
            if data["stage"] == "approach":
                xyz = list(POSE.position_m)
                xyz[0] += .02 + .001*data["capture_seq"]
                reply.update(action="move", position_m=xyz, rpy_deg=POSE.rpy_deg)
            return answer(reply)
        self.api.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "重规划次数耗尽"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.api.chat.completions.create.call_count, 4)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_executed_step_exceeding_hard_limit_never_retries(self):
        start = make_pose(np.array(POSE.position_m)-[0., .0105, 0.], rotation(POSE))
        self.http.q = ARM.solve(start, Q)
        self.http.positions["left"] = start
        original = self.http._call
        def overshoot(path, body=None, **kw):
            result = original(path, body, **kw)
            if path == "pose":
                actual = replace(POSE, rpy_deg=(30., 0., -.5))
                self.http.positions["left"] = actual
                self.http.q = ARM.solve(actual, self.http.q)
            return result

        def respond(**request):
            data = unpack(request)
            reply = self.observation(data)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="near")
            elif data["stage"] == "fine":
                reply.update(action="move", position_m=(np.array(POSE.position_m)-[0., .0035, 0.]).tolist(),
                             rpy_deg=POSE.rpy_deg)
            return answer(reply)
        self.api.chat.completions.create.side_effect = respond
        with patch.object(self.http, "_call", side_effect=overshoot), \
                self.assertRaisesRegex(RobotError, "已执行，实测步长超限，末端 10.500"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.api.chat.completions.create.call_count, 3)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_near_does_not_require_matching_reference_or_skip_fine(self):
        self.offset()
        distant = replace(POSE, position_m=(.2, .1, .1), rpy_deg=(0., 0., 0.))
        self.planner.ref = replace(self.ref, view=replace(self.ref.view, left=distant))
        stages = []

        def false_positive(**request):
            data = unpack(request)
            stages.append(data["stage"])
            self.assertGreater(data["reference_difference"]["pinch_distance_m"], .06)
            reply = self.observation(data)
            if data["stage"] != "grip":
                reply.update(data["current"]["left"], action="near" if data["stage"] == "approach" else "aligned")
            return answer(reply)

        self.api.chat.completions.create.side_effect = false_positive
        with self.assertRaisesRegex(RobotError, "中心上方"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(stages, ["grip", "approach", "fine"])
        self.assertFalse(self.http.commands)

    def test_stale_or_oversized_plan_rejected(self):
        for seq, delta in ((3, 0), (2, .03)):
            def respond(**request):
                data = unpack(request)
                reply = self.observation(data)
                if data["stage"] == "approach":
                    reply.update(capture_seq=seq, action="move", rpy_deg=POSE.rpy_deg,
                                 position_m=(np.array(POSE.position_m)+[delta, 0, 0]).tolist())
                return answer(reply)

            self.api.chat.completions.create.side_effect = respond
            with self.assertRaises(RobotError), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def test_approach_discards_unsent_plan_and_recaptures_after_drift(self):
        for when in ("planning", "before_post"):
            self.http.positions["left"], self.http.q = POSE, Q
            frames = []
            shifted = Q.copy()
            shifted[5] += np.deg2rad(.525)

            def drift():
                self.http.q = shifted
                self.http.positions["left"] = ARM.fk(shifted)

            def respond(**request):
                data = unpack(request)
                reply = self.observation(data, rim=J6_RIM)
                if data["stage"] == "approach":
                    frames.append(data["capture_seq"])
                    if len(frames) == 1:
                        reply.update(action="move", position_m=(np.array(POSE.position_m)+[.002, 0., 0.]).tolist(),
                                     rpy_deg=POSE.rpy_deg)
                        if when == "planning":
                            drift()
                    else:
                        self.assertNotIn("last_move", data)
                        self.assertAlmostEqual(data["j6_preview"]["start_j6_deg"], 30.525)
                        self.assertAlmostEqual(data["current"]["left"]["rpy_deg"][0], 30.525)
                        reply.update(data["current"]["left"], action="j6_ready")
                return answer(reply)

            self.api.chat.completions.create.side_effect = respond
            with self.subTest(when=when), monitored(self.http, self.cal, self.http, SimpleNamespace) as driver:
                move = driver.move

                def before_post(target):
                    if when == "before_post":
                        drift()
                    return move(target)

                with patch.object(driver, "move", side_effect=before_post):
                    result = align(driver, self.planner, ARM, approach_only=True)
                self.assertEqual(frames, [2, 3])
                self.assertEqual(result.moves, 0)
                self.assertAlmostEqual(result.joints_deg[5], 30.525)
                self.assertEqual(self.http.pose_count, 0)
                self.assertFalse(self.http.commands)

    def test_repeated_pose_drift_stops_without_submitting_stale_target(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=J6_RIM)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="j6_ready")
                self.http.q = self.http.q.copy()
                self.http.q[5] += np.deg2rad(.525)
                self.http.positions["left"] = ARM.fk(self.http.q)
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "重新采图次数耗尽.*采图后.*0.525°"), self.session as driver:
            align(driver, self.planner, ARM, approach_only=True)
        self.assertEqual(self.api.chat.completions.create.call_count, 4)
        self.assertEqual(self.http.pose_count, 0)

    def test_lost_pose_reply_recovers_once_and_still_checks_settled_feedback(self):
        self.offset()
        self.http.lost_pose_replies.add(1)
        with self.session as driver:
            align(driver, self.planner, ARM)
            self.assertFalse(driver.adjusting)
        self.assertEqual(self.http.pose_count, 1)
        self.assertNotIn("stop", dict(self.http.calls))

    def test_verified_unsent_502_replans_from_fresh_approach_frame(self):
        self.http.lost_pose_replies.add(1)
        self.http.pose_failures[1] = dict(state="failed", phase="planning", progress=0.,
                                          error="路径不可达，未下发运动")
        frames = []

        def plan(**request):
            data = unpack(request)
            reply = self.observation(data, rim=J6_RIM)
            if data["stage"] == "approach":
                frames.append(data["capture_seq"])
                if len(frames) == 1:
                    reply.update(action="move", position_m=(np.array(POSE.position_m)+[.002, 0., 0.]).tolist(),
                                 rpy_deg=POSE.rpy_deg)
                else:
                    failure, = data["rejected_plans"]
                    self.assertFalse(failure["motion_sent"])
                    self.assertIn("502", failure["error"])
                    reply.update(data["current"]["left"], action="j6_ready")
            return answer(reply)

        self.api.chat.completions.create.side_effect = plan
        with self.session as driver:
            result = align(driver, self.planner, ARM, approach_only=True)
            self.assertFalse(driver.adjusting)
        self.assertEqual(frames, [2, 3])
        self.assertEqual(result.moves, 0)
        self.assertEqual(self.http.pose_count, 1)

    def test_failed_job_no_retry(self):
        self.offset()
        self.http.pose_failures[1] = dict(state="failed", error="reject")
        with self.assertRaisesRegex(RobotError, "reject"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_unstable_feedback_after_success_stops_before_replanning(self):
        self.offset()
        original = self.http.ready
        samples = 0
        def moving(**kwargs):
            nonlocal samples
            status = original(**kwargs)
            if status["job"].get("state") == "succeeded":
                samples += 1
                if samples == 2:
                    status["readings"]["left_pose"]["pose"]["position"]["x"] += .002
            return status

        with patch.object(self.http, "ready", side_effect=moving), \
                self.assertRaisesRegex(RobotError, "指垫偏差 2.000"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 1)
        self.assertEqual(self.api.chat.completions.create.call_count, 3)
        self.assertFalse(self.http.commands)

    def test_slip_while_planning(self):
        self.offset()
        def slip(**request):
            self.http.grips["left"] -= .08
            return self.respond(**request)
        self.api.chat.completions.create.side_effect = slip
        with self.assertRaisesRegex(RobotError, "开度"), self.session as driver:
            align(driver, self.planner, ARM)
        self.assertEqual(self.http.pose_count, 0)

    def test_lease_loss_interrupts_sequence(self):
        with self.assertRaisesRegex(RobotError, "控制权丢失"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            original = driver.send

            def lose_lease(target):
                original(target)
                driver._held(self.http.readings() | {"mine": False})

            with patch.object(driver, "send", side_effect=lose_lease):
                ctrl.tilt_to(45, 10)
        self.assertEqual(len(self.http.commands), 1)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_stale_pivot_after_disturbance(self):
        with self.assertRaisesRegex(RobotError, "支点"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            self.http.q = Q+np.deg2rad([1, 0, 0, 0, 0, 0])
            self.http.positions["left"] = ARM.fk(self.http.q)
            ctrl.tilt_to(35, 12)
        self.assertFalse(self.http.commands)

    def test_missed_deadline_and_closed_session(self):
        with self.assertRaisesRegex(RobotError, "轨迹发送超时"), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            with patch("grab_and_move.pivot_control.monotonic", side_effect=[0, 0, .5]):
                ctrl.tilt_to(45, 10)
        self.assertFalse(self.http.commands)
        with self.assertRaises(RobotError):
            driver.send(Q)

    def test_rejected_command_stops(self):
        with self.assertRaises(RobotError), self.session as driver:
            ctrl = TiltController(driver, ARM, establish())
            with patch.object(self.http, "set_joint_positions", return_value=SimpleNamespace(is_success=False)) as send:
                with self.assertRaisesRegex(RobotError, "SDK 拒绝"):
                    ctrl.tilt_to(31, 10)
                send.assert_called_once()
        self.assertFalse(self.http.commands)
        self.assertEqual([p for p, _ in self.http.calls].count("stop"), 1)

    def test_preview_is_offline(self):
        with patch("grab_and_move.test.live_pivot.calibration", return_value=self.cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP") as http:
            main(["--reference", str(self.root), "--tilt", "45.1", "20"])
            main(["--reference", str(self.root), "--approach-only"])
            http.assert_not_called()

    def test_approach_only_rejects_conflicting_modes_before_io(self):
        with patch("grab_and_move.test.live_pivot.calibration") as load, patch("sys.stderr"), \
             patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            for flags in (["--execute", "--approach-only", "--tilt", "42.5", "5"],
                          ["--check", "--confirmation-mode", "free"],
                          ["--capture", "--confirmation-mode", "free"],
                          ["--execute", "--tilt", "42.5", "5", "--confirmation-mode", "free"],
                          ["--approach-only", "--confirmation-mode", "free"],
                          ["--approach-only", "--check"], ["--approach-only", "--capture"], ["--execute"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit) as result:
                    main(["--server", "offline", *flags])
                self.assertEqual(result.exception.code, 2)
            load.assert_not_called()

    def test_approach_only_accepts_future_alignment_without_current_alignment(self):
        self.assertGreater(np.linalg.norm((LIP-J6_RIM)[:2]), .01)
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=J6_RIM)
            if data["stage"] == "approach":
                self.assertEqual(data["j6_preview"]["pour_tilt_deg"], J6_POUR_TILT_DEG)
                self.assertIn("J1–J5 固定", request["messages"][0]["content"])
                reply.update(data["current"]["left"], action="j6_ready")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with self.session as driver:
            result = align(driver, self.planner, ARM, approach_only=True)
        self.assertEqual(result.moves, 0)
        np.testing.assert_allclose(result.joints_deg, np.rad2deg(Q), atol=1e-8)
        self.assertAlmostEqual(result.preview.end_j6_deg, J6_POUR_TILT_DEG)
        self.assertAlmostEqual(result.angle_deg, BOTTLE.angle(POSE))
        self.assertEqual(self.api.chat.completions.create.call_count, 2)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)
        self.assertIsNone(self.http._token)

    def test_j6_rejects_current_lip_over_rim_when_future_lip_misses(self):
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data)
            if data["stage"] == "approach":
                if data["capture_seq"] > 2:
                    self.assertIn("预计出液点偏离", data["rejected_plans"][-1]["error"])
                    self.assertNotIn("previous_rim_minus_lip_m", data)
                    self.assertGreater(data["previous_rim_minus_pour_lip_m"][1], .01)
                reply.update(data["current"]["left"], action="j6_ready")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "重规划次数耗尽.*预计出液点偏离"), self.session as driver:
            align(driver, self.planner, ARM, approach_only=True)
        self.assertEqual(self.http.pose_count, 0)
        self.assertFalse(self.http.commands)

    def prepared(self):
        self.http.q = np.deg2rad(POUR_POSE_DEG["left"])
        self.http.positions["left"] = ARM.fk(self.http.q)
        self.http.job = dict(id="prepared", kind="joints", state="cancelled", progress=1.,
                             finished=self.http.t, error=None)
        self.http.component_errors = {"body", "left_gripper", "right_gripper"}

    def test_check_cli_uses_real_preparation_targets_without_acquiring(self):
        self.prepared()
        with patch("grab_and_move.test.live_pivot.calibration", return_value=self.cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP", return_value=self.http), \
             patch("builtins.input", return_value="verified") as ask:
            main(["--reference", str(self.root), "--server", "offline", "--check"])
            ask.assert_called_once()
            self.assertIn("verified", ask.call_args.args[0])
        self.assertFalse(self.http.calls)
        self.api.chat.completions.create.assert_not_called()

    def test_approach_only_cli_stops_at_j6_ready_and_releases(self):
        self.prepared()
        start = self.http.positions["left"]
        goal = make_pose(np.array(start.position_m)+[.004, 0., 0.], rotation(start))
        initial = preview_j6(ARM, BOTTLE, np.rad2deg(self.http.q).tolist())
        rim = np.array(initial.pour_lip_m)+[.004, 0., -.09]
        stages = []

        def respond(**request):
            data = unpack(request)
            stages.append(data["stage"])
            reply = self.observation(data, rim=rim)
            if data["stage"] == "approach":
                if data["capture_seq"] == 3:
                    self.assertIn("J6 起点未通过", data["rejected_plans"][0]["error"])
                    self.assertEqual(self.http.pose_count, 0)
                    reply.update(asdict(goal), action="move")
                else:
                    reply.update(data["current"]["left"], action="j6_ready")
            return answer(reply)

        self.api.chat.completions.create.side_effect = respond
        cal = self.cal | {"neutral_origin_m": dict(left=ARM.origin.tolist(), right=[.3, -.2, .5])}
        with patch("grab_and_move.test.live_pivot.calibration", return_value=cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP", return_value=self.http), \
             patch("grab_and_move.test.live_pivot.TiltController") as tilt, \
             patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"), \
             patch("openai.OpenAI") as client, patch("builtins.input") as ask, \
             patch("grpc.insecure_channel"), patch("x2robot.sdk.SystemStub") as system, \
             patch("x2robot.sdk.LeftArmControllerStub", return_value=self.http):
            client.return_value.__enter__.return_value = self.api
            system.return_value.get_model_type.return_value.model_type = 2
            handoff = self.root / "approach.json"
            main(["--reference", str(self.root), "--server", "offline", "--approach-only", "--execute",
                  "--confirmation-mode", "free", "--approach-output", str(handoff)])
            record = json.loads(handoff.read_text())
            self.assertEqual(record["side"], "left")
            np.testing.assert_allclose(record["joints_deg"], np.rad2deg(self.http.q))
            np.testing.assert_allclose(record["rim_m"], rim)
            ask.assert_not_called()
            tilt.assert_not_called()
        self.assertEqual(stages, ["grip", "approach", "approach", "approach"])
        self.assertEqual(self.http.pose_count, 1)
        np.testing.assert_allclose(self.http.positions["left"].position_m, goal.position_m)
        self.assertFalse(self.http.commands)
        self.assertIsNone(self.http._token)
        self.assertEqual([p for p, _ in self.http.calls if p != "control/heartbeat"],
                         ["control/acquire", "pose", "control/release"])

    def test_restart_after_left_pose_requires_success_and_still_near_preparation(self):
        self.prepared()
        self.http.component_errors.clear()
        self.http.job.update(kind="pose-left", side="left", state="succeeded")
        self.http.q = np.deg2rad(np.array(POUR_POSE_DEG["left"]) + [-.352, 2.124, -.6, .191, .532, 1.897])
        self.http.positions["left"] = ARM.fk(self.http.q)
        precheck(self.http, self.cal, prepared=True)
        for change in [dict(kind="pose-right"), dict(state="cancelled"), dict(error="halt"),
                       dict(progress=.5), dict(finished=self.http.t+30)]:
            with self.subTest(change=change), patch.dict(self.http.job, change), self.assertRaises(RobotError):
                precheck(self.http, self.cal, prepared=True)
        self.http.q[1] += np.deg2rad(2.)
        with self.assertRaisesRegex(RobotError, "关节偏差"):
            precheck(self.http, self.cal, prepared=True)
        self.assertFalse(self.http.calls)

    def test_site_warning_rejection_or_changed_state_prevents_takeover(self):
        self.prepared()
        with patch("builtins.input", return_value="no"), self.assertRaisesRegex(RobotError, "verified"):
            precheck(self.http, self.cal, prepared=True)
        def disturb(_):
            self.http.q[0] += np.deg2rad(4.)
            return "verified"
        with patch("builtins.input", side_effect=disturb), self.assertRaisesRegex(RobotError, "关节偏差"):
            precheck(self.http, self.cal, prepared=True)
        self.prepared()
        self.http.active_errors = 1
        with patch("builtins.input") as ask, self.assertRaisesRegex(RobotError, "健康"):
            precheck(self.http, self.cal, prepared=True)
        ask.assert_not_called()
        self.assertFalse(self.http.calls)

    def test_free_does_not_extend_to_virtual_pivot_rotation(self):
        with patch("grab_and_move.test.live_pivot.PickHTTP") as http, self.assertRaisesRegex(RobotError, "仅适用于"):
            with open_pour("offline.invalid", self.root, client=self.api, model="offline",
                           confirmation=ConfirmationFree()):
                self.fail("不应进入旋转会话")
        http.assert_not_called()

    def test_free_rechecks_before_takeover_and_rejects_new_faults(self):
        self.prepared()
        self.http.component_errors = {"body"}
        initial = self.http.readings()
        for fault in ("estopped", "active_error_count", "has_power_fault", "left_arm", "left_gripper"):
            changed = self.http.readings()
            health = changed["readings"]["health"]
            if fault == "estopped":
                changed["estopped"] = True
            elif fault == "active_error_count":
                health["health"][fault] = 1
            elif fault == "has_power_fault":
                health["energy"][fault] = True
            else:
                health["safety"]["component_health"][fault] = "error"
            with self.subTest(fault=fault), patch("builtins.input") as ask, \
                    patch.object(self.http, "ready", side_effect=[initial, changed]) as ready:
                with self.assertRaisesRegex(RobotError, "健康"):
                    precheck(self.http, self.cal, prepared=True, confirmation=ConfirmationFree())
                self.assertEqual(ready.call_count, 2)
                ask.assert_not_called()
        self.assertFalse(self.http.calls)

    def test_new_component_error_aborts_after_verification(self):
        self.prepared()
        self.http.component_errors = {"body"}
        with patch("builtins.input", return_value="verified"):
            warnings = precheck(self.http, self.cal, prepared=True)
        with self.assertRaisesRegex(RobotError, "left_gripper"), \
                monitored(self.http, self.cal, self.http, SimpleNamespace, warnings=warnings) as driver:
            driver.capture(1)
            self.http.component_errors.add("left_gripper")
            driver.recheck()
        self.assertFalse(self.http.commands)
        self.assertEqual([p for p, _ in self.http.calls][-2:], ["stop", "control/release"])

    def test_external_session_uses_same_robot_and_releases(self):
        self.prepared()
        pose = self.http.positions["left"]
        lip, _ = BOTTLE.lip_geometry(pose, ARM.tcp)
        def respond(**request):
            data = unpack(request)
            reply = self.observation(data, rim=lip-[0., 0., .09])
            if data["stage"] in ("approach", "fine"):
                reply.update(data["current"]["left"], action="near" if data["stage"] == "approach" else "aligned")
            return answer(reply)
        self.api.chat.completions.create.side_effect = respond
        cal = self.cal | {"neutral_origin_m": dict(left=ARM.origin.tolist(), right=[.3, -.2, .5])}
        with patch("grab_and_move.test.live_pivot.calibration", return_value=cal), \
             patch("grab_and_move.test.live_pivot.PickHTTP", return_value=self.http), \
             patch("builtins.input", return_value="verified") as ask, \
             patch("grpc.insecure_channel") as connect, \
             patch("x2robot.sdk.SystemStub") as system, \
             patch("x2robot.sdk.LeftArmControllerStub", return_value=self.http):
            system.return_value.get_model_type.return_value.model_type = 2
            with open_pour("offline.invalid", self.root, client=self.api, model="offline") as ctrl:
                ask.assert_called_once()
                self.assertAlmostEqual(ctrl.tilt_to(31.25, 20.).angle_deg, 31.25, delta=.01)
                self.assertTrue(self.http._token)
            self.assertIsNone(self.http._token)
            self.assertEqual(connect.call_args.args[0], "offline.invalid:50051")
            count = len(self.http.commands)
            with self.assertRaises(RobotError):
                ctrl.tilt_to(30, 5)
            self.assertEqual(len(self.http.commands), count)
