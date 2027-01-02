"""标准路线校验、纯控制器边界及带执行延迟的双向离线测试。"""

from dataclasses import replace
from itertools import product
import json
from math import cos, degrees, pi, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from grab_and_move.routes import BaseGoal, ROUTES, ROUTE_DIR, load_standard_route, route_path
from grab_and_move.tracking import (MAX_V, MAX_W, TrackingError, pose_error,
                                    track_drive, track_rotation)
from grab_and_move.test.simulate_tracking import CASES, errors, simulate


# 保留原有仿真精度要求，独立于实机的阶段验收容差。
SIMULATION_ERROR_LIMIT_CM = (5, 2, 3, 2, 2)


class TrackingTests(TestCase):
    def test_invalid_routes(self):
        with TemporaryDirectory() as tmp:
            name = "to_tray_2"
            path = route_path(Path(tmp), name)
            for target, key, value in [
                (None, "frame", "odom"), (None, "map_name", "wrong"), (None, "version", 1),
                (None, "route", "return_home"), (None, "goal", [0., 0., 0.]),
                (None, "start", [0., 0., float("nan")]), (None, "stages", []),
                (0, "kind", "DRIVE"), (1, "reference", []), (1, "length_m", 2.),
                (1, "stage", 4), (2, "delta_yaw_rad", 0), (3, "start", [1., 2., 3.])
            ]:
                data = json.loads(route_path(ROUTE_DIR, name).read_text())
                (data if target is None else data["stages"][target])[key] = value
                path.write_text(json.dumps(data))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    load_standard_route(name, Path(tmp))

    def test_rotation_wrap_limits_and_offset(self):
        p = BaseGoal(0., 0., radians(179))
        q = replace(p, yaw_rad=radians(-179))
        self.assertAlmostEqual(degrees(pose_error(p, q)[1]), 2.)
        self.assertGreater(track_rotation(p, q).w, 0)
        self.assertLess(track_rotation(q, p).w, 0)
        self.assertEqual(track_rotation(p, replace(q, yaw_rad=0)).w, -MAX_W)
        self.assertTrue(track_rotation(p, p).reached)
        offset = replace(p, x_m=.04)
        self.assertEqual(track_rotation(offset, q), track_rotation(p, q))
        self.assertTrue(track_rotation(offset, p).reached)
        for bad in (replace(p, x_m=float("inf")), replace(p, yaw_rad=float("nan"))):
            with self.assertRaises(TrackingError):
                track_rotation(bad, p)

    def test_steering_and_progress(self):
        stage = load_standard_route("to_tray_2").stages[1]
        p = stage.reference[2]
        left, s = track_drive(replace(p, x_m=p.x_m+.025), stage, 0.)
        right, _ = track_drive(replace(p, x_m=p.x_m-.025), stage, 0.)
        self.assertLess(left.w, 0)
        self.assertGreater(right.w, 0)
        self.assertGreater(s, 0.)
        self.assertEqual(track_drive(stage.reference[1], stage, s)[1], s)
        stop, _ = track_drive(stage.goal, stage, stage.length_m)
        self.assertTrue(stop.reached)
        self.assertEqual((stop.v, stop.w), (0., 0.))
        for bad, progress in [(replace(p, x_m=.6), 0.), (stage.goal, 0.),
                              (replace(p, yaw_rad=p.yaw_rad+pi), 0.), (p, float("nan")),
                              (replace(stage.goal, y_m=stage.goal.y_m-.04), stage.length_m)]:
            with self.assertRaises(TrackingError):
                track_drive(bad, stage, progress)

    def test_drive_still_tracks_at_25_mm_and_rejects_overshoot(self):
        for name in ROUTES:
            for stage in load_standard_route(name).stages[1::2]:
                goal = stage.goal
                dx, dy = .025*cos(goal.yaw_rad), .025*sin(goal.yaw_rad)
                before = replace(goal, x_m=goal.x_m-dx, y_m=goal.y_m-dy)
                after = replace(goal, x_m=goal.x_m+dx, y_m=goal.y_m+dy)
                command, _ = track_drive(before, stage, stage.length_m-.025)
                self.assertGreater(command.v, 0.)
                self.assertFalse(command.reached)
                with self.assertRaisesRegex(TrackingError, "越过终点"):
                    track_drive(after, stage, stage.length_m)

    def test_side_specific_docks(self):
        out, back = (load_standard_route(name, arm="right") for name in ROUTES)
        self.assertEqual(out.goal, BaseGoal(1.07121081, -1.11048459, 1.63848309))
        self.assertEqual(out.goal, back.start)
        self.assertEqual(out.start, back.goal)
        for route in (out, back):
            left = load_standard_route(route.name, arm="left")
            self.assertEqual(left, load_standard_route(route.name))
            self.assertEqual(route.stages[2], left.stages[2])
            self.assertEqual(route.start, route.stages[0].start)
            self.assertEqual(route.goal, route.stages[-1].goal)
            for a, b in zip(route.stages, route.stages[1:]):
                self.assertEqual(a.goal, b.start)
            for drive in route.stages[1::2]:
                self.assertEqual(drive.start, drive.reference[0])
                self.assertEqual(drive.goal, drive.reference[-1])
                self.assertAlmostEqual(drive.length_m, sum(a.distance(b) for a, b in
                                                          zip(drive.reference, drive.reference[1:])))

    def test_full_routes_and_perturbations(self):
        for name, arm in product(ROUTES, ("left", "right")):
            route = load_standard_route(name, arm=arm)
            for case in CASES:
                for seed in range(30 if case.noise else 1):
                    with self.subTest(name=name, arm=arm, case=case.name, seed=seed):
                        trace = simulate(route, case, seed=seed)
                        for i, (cm, deg) in enumerate(errors(route, trace), 1):
                            self.assertLessEqual(cm, SIMULATION_ERROR_LIMIT_CM[i-1])
                            self.assertLessEqual(abs(deg), 1 if i%2 else 3)
                        self.assertTrue(all(0 <= v <= MAX_V*case.v_gain and abs(w) <= MAX_W*case.w_gain
                                            for _, _, v, w in trace))

    def test_repeated_trips_carry_actual_pose(self):
        start = None
        for _ in range(3):
            for name in ROUTES:
                route = load_standard_route(name)
                trace = simulate(route, CASES[0], start=start)
                start = trace[-1][1]
                self.assertLess(start.distance(route.goal), .02)

    def test_measured_turn_shifts(self):
        import csv
        from grab_and_move.route_execution import verify_end
        from grab_and_move.test.simulate_tracking import shift_trials

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn_shifts.csv"
            shift_trials(path)
            with path.open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 30)
        for row in rows:
            i = int(row["stage"])
            cm, deg = float(row["distance_cm"]), float(row["yaw_error_deg"])
            self.assertLessEqual(cm, SIMULATION_ERROR_LIMIT_CM[i-1])
            self.assertLessEqual(abs(deg), 1 if i%2 else 3)
            stage = load_standard_route(row["route"]).stages[i-1]
            with self.subTest(round=row["round"], route=row["route"], stage=i):
                verify_end(i, stage, cm/100, radians(deg))
