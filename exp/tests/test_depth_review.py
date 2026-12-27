"""Offline tests of camera evidence and stationary path approval."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from execution.supervisor import Supervisor
from grasp.x1_real_kinematics import pinch_pose
from navigation.navigation import DepthView, fuse_views
from navigation.station_motion import Blocked, ObservationMissing, Scene
from safety.official_enclosures import COLLIDERS, finger_gap
from tasks.session import Supervised


BOUNDS = [-2., -2., 0., 2., 2., 2.]
MODEL = Path(__file__).resolve().parents[1]/"data/ex001-model/geometry.json"


class DepthReview(unittest.TestCase):
    def setUp(self):
        self.mapper = SimpleNamespace(K_depth=np.array([[100.,0,3],[0,100.,3],[0,0,1]]),
                                      D_depth=np.zeros(5))
        self.site = dict(support_z_m=.76, margin_m=.015, verified_bounds_m=BOUNDS)
        self.g = Supervisor(Mock(), Mock(), self.site, Mock())
        self.b = dict(q_left=[0,1,-1,0,0,0], q_right=[0,1,-1,0,0,0],
                      grip_right_rad=.4, grip_left_rad=.4, lift_m=.4, head_pitch_yaw_rad=[0,0])
        self.g.origin = np.zeros(3)
        self.g.current = Mock(return_value=self.b)

    def view(self, depth, points=None):
        if points is None:
            points = [[0., 0., depth*.001]]
        return DepthView(np.asarray(points), np.full((7,7), depth, np.uint16), np.eye(4))

    def test_only_sparse_point_with_two_distinct_farther_views_is_retired(self):
        first, far, other = self.view(600), self.view(700), self.view(701)
        def fuse(*views):
            return fuse_views(views, self.mapper, .015, Mock())
        self.assertEqual(len(fuse(first, far, other)), 2)
        for uncertain in [far, self.view(0), self.view(2500), self.view(550), self.view(611)]:
            self.assertEqual(len(fuse(first, far, uncertain)), 3)
        edge = self.view(702)
        edge.depth[4,4] = 0
        self.assertEqual(len(fuse(first, far, edge)), 3)
        self.assertEqual(len(fuse(first, self.view(602), far, other)), 4)
        dense = self.view(600, [[i*.001,0,.6] for i in range(5)])
        self.assertEqual(len(fuse(dense, far, other)), 7)
        far.camera[0,3] = .5
        self.assertEqual(len(fuse(first, far, other)), 3)

    @patch("execution.supervisor.nav.odom", return_value=np.zeros(3))
    @patch("execution.supervisor.nav.surface")
    def test_recheck_runs_entire_check_again_and_keeps_new_obstacles(self, surface, odom):
        g = self.g
        g.turn = Path(".")
        g.c.mapper = self.mapper
        g.c.capture_step_observation.return_value = dict(body=self.b)
        shapes = ([(np.array([0., 0., .6]), .02, "arm")], [])
        with patch("navigation.station_motion.enclosures", return_value=shapes):
            def check():
                g._check_stationary(self.b, iter([self.b]))
            for last in (self.view(701), self.view(701, [[.01, 0., .6]])):
                g.views = [self.view(600)]
                g.points = g.views[0].points
                stream = iter([self.view(700), last])
                surface.side_effect = lambda *a, views: views.append(next(stream))
                if last.points[0,0] == 0:
                    check()
                else:
                    with self.assertRaisesRegex(Blocked, "Candidate conflict"):
                        check()
        self.assertEqual(g.c.capture_step_observation.call_count, 4)
        g.c.robot.chassis.set_velocity.assert_not_called()

    def test_support_contact_only_for_bottle(self):
        g, b = self.g, self.b
        pos, rot = pinch_pose("right", b["q_right"], b["lift_m"])
        g.payload = dict(arm="right", offset=.042, axis_local=rot.inv().apply([0,0,1]),
                         height=.126, radius=.0305, grip=.4, trial_verified=True)
        g.contact_plane = pos[2]-.042
        center = np.array([*pos[:2], g.contact_plane])
        g.points = center + [[.04,0,0],[-.04,0,0],[0,.04,.001]]
        c = dict(scene=dict(obstacles_xyr_top_m=[]))
        def approve():
            return g.approve_path(c, b, dict(arm="right"), [np.array(b["q_right"])])
        self.assertTrue(approve())
        g.points[-1,2] += .005
        with self.assertRaisesRegex(Blocked, "bottle"):
            approve()
        g.points = g.points[-1:] - [0,0,.005]
        with self.assertRaisesRegex(Blocked, "bottle"):
            approve()
        g.points = center + [[.04,0,0],[-.04,0,0],[0,.04,.001]]
        g.contact_plane += .001
        with self.assertRaisesRegex(Blocked, "penetrate"):
            approve()
        with self.assertRaises(Blocked):
            Scene(np.empty((0,3)), BOUNDS)

    @patch("tasks.session.save")
    @patch("tasks.session.observe", return_value=({}, None))
    def test_capture_retries_only_missing_observations(self, observe, save):
        c, g = self.g.c, self.g
        c.check_health.return_value = dict(motion=dict(is_moving=False, is_navigating=False))
        c.capture_step_observation.return_value = dict(step_dir="observation")
        g.measure_scene = Mock(side_effect=[ObservationMissing("missing"), dict(obstacles_xyr_top_m=[])])
        backend = Supervised(c, g, {})
        with TemporaryDirectory() as tmp:
            backend.capture(Path(tmp))
            self.assertEqual(c.capture_step_observation.call_count, 2)
            g.measure_scene.side_effect = RuntimeError("fault")
            with self.assertRaisesRegex(RuntimeError, "fault"):
                backend.capture(Path(tmp))
            self.assertEqual(c.capture_step_observation.call_count, 3)

    @unittest.skipUnless(MODEL.is_file(), "local EX001 mesh unavailable")
    def test_all_finger_vertices_inside_refined_enclosures(self):
        model = json.loads(MODEL.read_text())
        for i in (35,36,44,45):
            name, offset, half = COLLIDERS[i]
            mesh = model["colliders"][i]
            self.assertEqual(name, mesh["link"])
            local = (np.asarray(mesh["points"])-offset[:3,3]) @ offset[:3,:3]
            box = (abs(local)-half).max(axis=1)
            self.assertLessEqual(finger_gap(local, f"{name}_{i}", box).max(), 1e-8)
