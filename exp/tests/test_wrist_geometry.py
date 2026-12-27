import unittest
from unittest.mock import Mock, patch

import numpy as np

from grasp.x1_real_kinematics import validate_joint_path
from navigation.navigation import surface
from safety.official_enclosures import frames, enclosures
from safety.wrist_geometry import DEFAULT_WRIST_CABLES, wrist_model


class WristGeometryTests(unittest.TestCase):
    def setUp(self):
        self.b = dict(q_left=[0, 1, -1, 0, 0, 0], q_right=[0, 1, -1, 0, 0, 0],
                      grip_left_rad=.4, grip_right_rad=.4, lift_m=.5, head_pitch_yaw_rad=[0, 0])
        self.link = 'right_arm_gripper_base_link'
        self.route = dict(points=[[0,0,0],[.1,0,0],[.1,.08,0]], radius_m=.005, excursion_m=.01)
        self.site = dict(cable_routes=dict(left=[self.route], right=[self.route]),
                         cable_measurement='synthetic coverage fixture')

    def test_swept_tube_including_bend_and_end_caps(self):
        model = wrist_model(self.site)
        balls = np.array(model['right'])
        for a, b in zip(self.route['points'], self.route['points'][1:]):
            for p in np.linspace(a, b, 101):
                self.assertTrue(np.any(np.linalg.norm(balls[:,:3]-p-[0,0,.015], axis=1) <= balls[:,3]))
        self.assertFalse(np.any(np.linalg.norm(balls[:,:3]-[0,.08,0], axis=1) <= balls[:,3]))
        for side in ('left', 'right'):
            t = frames(self.b)[side+'_arm_gripper_base_link']
            last = [p for p, _, n in enclosures(self.b, cables=model)[0] if n == side+'_wrist_cable'][-1]
            np.testing.assert_allclose(last, (t @ [.1,.08,0,1])[:3])

    def test_only_solid_core_removed(self):
        t = frames(self.b)[self.link]
        xyz = np.array([.55, -.6, .9])
        pos = (np.linalg.inv(t) @ [*xyz,1])[:3]
        fixed = dict(fixed_wrist_parts={self.link: [[*pos,.006,.02]]}, fixed_part_measurement='fixture')
        model = wrist_model(fixed)
        balls, _ = enclosures(self.b, cables=model)
        expected = [r for _, _, r in DEFAULT_WRIST_CABLES] * 2
        self.assertEqual([r for _,r,n in balls if n.endswith('wrist_cable')], expected)
        self.assertEqual([r for _,r,n in balls if n.endswith('_fixed')], [.02])
        self.route['points'] = [pos, pos+[.05,0,0]]
        model = wrist_model(dict(self.site, **fixed))
        points = np.array([xyz, xyz+[.009,0,0], xyz+t[:3,0]*.05])
        c = Mock()
        c.mapper.depth_cloud_in_base.return_value = None, points, None
        with patch('navigation.navigation.cv2.imread', return_value=np.ones((4,4), np.uint16)):
            result = surface(c, dict(body=self.b, step_dir='.'), np.zeros(3), None, cables=model)
        np.testing.assert_allclose(result, points[1:])

    def test_missing_or_invalid_evidence(self):
        for override in (dict(cable_measurement=' '), dict(cables={}), dict(cable_routes=dict(left=[],right=[]))):
            with self.assertRaises(ValueError):
                wrist_model(dict(self.site, **override))
        self.route['excursion_m'] = np.nan
        with self.assertRaises(ValueError):
            wrist_model(self.site)

    def test_dorsal_wrist_self_mask_preserves_pinch_and_table(self):
        fs = frames(self.b)
        t_left = fs['left_arm_gripper_base_link']
        dorsal_cable_pt = (t_left @ [.015, -.040, .095, 1.])[:3]
        pinch_bottle_pt = (t_left @ [.145, .0, .020, 1.])[:3]
        table_pt = np.array([.58, .12, .756])
        points = np.array([dorsal_cable_pt, pinch_bottle_pt, table_pt])
        c = Mock()
        c.mapper.depth_cloud_in_base.return_value = None, points, None
        with patch('navigation.navigation.cv2.imread', return_value=np.ones((4, 4), np.uint16)):
            result = surface(c, dict(body=self.b, step_dir='.'), np.zeros(3), None)
        np.testing.assert_allclose(result, np.array([pinch_bottle_pt, table_pt]))

    def test_factory_home_zero_zone_departure(self):
        home = np.array([0.0002, 0.0071, -0.0186, -0.0051, 0.0013, 0.0029])
        goal = np.array([-0.25, 1.45, -1.10, -0.45, 0.25, 0.0])
        ok, reason, pts = validate_joint_path('left', home, goal, .40, 0., .756,
                                              step_rad=.006, head_pitch_yaw_rad=[0., 0.])
        self.assertTrue(ok, reason)
        self.assertGreater(len(pts), 10)
        bad, msg, _ = validate_joint_path('left', home, np.array([0., -0.02, -0.5, 0., 0., 0.]),
                                          .40, 0., .756, step_rad=.006, head_pitch_yaw_rad=[0., 0.])
        self.assertFalse(bad)
        self.assertIn('Joint out of bounds', msg)
