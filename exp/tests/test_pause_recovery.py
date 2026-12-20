"""Offline sensor traces and interrupted GPT turns. No network or SDK writes."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from execution.recovery import recover
from execution.supervisor import SettlingTimeout, StationaryPause, Supervisor
from grasp.x1_real_kinematics import pinch_pose
from tasks.gpt_control import PythonSession, TrayTask
from tasks.run import settings

# Recorded IMU rates during a pause. Chassis motion flags are synthetic.
RATES = [-.004108896944671869, -.001969672739505768, .00019749137572944164,
         -.0008379934588447213, .0002299118641531095, .00022311360226012766, .00021695002214983106]


def reading(i, x=0., rate=0.):
    pose = NS(position=NS(x=x, y=0.), orientation=NS(z=0., w=1.))
    return NS(header=NS(stamp=NS(sec=i, nanosec=0)), pose=NS(pose=pose),
              angular_velocity=NS(z=rate))


def status():
    return dict(execution=dict(control_owner=None, operation_mode="sdk", system_uptime=20,
                               arm_state_left="idle", arm_state_right="idle"),
                health=dict(active_error_count=0), safety=dict(emergency_stop_active=False, fault_alerts=[]),
                motion=dict(is_moving=False, is_navigating=False, angular_velocity=0.,
                            linear_velocity=dict(x=0., y=0., resultant=0.)))


def interrupted_status():
    # Force seven unsettled chassis samples independently of IMU telemetry.
    for _ in range(7):
        s = status()
        s["motion"]["is_moving"] = True
        yield s
    while True:
        yield status()


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        def replace(name, **kwargs):
            p = patch(name, **kwargs)
            self.addCleanup(p.stop)
            return p.start()
        replace("sys.stdout", new=io.StringIO())
        replace("time.sleep")
        self.send = replace("navigation.navigation.velocity")
        self.cloud = replace("navigation.navigation.surface", return_value=np.array([[2.,2.,1.]]))
        self.laser = replace("navigation.navigation.lidar", return_value=np.array([[2.,2.,.24]]))
        self.c = Mock()
        self.c.check_health.side_effect = interrupted_status()
        self.body = dict(q_left=[0.]*6, q_right=[0.]*6, grip_left_rad=.4, grip_right_rad=.4,
                         head_pitch_yaw_rad=[0.,0.], lift_m=.4)
        self.c.read_live_joints_and_body.return_value = self.body
        self.c.mapper.rgb_h, self.c.mapper.rgb_w = 32, 48
        def capture(tag, output_root):
            self.assertTrue(self.g.pause_reason)
            folder = output_root/tag
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder/"head_rgb.jpg"), np.zeros((32,48,3), np.uint8))
            cv2.imwrite(str(folder/"head_depth.png"), np.ones((32,48), np.uint16)*801)
            return dict(step_dir=str(folder), body=self.body)
        self.c.capture_step_observation.side_effect = capture
        self.odom = self.c.robot.chassis.get_odometry
        self.imu = self.c.robot.imu.get_chassis_imu
        self.odom.side_effect = [reading(i, .0000652 if i == 1 else 0.) for i in range(1, 30)]
        self.imu.side_effect = [reading(i+1, rate=w) for i, w in enumerate(RATES+[0.]*22)]
        site = dict(max_age_s=60, operator_present=True, margin_m=.043, table_z_m=.75, support_z_m=.76,
                    verified_bounds_m=[-3.,-3.,-.2,3.,3.,3.],
                    transfer=dict(source_edge_m=[.5,.2,.5,-.2], destination_edge_m=[.9,-.3,.9,-.7],
                                  dock_distance_m=.521, heading_tol_deg=2.2, position_tol_m=.01,
                                  source_size_m=[.4,.3]))
        self.log = Mock()
        self.g = Supervisor(self.c, Mock(), site, self.log)
        self.g.velocity_enabled = True
        self.g.reference.pose = np.zeros(3)
        self.g.survey = self.g.transport = self.g.bottle = {"old": True}
        self.g.cancel_event = Mock()
        self.g.cancel_event.is_set.return_value = False
        self.action = dict(cmd="pose", arm="left")

    def interrupt(self):
        with self.assertRaises(SettlingTimeout) as pause:
            self.g.read()
        self.assertTrue(self.g.pause_reason)
        self.send.assert_called_once_with(self.c, 0., 0.)
        return pause.exception

    def test_rechecks_without_new_motion_or_baseline(self):
        old = self.g.reference.pose
        exc = self.interrupt()
        self.assertTrue(recover(self.g, exc, self.action, self.out))
        self.assertIs(self.g.reference.pose, old)
        self.assertTrue(self.g.stopped)
        self.assertIsNone(self.g.pause_reason)
        self.assertIsNone(self.g.transport)
        self.assertIsNone(self.g.survey)
        self.assertIsNone(self.g.bottle)
        self.assertEqual(self.imu.call_count, 14)
        self.assertFalse(recover(self.g, exc, self.action, self.out))
        self.send.assert_called_once_with(self.c, 0., 0.)
        self.c.robot.left_arm.set_joint_positions.assert_not_called()

    def test_imu_rate_alone_cannot_block_recovery(self):
        exc = self.interrupt()
        self.imu.side_effect = [reading(i, rate=.000818) for i in range(8,15)]
        self.assertTrue(recover(self.g, exc, self.action, self.out))
        self.c.capture_step_observation.assert_called_once()
        samples = [c.kwargs for c in self.log.call_args_list if c.args[0]=="recovery_sample"]
        self.assertEqual([s["stable"] for s in samples], list(range(1,8)))
        self.assertTrue(all(s["imu_rate_rad_s"] == .000818 for s in samples))
        self.send.assert_called_once_with(self.c, 0., 0.)

    def test_failure_keeps_latch(self):
        for fault in ("estop", "lost_lease", "owner", "drift", "stale", "expired", "obstacle",
                      "cancel", "hold", "release", "unverified", "zero_failure", "changed_after_scan"):
            with self.subTest(fault=fault):
                self.check_failure(fault)

    def check_failure(self, fault):
        # Each subcase has its own interrupted turn.
        self.g.pause_reason = None
        self.g.payload = self.g.release_goal = None
        self.g.holding = False
        self.g.reference.reset_after_drive()
        self.g.reference.stamp = 0
        self.g.reference.pose = np.zeros(3)
        self.g.cancel_event.is_set.return_value = False
        self.g.lease.check.side_effect = None
        self.c.check_health.side_effect = interrupted_status()
        self.odom.side_effect = [reading(i, .0000652 if i == 1 else 0.) for i in range(1,20)]
        self.imu.side_effect = [reading(i+1, rate=w) for i,w in enumerate(RATES+[0.]*12)]
        self.laser.return_value = np.array([[2.,2.,.24]])
        self.send.reset_mock()
        self.send.side_effect = RuntimeError("zero failed") if fault == "zero_failure" else None
        exc = self.interrupt()
        if fault == "estop":
            self.c.check_health.side_effect = None
            self.c.check_health.return_value = status()
            self.c.check_health.return_value["safety"]["emergency_stop_active"] = True
        elif fault == "lost_lease":
            self.g.lease.check.side_effect = RuntimeError("lost lease")
        elif fault == "owner":
            self.c.check_health.side_effect = None
            self.c.check_health.return_value = status()
            self.c.check_health.return_value["execution"]["control_owner"] = "other"
        elif fault == "drift":
            self.odom.side_effect = [reading(8, .0001)]
        elif fault == "stale":
            self.imu.side_effect = [reading(7)]
        elif fault == "expired":
            self.g.site["max_age_s"] = 0
        elif fault == "obstacle":
            self.laser.return_value = np.array([[.01,0.,.24]])
        elif fault == "cancel":
            self.g.cancel_event.is_set.return_value = True
        elif fault == "hold":
            self.g.holding = True
        elif fault == "release":
            self.g.release_goal = .95
        elif fault == "unverified":
            self.g.payload = dict(trial_verified=False)
        elif fault == "changed_after_scan":
            moving = status()
            moving["motion"]["angular_velocity"] = .01
            self.c.check_health.side_effect = [status() for _ in range(5)]+[moving]
        self.assertFalse(recover(self.g, exc, self.action, self.out/fault))
        self.g.site["max_age_s"] = 60
        with self.assertRaises(StationaryPause):
            self.g.read()
        self.send.assert_called_once_with(self.c, 0., 0.)

    def test_hard_drift_never_recovers(self):
        self.odom.side_effect = [reading(1,.002)]
        with self.assertRaises(StationaryPause) as pause:
            self.g.read()
        self.assertFalse(recover(self.g, pause.exception, None, self.out))
        self.assertTrue(self.g.pause_reason)
        self.c.capture_step_observation.assert_not_called()

    def test_verified_grasp_is_preserved(self):
        _, rot = pinch_pose("left", self.body["q_left"], self.body["lift_m"])
        load = dict(arm="left", grip=.4, trial_verified=True, height=.12, offset=.04, radius=.03,
                    axis_local=rot.inv().apply([0.,0.,1.]).tolist())
        self.g.payload = load
        exc = self.interrupt()
        self.assertTrue(recover(self.g, exc, dict(cmd="drive"), self.out))
        self.assertIs(self.g.payload, load)
        self.c.robot.left_gripper.set_position.assert_not_called()

    def test_open_interruption_requires_takeover_even_if_empty(self):
        exc = self.interrupt()
        self.assertFalse(recover(self.g, exc, dict(cmd="open"), self.out))
        self.assertTrue(self.g.pause_reason)
        self.c.capture_step_observation.assert_not_called()

    def test_stop_failure_cannot_hide_an_earlier_fault(self):
        try:
            raise RuntimeError("Interrupted by collision")
        except RuntimeError:
            exc = self.interrupt()
        self.assertFalse(recover(self.g, exc, self.action, self.out))
        self.assertTrue(self.g.pause_reason)

    def test_interrupted_command_not_replayed(self):
        self.run_session(waiting=False)

    def test_late_api_reply_is_abandoned(self):
        self.run_session(waiting=True)

    def run_session(self, waiting):
        release = threading.Event()
        self.addCleanup(release.set)
        base, prompt = settings(target="green")
        backend = Mock(base=base, supervisor=self.g)
        def capture(folder):
            self.assertIsNone(self.g.pause_reason)
            if folder.name == "turn-0001":
                release.set()
            return dict(base, body=self.body, observation_id=folder.name, stage="agent",
                        scene=dict(odom=[0.,0.,0.], obstacles_xyr_top_m=[])), None
        backend.capture.side_effect = capture
        self.g.current = Mock(return_value=self.body)
        if waiting:
            self.g.current.side_effect = self.g.read
        backend.apply.side_effect = lambda *_: self.g.read()
        planner = Mock(model="test", timeout=3)
        def propose(req, view, prompt):
            if req["tag"] == "turn-0000":
                if waiting:
                    release.wait(3.)
                return dict(cmd="pose", arm="left", xyz=[.5,.2,.94], pitch=25, yaw=-12, obstacles=[],
                            request_id=req["request_id"], tag=req["tag"])
            self.assertEqual(req["previous"][-1]["status"], "replan_required")
            self.assertEqual(view["observation_id"], "turn-0001")
            self.assertNotIn("previous_head_rgb.jpg", view["files"])
            return dict(cmd="stop", request_id=req["request_id"], tag=req["tag"])
        planner.propose.side_effect = propose
        session = PythonSession(backend, self.out, prompt, planner, auto_recover=True)
        result = session.dispatch(TrayTask("green"))
        self.assertIn("Planner requested stop", result.error)
        self.assertEqual(planner.propose.call_count, 2)
        self.assertEqual(backend.apply.call_count, 0 if waiting else 1)
        self.assertEqual((self.out/"turn-0000/proposal.json").exists(), not waiting)
        self.assertEqual(backend.capture.call_count, 2)
        self.assertIsNone(json.loads((self.out/"turn-0000/result.json").read_text())["executed"])
        self.send.assert_called_once_with(self.c, 0., 0.)
