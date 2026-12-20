"""No hardware, shell access, console, or external planner."""
from contextlib import nullcontext
from itertools import count, permutations
import io
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import yaml

from execution.auto_site import Survey, SurveyExpired, approve, noise
from execution.console_lease import ConsoleLease
from execution.green_survey import (COLORS, bottle_layout, consistent, far_rim, fit_line,
                                    make_geometry, measure, table_height, workspace)
from execution.live import ONSITE_CHECKS, check_before_control, check_start_scene, site_config
from execution.supervisor import StationaryPause, Supervisor
from navigation.station_motion import Blocked, SparseConflict
from grasp.x1_real_kinematics import HeadRGBDMapper
from tasks.run import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/"data/experiments/20261220-163617-green"
DOCK_CONFLICT = ROOT/"data/experiments/20261220-221333-green"
DISTANT = ROOT/"data/experiments/20261220-210620-green/survey-0"
OCCLUDED = [ROOT/f"data/experiments/20261220-{stamp}-green/survey-0" for stamp in ("211905", "211928")]
READ = ["--live", "mock:123", "--auto-site", "--target", "green"]
EXECUTE = READ+["--execute", "--gpt", "--tray-hold"]


class AutoSite(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_incompatible_modes(self):
        with patch("execution.live.launch") as launch, patch("sys.stderr", io.StringIO()):
            for args in [READ+["--site", "old"], READ+["--execute"], READ+["--gpt"],
                         EXECUTE+["--return-after-hold", "--rear-tray"], EXECUTE+["--target-ml", "40"],
                         EXECUTE+["--regrasp-hold"], EXECUTE[:-1]+["--regrasp-hold", "--return-after-hold"],
                         EXECUTE+["--rear-tray"], READ+["--rear-tray"],
                         READ[:-1]+["blue"], ["--auto-site", "--observation", "x"]]:
                with self.assertRaises(SystemExit):
                    main(args)
            launch.assert_not_called()

    def test_regrasp_read_only_without_planner(self):
        with patch("execution.live.launch", return_value=0) as launch, patch("tasks.gpt_control.run_gpt") as gpt:
            self.assertEqual(main(READ+["--regrasp-hold", "--rear-tray"]), 0)
            args = launch.call_args.args[0]
            self.assertTrue(args.regrasp_hold and args.rear_tray)
            self.assertFalse(args.gpt or args.execute)
            gpt.assert_not_called()

    def test_four_distinct_slots_in_any_color_order(self):
        positions = [[.72,.08],[.73,-.08],[.85,.08],[.85,-.08]]
        for colors in permutations(COLORS):
            cx, order = bottle_layout(dict(zip(colors, positions)))
            self.assertEqual(list(colors), order)
            self.assertAlmostEqual(cx, .7875)
        with self.assertRaises(ValueError):
            bottle_layout(dict(zip(COLORS, positions[:3]+[positions[2]])))

    def test_short_edge_uses_measured_corner_and_distributed_depth(self):
        y = np.linspace(-.64, -.30, 341)
        x = .90 + .10*(y+.62)
        rim = np.ones_like(y, bool)
        rim[100] = False
        mask = far_rim(x, y, rim, .70, -.10, -.53)
        self.assertFalse(mask[100])
        self.assertTrue(-.591 < y[mask].min() < -.58)
        self.assertLess(y[mask].max(), -.31)
        k, _ = fit_line(y[mask], x[mask], .21, "destination far")
        self.assertAlmostEqual(k, .10)
        gap = mask & ((y < -.50) | (y > -.40))
        with self.assertRaisesRegex(ValueError, "unreliable rim"):
            fit_line(y[gap], x[gap], .21, "destination far")
        flat = far_rim(x, y, rim, .70, 0., -.60)
        np.testing.assert_array_equal(flat, rim & (y > -.57) & (y < -.31))

    def test_rear_tray_clips_entire_workspace_without_docking(self):
        body = dict(q_left=[0.]*6, q_right=[0.]*6, lift_m=.4, head_pitch_yaw_rad=[0.,0.],
                    grip_left_rad=0., grip_right_rad=0.)
        pre = dict(body=body, pose=[0.,0.,0.], observation=str(self.out))
        mapper = Mock(rgb_w=320, rgb_h=240)
        mapper.project_base_to_rgb.side_effect = lambda pts, *_: 100*pts[:,:2]+100
        def strip(x, y, z):
            return np.column_stack(np.broadcast_arrays(x, y, np.full(150, z)))
        cloud = np.vstack([strip(np.linspace(.61,.77,150), y, .757) for y in (.26,-.26)] +
                          [strip(x, np.linspace(-.14,.14,150), .81) for x in (.65,.95)] +
                          [strip(np.linspace(.72,.88,150), y, .81) for y in (.2,-.2)] +
                          [strip(.8, np.linspace(-.03,.03,150), .763)])
        mapper.depth_cloud_in_base.return_value = (np.zeros((len(cloud),2)), cloud, None)
        slots = dict(blue=[.73,.08], green=[.73,-.08], yellow=[.87,.08], red=[.87,-.08])
        def fit(image, mapper, pose, uv, points, height, color, **kwargs):
            return dict(center_xy_m=slots[color], bbox_xyxy=[50,50,100,100], radius_m=.0305, height_m=.125)
        def read(path, *args):
            if str(path).endswith(".png"):
                return np.ones((240,320), dtype=np.uint16)
            return np.full((240,320,3), 200, dtype=np.uint8)
        scan = np.array([[1.6,0,.24],[0,1.4,.24],[0,-2.,.24]])
        with patch("cv2.imread", side_effect=read), patch("execution.green_survey.localize_registered", side_effect=fit), \
                patch("execution.green_survey.registered_cloud", return_value=(
                    (.4,0.,0.), np.zeros((len(cloud),2)), cloud)), \
                patch("sys.stdout", io.StringIO()):
            frame = measure(pre, mapper, stationary=True, rear_tray=True)
            self.assertEqual(frame["order"], ["blue", "green", "yellow", "red"])
            self.assertEqual(frame["green"]["center_xy_m"], slots["green"])
            site = make_geometry([pre]*4, [frame]*4, [scan]*4, [[.3,.4]], Mock())
            self.assertLess(site["verified_bounds_m"][3], frame["fence"]-site["margin_m"])
            self.assertNotIn("destination_edge_m", site["transfer"])
            self.assertNotIn("dock_distance_m", site["transfer"])
            with self.assertRaises(ValueError):
                measure(pre, mapper, stationary=False, rear_tray=True)
            cloud[-1] = [.8, -.33, .81]
            with self.assertRaisesRegex(ValueError, "侧面"):
                measure(pre, mapper, stationary=True, rear_tray=True)

    def test_distant_table_needs_two_flat_distributed_patches_and_empty_front(self):
        x = np.tile(np.linspace(.62, .77, 120), 2)
        y = np.repeat([.26, -.26], 120)
        z = np.full(240, .758)
        white = np.ones(240, bool)
        self.assertAlmostEqual(table_height(x, y, z, white, stationary=True), .758)
        with self.assertRaisesRegex(ValueError, "0 samples"):
            table_height(x, y, z, white)
        for xx, yy, zz, mask in [(x, y, z, y > 0), (x, y, z+.012*(y > 0), white),
                                 (x, y, z+.025*(x < .66), white),
                                 (np.full_like(x, .65), y, z, white),
                                 (np.r_[x, .43], np.r_[y, 0], np.r_[z, .75], np.r_[white, True])]:
            with self.assertRaises(ValueError):
                table_height(xx, yy, zz, mask, stationary=True)

    @unittest.skipUnless((DISTANT/"preflight.json").is_file(), "local distant RGB-D recording unavailable")
    def test_distant_recording_retains_alignment_check(self):
        pre = json.loads((DISTANT/"preflight.json").read_text())
        shutil.copytree(DISTANT/"preflight", self.out/"preflight")
        pre["observation"] = str(self.out/"preflight")
        with patch("sys.stdout", io.StringIO()) as output, self.assertRaisesRegex(ValueError, "2.2°"):
            measure(pre, HeadRGBDMapper(), stationary=True, rear_tray=True)
        self.assertIn("757.4 mm", output.getvalue())
        self.assertIn("762.8 mm", output.getvalue())

    @unittest.skipUnless(all((p/"preflight.json").is_file() for p in OCCLUDED), "local RGB-D recordings unavailable")
    def test_occluded_neighbor_rechecked_without_relaxing_alignment(self):
        mapper = HeadRGBDMapper()
        frames = []
        for i, source in enumerate(OCCLUDED):
            pre = json.loads((source/"preflight.json").read_text())
            path = self.out/str(i)
            shutil.copytree(source/"preflight", path/"preflight")
            pre["observation"] = str(path/"preflight")
            survey = Survey(Mock(mapper=mapper), Mock(), path, Mock())
            survey.rear_tray = survey.regrasp_hold = True
            survey.pres = [pre]
            survey.health = Mock()
            with patch("sys.stdout", io.StringIO()), self.assertRaisesRegex(ValueError, "左侧 16.*10 mm"):
                survey.observe(pre)
            frame = json.loads((path/"geometry.json").read_text())
            self.assertEqual(frame["partial_neighbors"], ["yellow"])
            self.assertEqual(frame["order"], ["blue", "green", "yellow", "red"])
            self.assertTrue((path/"review.jpg").exists())
            frames.append(frame)
        consistent(*frames)
        ref = dict(odom=pre["pose"], bottle_xy_m=frames[0]["centers"], partial_neighbors=["yellow"])
        site = dict(transfer=dict(position_tol_m=.01), support_z_m=frames[0]["support"],
                    auto_site_run="test", start_check=ref)
        check_start_scene(site, pre, mapper.calib_dir)
        ref["bottle_xy_m"]["yellow"][1] += .05
        with self.assertRaises(ValueError):
            check_start_scene(site, pre, mapper.calib_dir)

    def test_unconfirmed_input(self):
        for tty, incoming, ready, delay in [(False, "START ABC", True, 5), (True, "", True, 5),
                                             (True, "yes", True, 5), (True, "START ABC", False, 5),
                                             (True, "START ABC", True, -1)]:
            with patch("sys.stdin") as stdin, patch("sys.stdout") as stdout, \
                    patch("execution.auto_site.secrets.token_hex", return_value="abc"), \
                    patch("select.select", return_value=([stdin] if ready else [], [], [])):
                stdin.isatty.return_value = stdout.isatty.return_value = tty
                stdin.readline.return_value = incoming
                with self.assertRaises(ValueError):
                    approve(self.out, time.monotonic()+delay)

    def test_stationary_noise(self):
        def samples():
            return [dict(pose=[0., 0., 0.], odom_ns=i*100000000, imu_ns=i*100000000+10)
                    for i in range(1, 101)]
        origin = [0., 0., 0.]
        rows = samples()
        rows[12]["pose"][0] = .0002
        self.assertAlmostEqual(noise(rows, origin)[0]["xy_m"], .0002)
        for key, value in [("odom_ns", 1), ("imu_ns", 1), ("imu_ns", 90000000000),
                           ("pose", [.0011, 0., 0.]), ("pose", [0., 0., .00002])]:
            rows = samples()
            rows[31][key] = value
            with self.assertRaises(StationaryPause):
                noise(rows, origin)
        for idx in [20, -1]:
            rows = samples()
            rows[idx]["pose"][0] = .0001
            if idx > 0:
                rows[idx+1]["pose"][0] = .0002
            with self.assertRaises(StationaryPause):
                noise(rows, origin)

    @patch("execution.console_lease.time.sleep")
    def test_idle_telemetry_needs_two_clean_updates(self, sleep):
        lease = ConsoleLease("localhost", 8088, Mock())
        paused = dict(connected=False, telemetry_paused=True, sample_time=10., owned=False, estopped=False)
        awake = dict(paused, connected=True, telemetry_paused=False, sample_time=11.)
        lease.call = Mock(side_effect=[paused, dict(awake, errors={"odom":"missing"}), awake,
                                       dict(awake, sample_time=12.), dict(awake, sample_time=13.)])
        lease.available()
        self.assertEqual(lease.call.call_count, 5)
        self.assertTrue(all(c.args == ("status",) for c in lease.call.call_args_list))
        for state in (dict(awake, owned=True), dict(awake, estopped=True), dict(awake, fault="test")):
            lease.call = Mock(side_effect=[paused, state])
            with self.assertRaises(RuntimeError):
                lease.available()
            self.assertEqual(lease.call.call_count, 2)
        lease.call = Mock(side_effect=[paused]+[awake]*8)
        with self.assertRaisesRegex(RuntimeError, "fresh feedback"):
            lease.available()

    def test_expired_before_acquire(self):
        lease = ConsoleLease("localhost", 8088, Mock())
        lease.call = Mock(return_value=dict(owned=False, connected=True, estopped=False))
        survey = Survey(Mock(), lease, self.out, Mock())
        lease.before_acquire = survey.fresh
        survey.deadline = time.monotonic()-1
        with self.assertRaisesRegex(ValueError, "expired"):
            with lease:
                self.fail("expired survey acquired control")
        lease.call.assert_called_once_with("status")

    def test_mobile_recheck_still_requires_current_clearance_and_geometry(self):
        survey = Survey(Mock(), Mock(), self.out, Mock())
        survey.frames = [dict(table=.75)]
        survey.review = [("right_arm_gripper_left_link_44", [.48, -.237, .92], .016)]
        survey.check_pose = Mock()
        survey.observe = Mock(return_value=survey.frames[0])
        point = ("right_arm_gripper_left_link_44", [.477, -.237, .92], .016)
        with patch("execution.auto_site.consistent") as geometry, \
                patch("execution.auto_site.static_check", return_value=[point]) as clearance, \
                patch("execution.auto_site.nav.lidar", side_effect=Blocked("missing laser")) as laser:
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                survey.finish(dict(stationary_noise={}), {})
            survey.mobile_session = True
            with self.assertRaisesRegex(Blocked, "missing laser"):
                survey.finish(dict(stationary_noise={}), {})
            clearance.side_effect = ValueError("static conflict")
            with self.assertRaisesRegex(ValueError, "static conflict"):
                survey.finish(dict(stationary_noise={}), {})
            geometry.side_effect = ValueError("tray moved")
            with self.assertRaisesRegex(ValueError, "tray moved"):
                survey.finish(dict(stationary_noise={}), {})
            laser.assert_called_once()
            self.assertEqual(clearance.call_count, 3)
            self.assertFalse((self.out/"site.yaml").exists())

    def test_mobile_recheck_still_requires_odom_and_bottle_positions(self):
        site = dict(auto_site_run="local", support_z_m=.76, transfer=dict(position_tol_m=.01),
                    start_check=dict(odom=[0.,0.,0.], bottle_xy_m={"green":[.6,.1]},
                                     tray_reference="reference.jpg", tray_region_xyxy=[0,0,32,32],
                                     tray_change_limit=7.39))
        args = NS(auto_site=True, empty_tray_hold=True, regrasp_hold=False, calibration=None)
        pre = dict(status=dict(execution=dict(control_owner=None)), observation=str(self.out),
                   body={}, pose=[0.,0.,0.])
        with patch("cv2.imread", return_value=np.ones((32,32))), \
                patch("execution.live.region_change", return_value=9.77) as change, \
                patch("perception.target_selector.localize") as localize:
            check_before_control(Mock(), self.out, site, pre, args)
            localize.assert_called_once()
            change.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Odometry changed"):
                check_before_control(Mock(), self.out, site, dict(pre, pose=[.1,0.,0.]), args)
            localize.side_effect = ValueError("bottle moved")
            with self.assertRaisesRegex(ValueError, "bottle moved"):
                check_before_control(Mock(), self.out, site, pre, args)
            args.auto_site = False
            with self.assertRaisesRegex(ValueError, "Destination image changed"):
                check_before_control(Mock(), self.out, site, pre, args)

    def test_expired_after_confirmation_remeasures_without_reusing_consent(self):
        first, second = self.out/"first", self.out/"second"
        first.mkdir()
        second.mkdir()
        with patch("execution.live.new_run", side_effect=[first, second]), \
                patch("execution.live.exclusive", return_value=nullcontext()), \
                patch("execution.live.ConsoleLease") as lease, patch("execution.live.X1RealGraspController") as c, \
                patch.dict(os.environ, OPENAI_API_KEY="test", OPENAI_MODEL="gpt-6.3-astra"), \
                patch("execution.live.preflight", return_value={}), patch("execution.live.check_before_control"), \
                patch("execution.live.Supervisor"), patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()), \
                patch.object(Survey, "prepare", autospec=True) as prepare, \
                patch.object(Survey, "finish", side_effect=SurveyExpired("expired")) as finish:
            def measure_once(survey, *args, **kwargs):
                if survey.out == second:
                    raise ValueError("cancelled")
                survey.reference = Mock()
                return {}
            prepare.side_effect = measure_once
            with self.assertRaises(SystemExit):
                main(EXECUTE)
        self.assertEqual(prepare.call_count, 2)
        finish.assert_called_once()
        lease.return_value.__enter__.assert_not_called()
        c.return_value.enable_joint_sdk.assert_not_called()
        self.assertIn("survey_expired", (first/"hardware.jsonl").read_text())
        self.assertIn("cancelled", (second/"hardware.jsonl").read_text())

    @unittest.skipUnless((DOCK_CONFLICT/"survey-3/lidar.npy").is_file(), "local dock recording unavailable")
    def test_future_dock_conflict_does_not_certify_or_block_current_pose(self):
        dirs = [DOCK_CONFLICT/f"survey-{i}" for i in range(4)]
        def load(name):
            return [json.loads((p/name).read_text()) for p in dirs]
        pre, frames = load("preflight.json"), load("geometry.json")
        for p, folder in zip(pre, dirs):
            p["observation"] = str(folder/"preflight")
        scans = [np.load(p/"lidar.npy") for p in dirs]
        rear = np.vstack(load("rear.json"))
        with self.assertRaisesRegex(SparseConflict, "chassis_base_link"):
            make_geometry(pre, frames, scans, rear, Mock())
        site = make_geometry(pre, frames, scans, rear, Mock(), mobile_session=True)
        guard = Supervisor(Mock(), Mock(), site, Mock())
        self.assertGreaterEqual(guard.margin, .063)
        body = pre[-1]["body"]
        guard.turn, guard.stopped = self.out, True
        guard.current = Mock(return_value=body)
        guard.reference.last = np.array(pre[-1]["pose"])
        with patch("execution.supervisor.nav.lidar", return_value=scans[-1]):
            guard.check_docked_base()
        from execution.transfer import local
        from navigation.navigation import world
        edge = np.array(site["transfer"]["destination_edge_m"]).reshape(2,2)
        tangent = (edge[1]-edge[0])/.40
        dock = np.r_[edge.mean(0)+.521*np.array([tangent[1], -tangent[0]]),
                     math.atan2(tangent[0], -tangent[1])]
        at_dock = scans[-1].copy()
        at_dock[:,:2] = local(world(scans[-1], guard.reference.last)[:,:2], dock)
        guard.reference.last = dock
        with patch("execution.supervisor.nav.lidar", return_value=at_dock), self.assertRaises(SparseConflict):
            guard.check_docked_base()
        # Same point at the current footprint must still block initialization.
        with self.assertRaises(Blocked):
            make_geometry(pre, frames, [*scans[:3], at_dock], rear, Mock(), mobile_session=True)

    @patch("time.sleep")
    def test_chassis_spike_requires_fresh_pairs_imu_rate_is_telemetry(self, sleep):
        zero = NS(x=0., y=0., z=0.)
        def reading(t, rate=0.):
            return NS(header=NS(stamp=NS(sec=t, nanosec=0)), angular_velocity=NS(z=rate),
                      pose=NS(pose=NS(position=zero, orientation=NS(z=0., w=1.))),
                      twist=NS(twist=NS(linear=zero, angular=zero)))
        c = Mock()
        status = dict(execution=dict(control_owner=None, operation_mode="sdk", system_uptime=5),
                      safety=dict(emergency_stop_active=False, fault_alerts=[]), health=dict(active_error_count=0),
                      motion=dict(linear_velocity=dict(x=0., y=0., resultant=0.), angular_velocity=0.,
                                  is_moving=False, is_navigating=False))
        c.check_health.return_value = status
        spike = reading(1)
        spike.twist.twist.angular = NS(z=.002)
        c.robot.chassis.get_odometry.side_effect = [spike, reading(2), reading(2), reading(3)]
        c.robot.imu.get_chassis_imu.side_effect = [reading(i, .001) for i in (1, 2, 2, 3)]
        def record(event, **fields):
            json.dumps(dict(time=time.time(), event=event, **fields))
            events.append(event)
        events = []
        survey = Survey(c, Mock(), self.out, record)
        survey.pres.append(dict(status=status, diagnostic_warnings=[]))
        survey.still()
        self.assertEqual(events, ["stationary_warning", "stationary_confirmed"])
        self.assertEqual([row["imu_ns"] for row in survey.rows], [3_000_000_000])
        self.assertEqual(survey.rows[0]["imu_z"], .001)

    def test_invalid_measurements(self):
        frame = dict(table=.75, support=.76, rim=.81, size=[.39,.30], zone=[.7,-.4],
                     source=[[.52,.19],[.52,-.19]], destination=[[.48,-.58],[.88,-.6]],
                     centers={"green":[.60,.12]})
        for key, value in [("table", float("nan")), ("centers", {"green":[.60,.09]}),
                           ("destination", [[.51,-.58],[.91,-.6]])]:
            with self.assertRaises(ValueError):
                consistent(frame, dict(frame, **{key:value}))
        b = dict(q_left=[0.]*6, q_right=[0.]*6, lift_m=.4, head_pitch_yaw_rad=[0.,0.],
                 grip_left_rad=0., grip_right_rad=0.)
        rays = np.array([[1.1,0,.24],[0,.65,.24],[0,-2.,.24]])
        for yaw, scan, rear in [(0, rays[:2], [[.3,.4]]), (math.pi/4, rays, [[.3,.4]]),
                                (0, rays, [[.3, float("nan")]])]:
            with self.assertRaises(ValueError):
                workspace(b, np.array([0.,0.,yaw]), [scan], rear)

    def test_no_control_on_aborted_survey(self):
        with patch("execution.live.new_run", return_value=self.out), \
                patch("execution.live.exclusive", return_value=nullcontext()), \
                patch("execution.live.ConsoleLease") as lease, patch("execution.live.X1RealGraspController") as c, \
                patch.dict(os.environ, OPENAI_API_KEY="test", OPENAI_MODEL="gpt-6.3-astra"), \
                patch("planners.gpt_api.GPTPlanner.propose") as propose, \
                patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()), \
                patch.object(Survey, "prepare", side_effect=ValueError("cancelled")), self.assertRaises(SystemExit):
            main(EXECUTE)
        lease.return_value.__enter__.assert_not_called()
        c.return_value.enable_joint_sdk.assert_not_called()
        propose.assert_not_called()
        self.assertFalse((self.out/"site.yaml").exists())

    @unittest.skipUnless((FIXTURE/"final/preflight").is_dir(), "local X1 RGB-D recording unavailable")
    def test_local_capture_to_dispatch(self):
        captures = [*sorted(FIXTURE.glob("clear-*")), FIXTURE/"final"]
        statuses = [json.loads((p/"preflight.json").read_text()) for p in captures]
        scans = [np.load(p/"lidar.npy") for p in captures[:-1]]
        # Independent synthetic fresh scan with the recorded limiting distances.
        scans += [scans[0][::-1], scans[1][::-1]]
        c = Mock(server="mock:123", mapper=HeadRGBDMapper())
        c.check_health.return_value = statuses[-1]["status"]
        c.read_live_joints_and_body.return_value = statuses[-1]["body"]
        x, y, yaw = statuses[0]["pose"]
        ticks = count(1)
        def feedback(timeout):
            pose = NS(position=NS(x=x,y=y), orientation=NS(z=math.sin(yaw/2),w=math.cos(yaw/2)))
            zero = NS(x=0.,y=0.,z=0.)
            return NS(header=NS(stamp=NS(sec=next(ticks), nanosec=0)), pose=NS(pose=pose),
                      twist=NS(twist=NS(linear=zero,angular=zero)), angular_velocity=zero)
        c.robot.chassis.get_odometry.side_effect = feedback
        c.robot.imu.get_chassis_imu.side_effect = lambda timeout: NS(
            angular_velocity=NS(z=0.), header=NS(stamp=NS(sec=next(ticks)-1, nanosec=100)))
        c.robot.ultrasonic.get_chassis_ultrasonic_3.return_value.range = 1.5
        c.robot.ultrasonic.get_chassis_ultrasonic_4.return_value.range = .41
        c.robot.chassis.set_control_mode.return_value.is_success = True
        def capture(tag, output_root):
            index = capture_index.__next__()
            shutil.copytree(captures[index]/tag, output_root/tag)
            return dict(step_dir=str(output_root/tag), body=statuses[index]["body"])
        c.capture_step_observation.side_effect = capture
        for mode in ["draft", "rejected", "changed", "execute", "regrasp", "round_trip"]:
            c.enable_joint_sdk.reset_mock()
            out = self.out/mode
            out.mkdir()
            capture_index = count()
            lease = MagicMock()
            def confirm():
                lease.__enter__.assert_not_called()
                c.enable_joint_sdk.assert_not_called()
                self.assertFalse((out/"site.yaml").exists())
                return "START ABC" if mode != "rejected" else "no"
            stream = io.StringIO()
            stream.isatty = lambda: True
            with patch("execution.live.new_run", return_value=out), \
                    patch("execution.live.exclusive", return_value=nullcontext()), \
                    patch("execution.live.ConsoleLease", return_value=lease), \
                    patch("execution.live.X1RealGraspController", return_value=c), \
                    patch.dict(os.environ, OPENAI_API_KEY="test", OPENAI_MODEL="gpt-6.3-astra"), \
                    patch("execution.auto_site.secrets.token_hex", return_value="abc"), \
                    patch("execution.live.nav.lidar", side_effect=scans), patch("execution.live.nav.velocity"), \
                    patch("tasks.gpt_control.PythonSession.dispatch", return_value=NS()) as dispatch, \
                    patch("sys.stdin") as stdin, patch("sys.stdout", stream), patch("sys.stderr", stream), \
                    patch("select.select", return_value=([stdin],[],[])), patch("time.sleep") as sleep:
                from tasks.gpt_control import TrayResult
                dispatch.return_value = TrayResult(True)
                stdin.readline.side_effect = confirm
                sleep.side_effect = lambda delay: self.assertNotEqual(delay, .5, stream.getvalue())
                if mode == "changed":
                    with patch("execution.live.check_start_scene", side_effect=ValueError("changed")), \
                            self.assertRaises(SystemExit):
                        main(EXECUTE)
                elif mode == "rejected":
                    with self.assertRaises(SystemExit):
                        main(EXECUTE)
                else:
                    try:
                        args = EXECUTE[:-1]+["--regrasp-hold"] if mode == "regrasp" else EXECUTE
                        if mode == "round_trip":
                            args = EXECUTE+["--return-after-hold"]
                        self.assertEqual(main(READ if mode == "draft" else args), 0)
                    except SystemExit:
                        self.fail(stream.getvalue())
            draft = yaml.safe_load((out/"site.draft.yaml").read_text())
            self.assertTrue(all(draft[key] is False for key in ONSITE_CHECKS))
            self.assertAlmostEqual(draft["table_z_m"], .758, delta=.003)
            self.assertAlmostEqual(draft["support_z_m"], .764, delta=.003)
            self.assertGreaterEqual(draft["margin_m"]+draft["braking_margin_m"], .063)
            self.assertEqual(draft["transfer"]["position_tol_m"], .01)
            self.assertEqual(draft["transfer"]["dock_position_tol_m"], .02)
            if mode not in ("execute", "regrasp", "round_trip"):
                lease.__enter__.assert_not_called()
                dispatch.assert_not_called()
                self.assertFalse((out/"site.yaml").exists())
            else:
                lease.__enter__.assert_called_once()
                dispatch.assert_called_once()
                self.assertEqual(dispatch.call_args.args[0].endpoint, dict(
                    execute="tray_hold", regrasp="regrasp_hold", round_trip="tray_round_trip")[mode])
                checklist = json.loads((out/"operator.json").read_text())["checklist"]
                self.assertEqual("原地持瓶等待" in checklist, mode == "regrasp")
                self.assertEqual("授权往返" in checklist, mode == "round_trip")
                site = yaml.safe_load((out/"site.yaml").read_text())
                self.assertTrue(all(site[k] for k in ONSITE_CHECKS))
                with self.assertRaisesRegex(ValueError, "cannot be reused"):
                    site_config(out/"site.yaml", c.server)
