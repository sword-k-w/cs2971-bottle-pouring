"""Run the visual planners on synthetic images and a single fake X1 lease."""

import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from importlib.util import find_spec
from io import StringIO
from unittest.mock import Mock, patch

from controller.adapters.vision import SharedVision, Vision
from controller.examples.module_fixtures import prepare_pour
from controller.tests.test_live import LIVE_LIMITS, build, upright_round
from robot.errors import ConsolePose502, RobotError
from robot.tests.test_x1_runtime import FakeX1
from robot.x1_sdk import X1SdkConnection


@unittest.skipUnless(sys.version_info >= (3, 11) and find_spec("scipy") and find_spec("PIL"),
                     "visual fixtures require Python 3.11+, Pillow and SciPy")
class VisionTests(unittest.TestCase):
    def setUp(self):
        from grab_and_move.test.test_live_pick import Console

        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("builtins.input", side_effect=AssertionError("unexpected manual handoff")))
        self.enterContext(patch("grab_and_move.test.pick_console.sleep"))
        self.enterContext(patch("grab_and_move.test.live_place.sleep"))
        self.enterContext(patch("grab_and_move.test.live_place.monotonic", side_effect=lambda: self.http.t))
        self.enterContext(patch.object(SharedVision, "capture",
                                       side_effect=lambda *a, **kw: self.http.capture(*a, **kw)))
        self.attach(Console())
        self.client = Mock()
        self.vision = Vision(self.client, "offline")
        self.fake = FakeX1(upright_round())
        self.sdk = X1SdkConnection("offline.invalid:50051", console=self.request)
        self.sdk._token = "shared"
        for name in ("arm_status", "chassis_status", "lift_status", "submit_pose", "submit_gripper",
                     "submit_joints", "submit_joint_home", "submit_lift", "camera_reply", "arm_joint_states"):
            setattr(self.fake, name, getattr(self.sdk, name))
        self.runtime, _ = build(self.fake, adapter_limits=replace(LIVE_LIMITS, gripper_max_rad=1.526))

    def attach(self, http):
        self.http = http
        http._token = "shared"
        http._next_pulse = float("inf")

    def request(self, path, method, token, body):
        self.assertEqual(token, "shared")
        self.assertNotIn("control/", path)
        reply = self.http._call(path, body)
        if "readings" in reply:
            reply["readings"]["health"]["motion"]["is_moving"] = False
        return reply

    def handoff(self):
        obs = self.runtime.grasp().get_observation(required=(), timeout_s=1)
        return self.runtime.handoff(arm="left", handoff_id="hold", observation_id=obs.observation_id)

    def configure_pick(self):
        from grab_and_move.test import test_live_trip
        from grab_and_move.test.test_pick_vision import checkpoint_answer, unpack

        self.vision.check("red")
        trip = test_live_trip.TripTests()

        def pick(**request):
            data = unpack(request)
            if "checkpoint" in data:
                return checkpoint_answer(data["capture_seq"], data["checkpoint"])
            return trip.model(**request)

        self.client.chat.completions.create.side_effect = pick

    def test_optional_slot_uses_the_standalone_check_before_opening(self):
        self.configure_pick()  # The first observation identifies right_near.
        vision = replace(self.vision, confirmation_free=True, expected_position="right_far")
        with self.assertRaisesRegex(RobotError, "识别瓶位与指定原瓶位不一致"), self.runtime:
            vision.pick(self.runtime.grasp(), "red")
        self.assertEqual(self.client.chat.completions.create.call_count, 1)
        self.assertFalse(self.http.calls)

    def test_pick_place_with_original_slot_and_one_lease(self):
        self.pick_and_place()

    def test_free_pick_accepts_level_regrasp_target_with_measured_tilt(self):
        self.configure_pick()
        vision = replace(self.vision, confirmation_free=True)
        request = self.http._call

        def drift(path, body=None, **kwargs):
            result = request(path, body, **kwargs)
            # The last approach follows the table release and retreat.
            if path == "pose" and self.http.pose_count == 7:
                self.assertEqual(body["rpy"][:2], [0., 0.])
                self.http.positions["right"] = replace(self.http.positions["right"], rpy_deg=(0., 5.483, -10.))
            return result

        with patch.object(self.http, "_call", drift), self.runtime:
            held = vision.pick(self.runtime.grasp(), "red")
            self.assertEqual(held.arm, "right")
            self.assertAlmostEqual(self.http.positions["right"].rpy_deg[1], 5.483)
            self.handoff()
            self.runtime.reset()
            self.runtime.finish()
        self.assertEqual([b["target"] for k, b in self.http.calls if k == "gripper"], [1.526, 0., 1.526, 0.])

    def pick_and_place(self):
        from grab_and_move.test import test_live_place

        self.configure_pick()
        with self.runtime:
            held = self.vision.pick(self.runtime.grasp(), "red")
            self.assertEqual(held.initial_detection.position, "right_near")
            self.assertEqual(held.session_id, self.runtime.session_id)
            self.handoff()
            place = test_live_place.PlaceTest()
            place.reset("right")
            self.attach(place.http)
            self.client.chat.completions.create.side_effect = place.model
            self.vision.place(self.runtime.reset(), held)
            self.assertTrue(place.checks)
            self.assertIn("joints", [path for path, _ in self.http.calls])
            self.runtime.finish()
        self.assertEqual(self.fake.calls.count("acquire"), 1)
        self.assertEqual(self.fake.calls.count("release"), 1)

    def prepared_scene(self, bottle=None):
        from grab_and_move.test import test_pivot as pivot

        scene = pivot.SessionTests()
        self.addCleanup(scene.doCleanups)
        scene.setUp()
        if bottle is not None:
            scene.ref = replace(scene.ref, bottle=bottle)
        scene.prepared()
        scene.http.component_errors.clear()
        scene.http.job["state"] = "succeeded"
        self.attach(scene.http)
        self.sdk._stubs["left_arm"] = scene.http
        cal = scene.cal | {"neutral_origin_m": {"left": pivot.ARM.origin.tolist(), "right": [.3, -.2, .5]}}
        self.enterContext(patch.object(Vision, "_common", return_value=cal))
        self.enterContext(patch.object(pivot.Reference, "load", return_value=scene.ref))
        return scene

    def test_approach_uses_sdk_readback_and_no_sdk_motion(self):
        from grab_and_move.test import test_pivot as pivot

        scene = self.prepared_scene()
        preview = pivot.preview_j6(pivot.ARM, pivot.BOTTLE, pivot.POUR_POSE_DEG["left"])
        rim = pivot.np.array(preview.pour_lip_m) - [0, 0, .09]

        def respond(**request):
            data = pivot.unpack(request)
            reply = scene.observation(data, rim=rim)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="j6_ready")
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        with self.runtime:
            arm = self.handoff()
            ready = prepare_pour()[2]
            ready = replace(ready, robot=replace(ready.robot, mode="live", handoff_id="hold",
                                                 session_id=arm.session_id, observation_id=arm.observation_id))
            result = self.vision.approach(arm, ready)
            self.assertEqual(result.moves, 0)
            self.assertEqual(self.client.chat.completions.create.call_count, 2)
            self.assertFalse(scene.http.commands)
            self.runtime.reset()
            self.runtime.finish()

    def test_spill_rebinds_the_wrist_on_the_existing_pour_grant(self):
        from controller.adapters.approach import J6Setup, _Cycle
        from controller.adapters.vision import AlignedPreparation, J6Hold
        from controller.types import PourState
        from grab_and_move.spill import Spill
        from grab_and_move.test import test_pivot as pivot

        scene = self.prepared_scene()
        self.fake.set_gripper("left", .48, 1)
        self.fake.set_joints("left", tuple(scene.http.q.tolist()))
        joints = pivot.np.rad2deg(scene.http.q).tolist()
        preview = pivot.preview_j6(pivot.ARM, pivot.BOTTLE, joints)
        rim = pivot.np.array(preview.pour_lip_m) - [0, 0, .09]
        start = scene.http.positions["left"]
        initial = pivot.ApproachResult(start, pivot.BOTTLE.angle(start), 0, preview, tuple(rim.tolist()),
                                       tuple(joints), pivot.BOTTLE)

        def respond(**request):
            data = pivot.unpack(request)
            self.fake.set_joints("left", tuple(scene.http.q.tolist()))
            reply = scene.observation(data, rim=rim)
            reply.update(data["current"]["left"], action="j6_ready")
            if "last_move" not in data:
                reply.update(action="move")
                reply["position_m"][0] += .0015
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        vision = replace(self.vision, max_j6_delta_deg=55.)
        with self.runtime, patch("controller.adapters.approach.J6Controller") as wrist:
            arm = self.handoff()
            ready = prepare_pour()[2]
            robot = replace(ready.robot, mode="live", handoff_id="hold", upright=False,
                            session_id=arm.session_id, observation_id=arm.observation_id)
            prep = AlignedPreparation(robot.observation_id, initial.angle_deg, .48, tuple(scene.http.q.tolist()), initial)
            ready = replace(ready, robot=robot, preparation=prep)
            bind = Mock()
            bind.return_value.ready = ready
            bind.return_value.get_state.return_value = PourState(0., True, True, True)
            cycle = _Cycle(J6Hold(arm, ready), J6Setup(vision.approach, bind), Mock())
            cycle.bind()
            cycle.correct_spill(Spill("before", "after", "wall", "left", 20.))
            fresh = cycle.outer.reference.approach
            self.assertIsNotNone(fresh.sweep)
            self.assertIs(wrist.call_args.kwargs["approach"], fresh)
            self.assertEqual(wrist.call_count, 2)
            self.assertEqual(scene.http.pose_count, 1)
            pivot.np.testing.assert_allclose(cycle.outer.reference.joints_rad, scene.http.q)
            self.runtime.reset()
            self.runtime.finish()

    def test_resume_with_another_pulse_refreshes_the_alignment(self):
        from controller.adapters.approach import J6Setup
        from controller.adapters.vision import AlignedPreparation

        first, fresh = Mock(), Mock()
        first.preview.problem = fresh.preview.problem = None
        approach, bind = Mock(return_value=fresh), Mock()
        setup = J6Setup(approach=approach, bind=bind)
        with self.runtime, patch("controller.adapters.approach.J6Controller") as wrist:
            arm = self.handoff()
            ready = prepare_pour()[2]
            robot = replace(ready.robot, mode="live", handoff_id="hold",
                            session_id=arm.session_id, observation_id=arm.observation_id)
            prep = AlignedPreparation(robot.observation_id, 0., .48, (0.,) * 6, first)
            ready = replace(ready, robot=robot, preparation=prep)
            setup(arm, ready)
            self.assertIs(wrist.call_args.kwargs["approach"], first)
            approach.assert_not_called()
            self.runtime.pause()
            resumed = self.runtime.resume()
            setup(resumed, ready, resume=True)
            approach.assert_called_once_with(resumed, ready)
            self.assertIs(wrist.call_args.kwargs["approach"], fresh)
            self.assertIs(bind.call_args.args[2], fresh)
            self.runtime.reset()
            self.runtime.finish()

    def test_handoff_after_moving_uses_the_final_fit_and_joints(self):
        self.approach_and_handoff()

    def test_shared_approach_accepts_verified_pose_after_502(self):
        def lost(path, method, token, body):
            reply = self.request(path, method, token, body)
            if path == "pose":
                raise ConsolePose502()
            return reply

        self.sdk._console_client = lost
        self.approach_and_handoff()

    def approach_and_handoff(self):
        from controller.x1_site import pinch_pose
        from grab_and_move import HeldBottle
        from grab_and_move.test import test_pivot as pivot

        scene = self.prepared_scene()
        start = scene.http.positions["left"]
        goal = pivot.make_pose(pivot.np.array(start.position_m) + [.004, 0., 0.], pivot.rotation(start))
        preview = pivot.preview_j6(pivot.ARM, pivot.BOTTLE, pivot.POUR_POSE_DEG["left"])
        rim = pivot.np.array(preview.pour_lip_m) + [.004, 0., -.09]
        stages = []

        def respond(**request):
            data = pivot.unpack(request)
            stages.append(data["stage"])
            self.fake.set_joints("left", tuple(scene.http.q.tolist()))
            reply = scene.observation(data, rim=rim)
            if data["stage"] == "approach":
                if scene.http.pose_count == 0:
                    reply.update(asdict(goal), action="move")
                else:
                    reply.update(data["current"]["left"], action="j6_ready")
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        self.fake.set_gripper("left", .48, 1)
        runtime, _ = build(self.fake, pinch_pose=pinch_pose, adapter_limits=replace(LIVE_LIMITS, gripper_max_rad=1.526))
        with runtime:
            held = HeldBottle(runtime.session_id, "red", "left", None, .48)
            report = self.vision.align_and_observe(runtime.grasp(), held)
            measured = report["measurements"]
            prep = measured["preparation"]
            self.assertEqual(stages, ["grip", "approach", "approach"])
            self.assertEqual(scene.http.pose_count, 1)
            self.assertEqual(prep.approach.moves, 1)
            json.dumps(asdict(prep), allow_nan=False)  # Live result logging includes the preview.
            pivot.np.testing.assert_allclose(prep.joints_rad, scene.http.q)
            mouth, _ = prep.approach.bottle.geometry(goal, pivot.ARM.tcp)
            pivot.np.testing.assert_allclose(measured["mouth_xyz_m"], pivot.ARM.origin + mouth, atol=1e-6)
            self.assertFalse(scene.http.commands)
            runtime.handoff(arm="left", handoff_id="hold", observation_id=prep.observation_id)
            runtime.reset()
            runtime.finish()

    def test_alignment_before_handoff_only_authorizes_holding_arm(self):
        with self.runtime:
            http = SharedVision(self.runtime.grasp(), "right")
            with http.control():
                with self.assertRaises(RobotError):
                    http.console.pose("left", (0.,)*3, (0.,)*3)
                with self.assertRaises(RobotError):
                    http.console.grip("right", 0., .3)
                with self.assertRaises(RobotError):
                    http.joint_home("right")
            self.assertFalse(self.http.calls)
            self.handoff()
            self.runtime.reset()
            self.runtime.finish()

    def test_pour_grant_never_allows_other_arm_gripper_or_home(self):
        with self.runtime:
            old = SharedVision(self.runtime.grasp())
            http = SharedVision(self.handoff())
            with self.assertRaises(RobotError):
                old.status()
            with http.control():
                with self.assertRaises(RobotError):
                    http.console.pose("right", (0.,)*3, (0.,)*3)
                with self.assertRaises(RobotError):
                    http.console.grip("left", 0., .3)
                with self.assertRaises(RobotError):
                    http.joint_home("left")
                with self.assertRaises(RobotError):
                    http.console.camera("RobotControl/Move", .5)
            self.assertFalse(self.http.calls)
            self.runtime.reset()
            self.runtime.finish()

    def test_lost_lease_aborts_before_model_or_motion(self):
        with self.assertRaisesRegex(RobotError, "console_lease_lost"), self.runtime:
            self.http._token = None
            self.vision.pick(self.runtime.grasp(), "blue")
        self.assertEqual(self.runtime.phase, "stopped")
        self.client.chat.completions.create.assert_not_called()
        self.assertFalse(self.http.calls)

    def test_hold_report_is_fresh_in_chassis_frame_when_already_aligned(self):
        from controller.adapters.vision import PausedHold
        from grab_and_move import HeldBottle
        from grab_and_move.test import test_pivot as pivot

        # Synthetic upright preparation for the positive case only.
        q = (0., 125., -73., -52., 0., 0.)
        self.enterContext(patch.dict(pivot.POUR_POSE_DEG, left=q))
        scene = self.prepared_scene()
        self.fake.set_joints("left", tuple(scene.http.q.tolist()))
        self.fake.set_gripper("left", .48, 1)
        preview = pivot.preview_j6(pivot.ARM, pivot.BOTTLE, q)
        rim = pivot.np.array(preview.pour_lip_m) - [0, 0, .09]

        def respond(**request):
            data = pivot.unpack(request)
            reply = scene.observation(data, rim=rim)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="j6_ready")
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        with self.runtime:
            devices = self.runtime.grasp()
            held = HeldBottle(devices.session_id, "blue", "left", None, .48)
            report = self.vision.align_and_observe(devices, held)
            m = report["measurements"]
            self.assertTrue(m["upright"])
            self.assertEqual(devices.observation_id, m["observation_id"])
            self.assertNotEqual(report["hold_observation_id"], m["observation_id"])
            pivot.np.testing.assert_allclose(m["rim_xyz_m"], rim + pivot.ARM.origin)
            self.assertFalse(scene.http.calls)
            arm = self.handoff()
            ready = prepare_pour()[2]
            ready = replace(ready, robot=replace(ready.robot, mode="live", handoff_id="hold",
                                                 session_id=arm.session_id, observation_id=arm.observation_id))
            paused = PausedHold(self.runtime.pause(), ready)
            self.assertTrue(paused.get_state().upright)
            self.fake.set_gripper("left", 0., 1)
            with self.assertRaises(RobotError):
                paused.get_state()
            self.runtime.reset()
            self.runtime.finish()

    def test_site_preflight_accepts_team_pose_but_rejects_flow_angle_before_opening_client(self):
        from controller.examples.module_fixtures import TASK
        from controller.live_runner import LiveConfig
        from controller.tests.test_live_runner import EXAMPLE
        from controller.x1_site import Pulses, build_visual_bindings
        from pouring.controller import PourProfile
        from pouring.integration import VolumeAngleSearchConfig
        from pouring.source_level import FixedStartAnglePlanner

        site = LiveConfig.load(EXAMPLE)
        calibration, angle = self.vision.check("blue")
        self.assertAlmostEqual(angle, 48.84, places=2)  # Larger of the two prepared tilts.
        site = replace(site, runtime=replace(site.runtime, calibration_id=calibration))
        plan = Pulses(Mock(), FixedStartAnglePlanner(), PourProfile(20., .2, 1.), VolumeAngleSearchConfig())
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"), \
                patch("controller.x1_site.import_module") as load:
            from grab_and_move.pivot import J6_POUR_TILT_DEG
            with patch.object(Vision, "check", return_value=(calibration, J6_POUR_TILT_DEG)), \
                    self.assertRaisesRegex(ValueError, "预计出液角"):
                build_visual_bindings(site, TASK, print, lambda task: plan)
            load.assert_not_called()
            hooks = build_visual_bindings(site, TASK, print, lambda task: plan)
            self.assertIsNotNone(hooks.pour_factory)
            load.return_value.OpenAI.assert_not_called()
            plan.bind.assert_not_called()
            self.assertFalse(self.fake.calls)

    def test_shared_pose_502_keeps_original_grant_and_observes_existing_job(self):
        posts = []
        phases = set()

        def lose_reply(path, method, token, body):
            reply = self.request(path, method, token, body)
            if path == "pose":
                posts.append(body)
                if self.runtime.phase not in phases:
                    phases.add(self.runtime.phase)
                    raise ConsolePose502()
            return reply

        self.sdk._console_client = lose_reply
        self.pick_and_place()
        self.assertEqual(phases, {"grasp", "reset"})
        self.assertGreater(len(posts), 1)
        self.assertEqual(posts.count(posts[0]), 1)

    def test_shared_pose_502_without_new_job_stops_without_replay(self):
        self.configure_pick()
        posts = []

        def refuse(path, method, token, body):
            if path == "pose":
                posts.append(body)
                raise ConsolePose502()
            return self.request(path, method, token, body)

        self.sdk._console_client = refuse
        with self.assertRaisesRegex(RobotError, "未确认新任务"), self.runtime:
            self.vision.pick(self.runtime.grasp(), "red")
        self.assertEqual(len(posts), 1)
        self.assertEqual(self.runtime.phase, "stopped")

    def test_ambiguous_pose_reply_is_never_retried(self):
        self.sdk._console_client = send = Mock(side_effect=TimeoutError("lost reply"))
        with self.assertRaisesRegex(TimeoutError, "lost reply"), self.runtime:
            http = SharedVision(self.runtime.grasp())
            with http.control():
                http.console.pose("left", (.1, .1, .1), (0., 0., 0.))
        send.assert_called_once()
        self.assertEqual(self.runtime.phase, "stopped")

    def test_visual_route_from_team_pose(self):
        self.visual_route(flow_ok=None)

    def test_resumed_outbound_runs_alignment_pour_return_and_place_without_pick(self):
        self.visual_route(flow_ok=None, resume_route="to_tray_2")

    def test_resumed_approach_recaptures_grip_pours_and_places_at_original_slot(self):
        self.visual_route(flow_ok=None, scenario="test", resume_route="approach")

    def test_resumed_return_places_without_repeating_pick_alignment_or_pour(self):
        self.visual_route(flow_ok=None, resume_route="return_home")

    def test_visual_route_with_locally_verified_warnings(self):
        self.visual_route(flow_ok=True, warnings=("body", "left_gripper", "right_gripper"))

    def test_unverified_warning_blocks_pick_before_model_or_motion(self):
        readings = self.http.readings

        def warning():
            status = readings()
            status["readings"]["health"]["safety"]["component_health"]["body"] = "error"
            return status

        with patch.object(self.http, "readings", side_effect=warning), self.assertRaisesRegex(
            RobotError, "未经核实的组件告警"
        ), self.runtime:
            self.vision.pick(self.runtime.grasp(), "red")
        self.client.chat.completions.create.assert_not_called()
        self.assertFalse(self.http.calls)

    def test_trip_sampling_rejects_missing_signal_after_console_contact(self):
        from grab_and_move.console_feedback import CarryMonitor
        from robot.supervision import SupervisionPolicy

        carry = CarryMonitor("left")
        runtime, _ = build(self.fake, policy=SupervisionPolicy(measured_only=True, check_load=carry.supervise))
        self.http.grips["left"] = .543
        status = self.http.readings()
        status["readings"]["health"]["execution"]["is_holding_object"] = True
        with self.assertRaisesRegex(RobotError, "持物反馈丢失"), runtime:
            self.fake.set_gripper("left", .543, 1)
            carry.start(status)
            runtime.grasp().get_state(timeout_s=1)

    def test_formal_route_skips_pick_and_place_reviews(self):
        with patch("grab_and_move.test.pick_console.LivePick.review",
                   side_effect=AssertionError("unexpected GPT confirmation")) as review:
            self.visual_route(flow_ok=True, scenario="test",
                              warnings=("body", "left_gripper", "right_gripper"))
        review.assert_not_called()

    def test_formal_route_honors_opt_in_flow_check(self):
        self.visual_route(flow_ok=False, scenario="test")

    def test_visual_route_unverified_flow_blocks_return(self):
        self.visual_route(flow_ok=False)

    def test_pretilted_resume_rereads_without_more_motion(self):
        operator = Mock(side_effect=["check", "resume"])
        result = self.visual_route(True, operator=operator, interrupt=True)
        self.assertEqual(operator.call_count, 2)
        self.assertEqual(result.pour.attempts, 2)
        self.assertIn("hold_verified", [event.progress for event in result.events])

    def test_pretilted_resume_realigns_only_when_more_liquid_needed(self):
        result = self.visual_route(None, operator=lambda _: "resume", interrupt=True, top_up=True)
        self.assertEqual(result.pour.attempts, 3)
        self.assertEqual([e.progress for e in result.events].count("approach"), 1)

    def test_drift_during_pause_blocks_resume(self):
        def drift(_):
            from math import radians

            from grab_and_move.prepare_pour import RIGHT_POUR_POSE_DEG

            q = list(map(radians, RIGHT_POUR_POSE_DEG["right"]))
            q[0] += radians(1)
            self.fake.set_joints("right", tuple(q))
            return "resume"

        self.visual_route(None, operator=drift, interrupt=True, error="持瓶臂偏离粗调参考位")

    def test_pretilted_finish_checks_flow_from_pause(self):
        result = self.visual_route(True, operator=lambda _: "finish", interrupt=True, early=True)
        self.assertTrue(result.completed)
        self.assertIsNone(result.pour.measured_ml)
        self.assertEqual(result.pour.issue, "reading_unavailable")

    def test_pretilted_read_error_retains_its_cause_in_formal_test(self):
        result = self.visual_route(True, scenario="test", interrupt=True, error="phone_offline")
        self.assertEqual(result.events[-1].state.value, "ABORTED")

    def test_operator_volume_preserves_probe_reread_pulse_and_return(self):
        from controller.adapters.volume import ManualVolumeReader

        with patch("builtins.input", side_effect=["0", "5", "5", "40"]) as prompt:
            result = self.visual_route(None, scenario="test", volume_reader=ManualVolumeReader(40))
        self.assertEqual(prompt.call_count, 4)
        self.assertTrue(result.goal_reached)
        self.assertEqual(result.pour.attempts, 2)

    def test_manual_pour_releases_and_reclaims_then_places_without_reading(self):
        result = self.visual_route(None, manual="DONE", scenario="test")
        self.assertTrue(result.success)
        self.assertFalse(result.goal_reached)
        self.assertIsNone(result.pour)
        self.assertIn("manual_pour_reclaimed", [e.progress for e in result.events])

    def test_manual_abort_never_reclaims_or_returns(self):
        result = self.visual_route(None, manual="ABORT", error="已取消手动试倒，不会返程或松爪，请现场接管处理")
        self.assertEqual(result.events[-1].state.value, "ABORTED")
        self.assertFalse(any(c.startswith("stop:") for c in self.fake.calls))

    def test_manual_console_still_owned_blocks_return(self):
        self.visual_route(None, manual="busy", error="网页控制权未释放，已取消返程")
        self.assertFalse(any(c.startswith("stop:") for c in self.fake.calls))

    def test_manual_wrist_not_back_at_reference_blocks_return(self):
        self.visual_route(None, manual="drift", error="持瓶臂偏离粗调参考位")

    def visual_route(self, flow_ok, warnings=(), scenario="experiment", *, operator=None, resume_route=None,
                     interrupt=False, early=False, error=None, top_up=False, manual=None, volume_reader=None):
        from contextlib import nullcontext
        from functools import partial

        from controller.adapters.approach import volume_pour
        from controller.adapters.round_trip import RoundTrip
        from controller.examples.round_trip import samples
        from controller.examples.volume_example import DemoReader
        from controller.live_runner import LiveConfig
        from controller.tests.test_live_runner import EXAMPLE
        from controller.types import MotionResult, PourState, Task
        from controller.x1_site import build_visual_bindings
        from grab_and_move.test import test_live_place
        from grab_and_move.test import test_pivot as pivot
        from pouring.site_pour import build_pulses
        from robot.errors import StopUnconfirmed
        from robot.supervision import SupervisionPolicy

        task = Task("red", 40.)
        self.configure_pick()
        place = test_live_place.PlaceTest()
        place.reset("right")
        common = self.vision._common()
        site = LiveConfig.load(EXAMPLE)
        site = replace(site, runtime=replace(site.runtime, calibration_id=common["id"]),
                       verified_warnings=warnings)
        if warnings:
            request = self.sdk._console_client

            def with_warnings(*args, **kwargs):
                response = request(*args, **kwargs)
                if "readings" in response:
                    components = response["readings"]["health"]["safety"]["component_health"]
                    components.update(dict.fromkeys(warnings, "error"))
                return response

            self.sdk._console_client = with_warnings
        from grab_and_move.prepare_pour import RIGHT_POUR_POSE_DEG
        q = RIGHT_POUR_POSE_DEG["right"]
        arm = replace(pivot.ARM, side="right", origin=pivot.np.array(common["neutral_origin_m"]["right"]))
        reference = pivot.Reference.load(self.vision.directory / "pour_right", common)
        bottle = reference.bottle
        preview = pivot.preview_j6(arm, bottle, q)
        self.assertLess(preview.end_j6_deg, preview.start_j6_deg)
        rim = pivot.np.array(preview.pour_lip_m) - [0, 0, .09]
        routes = []
        visual_stages = []

        def transport(devices, held, route, progress):
            routes.append((route, held))
            if route == "return_home":
                self.attach(place.http)
                self.enterContext(patch.object(Vision, "_common", return_value=common))
                self.client.chat.completions.create.side_effect = place.model
                return
            self.assertEqual(held.arm, "right")
            scene = self.prepared_scene()
            scene.http.q = pivot.np.deg2rad(q)
            scene.http.positions["right"] = arm.fk(scene.http.q)
            scene.http.grips["left"] = 1.526
            self.sdk._stubs["right_arm"] = scene.http
            self.enterContext(patch.object(Vision, "_common", return_value=common))
            mock_reference = replace(reference, view=replace(reference.view, images=scene.ref.view.images))

            def load_reference(directory, cal):
                self.assertEqual(directory, self.vision.directory / "pour_right")
                return mock_reference

            self.enterContext(patch.object(pivot.Reference, "load", side_effect=load_reference))
            readings = scene.http.readings

            def right_readings():
                status = readings()
                for side, target in RIGHT_POUR_POSE_DEG.items():
                    status["readings"][side+"_joints"]["position"] = pivot.np.deg2rad(target).tolist()
                return status

            scene.http.readings = right_readings
            # Grip settles after pickup. A change > .04 is valid during ordinary transport.
            current_opening = held.opening_rad + .07
            scene.http.grips["right"] = current_opening
            self.fake.set_joints("right", tuple(scene.http.q.tolist()))
            self.fake.set_gripper("right", current_opening, 1)

            def respond(**request):
                data = pivot.unpack(request)
                visual_stages.append(data["stage"])
                self.assertEqual(data["frame"], "right_zero")
                prompt = request["messages"][0]["content"]
                self.assertIn("右臂持瓶", prompt)
                self.assertNotIn("镜像", prompt)
                self.assertEqual(data["reference"]["right_joints_deg"], list(reference.view.right_joints_deg))
                pivot.np.testing.assert_allclose(data["current"]["right_joints_deg"], q, atol=1e-9)
                self.assertIn("X 前 Y 左 Z 上", prompt)
                self.assertIn("从右到左", prompt)
                mouth, axis = bottle.geometry(scene.http.positions["right"], arm.tcp)
                reply = {"capture_seq": data["capture_seq"], "action": "observed", "frame": "right_zero",
                         "mouth_m": mouth.tolist(), "axis": axis.tolist()}
                if data["stage"] == "approach":
                    self.assertIn("j6_preview", data)
                    reply.update(data["current"]["right"], action="j6_ready", rim_m=rim.tolist())
                return pivot.answer(reply)

            self.client.chat.completions.create.side_effect = respond

        pulse = Mock()

        def bind(devices, ready, result, wrist):
            from pouring.site_pour import bind_pulses

            if pulse.tilt_to.called:
                self.assertTrue(top_up)
                self.assertIsNot(result, ready.preparation.approach)
            else:
                self.assertIs(result, ready.preparation.approach)
            self.assertEqual(result.bottle.axis_local.tolist(), list(ready.bottle.axis_local))
            self.assertAlmostEqual(wrist.ready_deg, q[5])
            self.assertEqual(result.preview.pour_tilt_deg, 70.)
            self.assertAlmostEqual(result.sweep.end_j6_deg, q[5] - 47.5)
            self.assertIn("关节超出参考限位", result.sweep.obstruction)
            json.dumps(asdict(result), allow_nan=False)
            # Exercise the actual site geometry and reference binding. Only pulses are simulated.
            self.assertTrue(bind_pulses(devices, ready, result, wrist).get_state().upright)
            pulse.ready = ready
            state = PourState(0., True, True, True)
            pulse.get_state.return_value = state
            pulse.tilt_to.side_effect = lambda angle, speed: MotionResult(True, PourState(angle, False, True, True))
            pulse.return_upright.return_value = MotionResult(True, state)
            return pulse

        plan = replace(build_pulses(task), bind=bind)
        self.enterContext(patch("controller.x1_site.volume_pour", partial(volume_pour, sleep_fn=lambda _: None)))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"))
        load = self.enterContext(patch("controller.x1_site.import_module"))
        load.return_value.OpenAI.return_value = nullcontext(self.client)
        self.enterContext(patch("controller.x1_site.RoundTrip", side_effect=lambda *args, **kw:
                                RoundTrip(*args, transport=transport, resume_held=kw["resume_held"])))
        from pouring.flow_alignment import FlowReading

        messages = []
        flow = self.enterContext(patch("controller.x1_site.FlowHttpClient"))
        self.enterContext(patch("controller.x1_site.sleep"))
        if flow_ok is not None:
            site = replace(site, flow_url="http://127.0.0.1:8446/read")
            flow.return_value.read.return_value = FlowReading("ok", flow_detected=not flow_ok, confidence=1.)
        factory = Mock(return_value=plan)
        resume = None
        if resume_route:
            from controller.drive_resume import DriveResume
            from controller.types import PourResult
            from grab_and_move import HeldBottle, load_standard_route
            from grab_and_move.pick_gpt import BottleDetection
            from grab_and_move.route_execution import Checkpoint

            held = HeldBottle("old", "red", "right", None, .49,
                              BottleDetection(1, "red", "right", (1, 2), (1, 0), (1, 3), "right_near"))
            approach = resume_route == "approach"
            route = "to_tray_2" if approach else resume_route
            standard = load_standard_route(route)
            checkpoint = (Checkpoint(len(standard.stages), standard.goal, 0., settle_only=True)
                          if approach else Checkpoint(1, standard.start, 0.))
            prior = PourResult(True, 40., 40., 3) if resume_route == "return_home" else None
            resume = DriveResume("old_run", route, checkpoint, held, False, prior, arrived=approach, approach=approach)
            self.fake.set_gripper("right", .49, 1)
            self.fake.set_gripper("left", 0., 1)
            self.enterContext(patch.object(Vision, "pick", side_effect=AssertionError("repeated pick")))
        hooks = build_visual_bindings(site, task, messages.append, factory, scenario=scenario,
                                      manual_pour=manual is not None, resume=resume)
        if manual:
            factory.assert_not_called()
            self.assertIsNone(hooks.pour_factory)
            self.fake.release_route = Mock()
            self.fake.acquire_route = Mock()
            self.fake.route_request = Mock(side_effect=[
                {"owned": False}, {"owned": manual == "busy"}, {"mine": True},
            ])

            def prompt(_):
                self.fake.release_route.assert_called_once()
                self.fake.acquire_route.assert_not_called()
                self.assertFalse(runtime.status.lease_active)
                if manual == "drift":
                    angles = pivot.np.deg2rad(q).tolist()
                    angles[-1] -= .03
                    self.fake.set_joints("right", tuple(angles))
                return "ABORT" if manual == "ABORT" else "DONE"

            self.enterContext(patch("builtins.input", side_effect=prompt))
        if flow_ok is None:
            self.assertIsNone(hooks.confirm_no_flow)
            flow.assert_not_called()
        records = samples(task)
        if interrupt:
            records[-1:-1] = [{"status": "unreadable", "reason": "phone_offline"}] * 2
        if top_up:
            records.insert(-1, {"status": "ok", "volume_ml": 5.})
        if not manual and volume_reader is None:
            volume_reader = DemoReader(records)
        runtime, controller = build(
            self.fake, reader=volume_reader, operator=operator, scenario=scenario,
            manual_pour=manual is not None,
            pinch_pose=hooks.pinch_pose, ik=hooks.ik,
            adapter_limits=replace(LIVE_LIMITS, gripper_max_rad=1.526),
            grasp_factory=hooks.grasp_factory, reset_factory=hooks.reset_factory,
            hold_factory=hooks.hold_factory, pour_factory=hooks.pour_factory,
            confirm_no_flow=hooks.confirm_no_flow,
            policy=SupervisionPolicy(measured_only=True, check_load=hooks.check_load,
                                     check_initial_load=resume.check_feedback if resume else None),
        )
        if resume_route == "return_home":
            from controller.live_runner import _resume_return

            with runtime:
                result = _resume_return(runtime, hooks, controller.log, task, resume, scenario, False)
            self.assertTrue(result.completed, result.error)
            self.assertTrue(result.goal_reached)
            self.assertEqual(result.pour, prior)
            self.assertEqual([r for r, _ in routes], ["return_home"])
            self.assertEqual(routes[0][1].session_id, runtime.session_id)
            self.assertTrue(place.moves)
            self.assertFalse(visual_stages)
            pulse.tilt_to.assert_not_called()
            self.assertEqual(runtime.phase, "finished")
            return
        # The fixture console does not confirm a stop left behind by a failed
        # pour handoff, so the session exit reports it instead.
        exit_check = nullcontext() if flow_ok is not False and not error else self.assertRaises(StopUnconfirmed)
        with exit_check, runtime:
            result = controller.run(task, initial_volume_ml=0.)
        if manual:
            pulse.tilt_to.assert_not_called()
            self.fake.release_route.assert_called_once()
            if manual in ("ABORT", "busy"):
                self.fake.acquire_route.assert_not_called()
            else:
                self.fake.acquire_route.assert_called_once()
        if error:
            self.assertEqual(result.error, error)
            flow.return_value.reset.assert_not_called()
            self.assertEqual([route for route, _ in routes], ["to_tray_2"])
            return result
        if flow_ok is not False:
            self.assertTrue(result.completed, result.error)
        self.assertIsNotNone(result.before_pour, result.error)
        self.assertEqual(sum("持物标志未知（UNKNOWN）" in msg for msg in messages), 1)
        self.assertFalse(result.ready.robot.upright)
        self.assertAlmostEqual(result.before_pour.angle_deg, result.ready.preparation.tilt_deg)
        self.assertAlmostEqual(result.before_pour.angle_deg, bottle.angle(arm.fk(pivot.np.deg2rad(q))))
        self.assertFalse(result.before_pour.upright)
        self.assertEqual(visual_stages, ["grip", "approach"] * (2 if top_up else 1))
        self.assertEqual(messages.count("approach"), 1)
        if not manual:
            self.assertTrue(any(m.startswith("volume_policy start_deg=20 ") for m in messages))
            self.assertTrue(any(m.startswith("j6_sweep arm=right ") and "available_delta_deg=47.50" in m
                                for m in messages))
            self.assertIn("bind_j6", [event.progress for event in result.events])
        self.assertEqual([call.kwargs["timeout"] for call in load.return_value.OpenAI.call_args_list],
                         ([40.] if resume else [35., 40.]) + ([40.] if top_up else [])
                         + ([35.] if flow_ok is not False else []))
        steps = [e.progress for e in result.events if e.progress]
        if flow_ok is None:
            flow.return_value.reset.assert_not_called()
            self.assertNotIn("checking_no_flow", steps)
        else:
            flow.return_value.reset.assert_called_once_with()
            flow.return_value.read.assert_called_once_with()
            self.assertIn("checking_no_flow", steps)
        if flow_ok is False:
            self.assertFalse(result.success)
            self.assertEqual(result.error, "flow_detected")
            self.assertFalse(any(p.startswith("reset_handoff") for p in steps))
            self.assertEqual([route for route, _ in routes], ["to_tray_2"])
            self.assertFalse(place.checks)
            return
        self.assertEqual(result.success, not early, result.error)
        # The pour ends at the coarse reference; the reset owner takes the pre-tilted handoff.
        self.assertFalse(result.after_pour.upright)
        self.assertAlmostEqual(result.after_pour.angle_deg, result.before_pour.angle_deg)
        outcome = "unchecked" if flow_ok is None else "true"
        self.assertTrue(any(p.startswith(f"reset_handoff no_flow={outcome}") for p in steps))
        self.assertEqual([route for route, _ in routes], ["to_tray_2", "return_home"])
        self.assertIs(routes[0][1], routes[1][1])
        self.assertEqual(routes[0][1].initial_detection.position, "right_near")
        self.assertTrue(place.moves)
        self.assertEqual(bool(place.checks), scenario == "experiment")
        expected_angles = [] if manual else [20., 22.] + ([22.] if top_up else [])
        self.assertEqual([call.args for call in pulse.tilt_to.call_args_list], [(a, a / 3) for a in expected_angles])
        self.assertEqual(self.fake.calls.count("acquire"), 1)
        self.assertEqual(self.fake.calls.count("release"), 1)
        return result

    def test_camera_group_uses_only_authenticated_image_requests(self):
        from grab_and_move.test.pick_console import CAMERAS
        from grab_and_move.test.test_pick_vision import observation

        frames = observation(1).frames
        send = Mock(return_value={})
        self.sdk._console_client = send
        with self.runtime:
            http = SharedVision(self.runtime.grasp())
            with http.control(), patch("grab_and_move.test.pick_console.frame",
                                       side_effect=lambda source, reply: frames[source]):
                self.assertEqual(http.images(1).frames, frames)
                with self.assertRaises(RobotError):
                    http._call("rpc", {"key": "RobotControl/Move", "data": {}})
            self.assertEqual([call.args for call in send.call_args_list],
                             [("rpc", "POST", "shared", {"key": key, "data": {}}) for key in CAMERAS.values()])
            self.handoff()
            self.runtime.reset()
            self.runtime.finish()

    def test_move_denial_reports_reason_before_pose_submission(self):
        from grab_and_move.test.test_pick_vision import checkpoint_answer, unpack

        self.configure_pick()
        original = self.client.chat.completions.create.side_effect

        def deny_move(**request):
            data = unpack(request)
            if data.get("checkpoint") == "move":
                return checkpoint_answer(data["capture_seq"], "move", False)
            return original(**request)

        self.client.chat.completions.create.side_effect = deny_move
        with self.assertRaisesRegex(RobotError, "未通过确认 move.*路径净空"), self.runtime:
            self.vision.pick(self.runtime.grasp(), "red")
        self.assertEqual([key for key, _ in self.http.calls], ["gripper"])
        self.assertEqual(self.runtime.phase, "stopped")

    def test_model_denial_stops_before_motion(self):
        from grab_and_move.test import test_live_trip
        from grab_and_move.test.test_pick_vision import answer, unpack

        def deny(**request):
            data = unpack(request)
            if "checkpoint" in data:
                return answer({"capture_seq": data["capture_seq"], "checkpoint": data["checkpoint"], "approved": False})
            return test_live_trip.TripTests().model(**request)

        self.client.chat.completions.create.side_effect = deny
        with self.assertRaisesRegex(RobotError, "未通过确认"), self.runtime:
            self.vision.pick(self.runtime.grasp(), "red")
        self.assertFalse(self.http.calls)
        self.assertEqual(self.runtime.phase, "stopped")

    def test_new_alignment_replaces_initial_reference_across_stage_grants(self):
        from controller.adapters.vision import J6Hold, J6Reference, PausedHold
        from controller.types import J6Preparation, PourState

        ready = prepare_pour()[2]
        robot = replace(ready.robot, mode="live", upright=False)
        prep = J6Preparation(robot.observation_id, 22.56, .48, (0.,) * 6)
        ready = replace(ready, robot=robot, preparation=prep)
        devices = Mock(mode="live", session_id=robot.session_id, handoff_id=robot.handoff_id,
                       observation_id=robot.observation_id, phase="pour")
        latest = (0.02,) + (0.,) * 5
        arm = Mock(positions_rad=latest)
        devices.get_state.return_value.arms = {ready.arm: arm}
        reference = J6Reference()
        state = PourState(22.56, False, True, True)
        with patch("controller.adapters.vision.physical_hold", return_value=state):
            J6Hold(devices, ready, reference).capture_reference()
            paused = Mock(mode="live", session_id=robot.session_id, handoff_id=robot.handoff_id,
                          observation_id=robot.observation_id, phase="paused")
            paused.get_state.return_value.arms = {ready.arm: arm}
            monitor = PausedHold(paused, ready, reference)
            self.assertEqual(monitor.get_state(), state)
            arm.positions_rad = prep.joints_rad
            with self.assertRaisesRegex(RobotError, "持瓶臂偏离粗调参考位"):
                monitor.get_state()
            reference.pulse_returned = True
            with self.assertLogs("robot.j6_limits", "WARNING") as log:
                self.assertEqual(monitor.get_state(), state)
            self.assertIn("stage=handoff J1", log.output[0])
            arm.positions_rad = (*latest[:5], .04)
            with self.assertRaisesRegex(RobotError, "持瓶臂偏离粗调参考位"):
                monitor.get_state()

    def test_ordinary_hold_requires_upright_and_visual_start_checks_tilt(self):
        from controller.types import J6Preparation, PourState
        from controller.validation import validate_hold, validate_start

        ready = prepare_pour()[2]
        robot = replace(ready.robot, mode="live", upright=False)
        pose = J6Preparation(robot.observation_id, 22.56, .48, (0.,) * 6)
        tilted = replace(ready, robot=robot, preparation=pose)
        state = PourState(22.56, False, True, True)
        validate_start(tilted, state)
        with self.assertRaisesRegex(ValueError, "unverified_upright_hold"):
            validate_hold(state)
        for bad in (replace(state, angle_deg=24.), replace(state, upright=True),
                    replace(state, grip_verified=False), replace(state, base_stopped=False)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "j6_preparation_changed"):
                validate_start(tilted, bad)
        for changes in ({"robot": replace(robot, mode="mock")}, {"arm": "invalid"},
                        {"preparation": replace(pose, observation_id="stale")}, {"preparation": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(tilted, **changes)

    def test_tilted_bottle_collision_stops_before_approach(self):
        from grab_and_move import HeldBottle
        from grab_and_move.test import test_pivot as pivot

        scene = self.prepared_scene()
        mouth, axis = pivot.BOTTLE.geometry(scene.http.positions["left"], pivot.ARM.tcp)
        rim = mouth - .05 * axis

        def respond(**request):
            data = pivot.unpack(request)
            reply = scene.observation(data, rim=rim)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="move")
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "净空不足"), self.runtime:
            devices = self.runtime.grasp()
            self.vision.align_and_observe(devices, HeldBottle(devices.session_id, "blue", "left", None, .48))
        self.assertEqual(self.runtime.phase, "stopped")
        self.assertFalse(scene.http.calls)
        self.assertFalse(scene.http.commands)

    def test_inconsistent_axis_blocks_handoff_after_alignment(self):
        from grab_and_move import HeldBottle
        from grab_and_move.test import test_pivot as pivot

        scene = self.prepared_scene()
        preview = pivot.preview_j6(pivot.ARM, pivot.BOTTLE, pivot.POUR_POSE_DEG["left"])
        rim = pivot.np.array(preview.pour_lip_m) - [0, 0, .09]

        def respond(**request):
            data = pivot.unpack(request)
            reply = scene.observation(data, rim=rim)
            if data["stage"] == "approach":
                reply.update(data["current"]["left"], action="j6_ready")
            return pivot.answer(reply)

        self.client.chat.completions.create.side_effect = respond
        with self.assertRaisesRegex(RobotError, "视觉瓶轴与交接反馈不一致"), self.runtime:
            devices = self.runtime.grasp()
            self.vision.align_and_observe(devices, HeldBottle(devices.session_id, "blue", "left", None, .48))
        self.assertEqual(self.runtime.phase, "stopped")
        self.assertFalse(self.runtime.stop_result.confirmed)
        self.assertFalse(scene.http.calls)
        self.assertFalse(scene.http.commands)


class VisionHttpTests(unittest.TestCase):
    def test_pose_502_has_a_distinct_non_retryable_write_error(self):
        sdk = X1SdkConnection("offline.invalid:50051")
        sdk._token = "shared"
        with patch("robot.x1_sdk.HTTPConnection") as connect:
            http = connect.return_value
            http.getresponse.return_value.status = 502
            with self.assertRaises(ConsolePose502):
                sdk.submit_pose("left", (.1, 0., .2), (0., 0., 0.), .4)
            http.request.assert_called_once()
            with self.assertRaisesRegex(RobotError, "console_gripper_failed"):
                sdk.submit_gripper("left", .4, .2, .4)

    def test_async_pose_submission_uses_lease_and_fixed_speeds(self):
        import json
        from math import radians

        sdk = X1SdkConnection("offline.invalid:50051")
        sdk._token = "shared"
        with patch("robot.x1_sdk.HTTPConnection") as connect:
            http = connect.return_value
            response = http.getresponse.return_value
            response.status = 202
            response.read.return_value = b'{"job_id":4}'
            reply = sdk.submit_pose("left", (.1, 0., .2), (0., 0., 0.), .4)
        self.assertEqual(reply["job_id"], 4)
        method, path = http.request.call_args.args
        body = http.request.call_args.kwargs["body"]
        headers = http.request.call_args.kwargs["headers"]
        self.assertEqual((method, path, headers["x-control-token"]), ("POST", "/api/pose", "shared"))
        self.assertEqual(json.loads(body), {
            "side": "left", "frame": "left_arm_neutral", "execution": "single_arm_ik",
            "xyz": [.1, 0., .2], "rpy": [0., 0., 0.], "speed": .025, "angular_speed": radians(10),
        })
        http.close.assert_called_once_with()
