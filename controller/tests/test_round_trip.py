"""Two-tray controller checks. No physical robot, phone, model or site files."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from controller.adapters.approach import J6Setup, volume_pour
from controller.adapters.round_trip import RoundTrip
from controller.examples.grasp_example import sample_hold_report
from controller.examples.module_fixtures import TASK, action
from controller.examples.round_trip import build_round_trip
from controller.examples.volume_example import DemoReader
from controller.live_runner import LiveBindings
from controller.run import main
from controller.state_machine import TaskLog, TaskState
from controller.tests.test_bottle_transfer import picked
from controller.tests.test_console import ConsoleCase
from controller.tests.test_live import LiveHoldMonitor, build, fake_fk, fake_ik
from controller.types import MotionResult, PourState, VolumeReading
from grab_and_move.prepare_pour import POUR_POSE_DEG
from perception.volume.hdc_camera import HdcCameraServer
from perception.volume.result import Reading
from pouring.controller import PourProfile
from pouring.integration import VolumeAngleSearchConfig
from pouring.source_level import FixedStartAnglePlanner
from pouring_api.tests.test_j6 import holding_status
from robot.mock import MockRobot


def progress(result):
    return [e.progress for e in result.events if e.progress]


class RoundTripTests(unittest.TestCase):
    def controller(self, *volumes, operator=None):
        self.actions = []
        self.reader = Mock()
        self.reader.read.side_effect = [
            VolumeReading(v) if isinstance(v, str) else VolumeReading("ok", v) for v in volumes
        ]
        return build_round_trip(
            "right_far", self.reader, log=TaskLog(), scenario="experiment", operator=operator,
            runtime=MockRobot(on_dispatch=self.actions.append), sleep_fn=lambda _: None,
        )

    def test_cli_round_trip_all_slots_with_log(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            path = Path(temp) / "runs.jsonl"
            for color, slot in zip(("red", "green", "yellow", "blue"),
                                   ("left_near", "right_far", "left_far", "right_near"), strict=True):
                code = main(["--color", color, "--target-ml", "40", "--round-trip", slot,
                             "--log", str(path)])
                self.assertEqual(code, 0)
                row = json.loads(path.read_text().splitlines()[-1])
                self.assertEqual(row["mode"], "mock")
                self.assertTrue(row["success"])
                self.assertEqual(row["pour"]["attempts"], 2)
                steps = [e["progress"] for e in row["events"] if e["progress"]]
                self.assertEqual(steps[0:2], [f"pick color={color}", f"picked position={slot}"])
                self.assertEqual(steps[-1], f"place position={slot}")
                self.assertEqual(steps.count("approach"), 1)
                self.assertEqual(steps.count("pulse_reference_verified"), 1)

    def test_cli_uses_one_http_reader_for_baseline_probe_and_formal_pulse(self):
        camera = Mock()
        camera.capture.return_value = b"test"
        samples = [Reading("cv", "below_range")] + [
            Reading("cv", "ok", value) for value in (5, 5, 25, 40)
        ]
        with TemporaryDirectory() as tmp, HdcCameraServer(camera, control_port=0) as bridge, \
                patch("perception.volume.read_volume", side_effect=samples), \
                patch("controller.run.sleep"), redirect_stdout(StringIO()):
            path = Path(tmp) / "runs.jsonl"
            code = main(["--round-trip", "--color", "blue", "--target-ml", "40",
                         "--volume-url", bridge.control_url + "/read", "--log", str(path)])
            row = json.loads(path.read_text())
        self.assertEqual(code, 0)
        self.assertEqual(row["volume_source"], "http")
        self.assertEqual(row["pour"]["attempts"], 3)
        self.assertEqual(camera.capture.call_count, 5)

    def test_cli_rejects_mixed_modes(self):
        with redirect_stderr(StringIO()), patch("controller.live_runner.X1SdkConnection") as sdk:
            for flags in (["--mode", "live"], ["--gpt"]):
                with self.assertRaises(SystemExit):
                    main(["--color", "blue", "--target-ml", "40", "--round-trip", "left_far", *flags])
            sdk.assert_not_called()

    def test_probe_reaches_target_no_formal_pulse(self):
        result = self.controller("below_range", 40, 40).run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual([a.phase for a in self.actions], ["grasp"]*2 + ["pour"]*2 + ["reset"]*2)
        self.assertEqual({a.session_id for a in self.actions}, {result.session_id})

    def test_invalid_pick_stops_before_drive(self):
        with patch("controller.examples.round_trip._pick", return_value=picked("old", "left_near")):
            result = self.controller().run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "held_bottle_mismatch")
        self.assertEqual(self.actions, [])
        self.reader.read.assert_not_called()

    def test_stale_measurement_after_transfer_blocks_approach(self):
        def stale(devices, held):
            return sample_hold_report(devices.session_id, held.color, "hold", "before", devices.observation_id)

        with patch("controller.examples.round_trip._observe", stale):
            result = self.controller().run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "stale_observation")
        self.reader.read.assert_not_called()

    def test_probe_failure_does_not_restore_or_move_home(self):
        with patch("controller.examples.round_trip._prepare", side_effect=ValueError("alignment_failed")):
            result = self.controller("below_range").run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "alignment_failed")
        self.assertIsNone(result.reset)
        self.assertNotIn("pulse_reference_verified", progress(result))

    def test_lost_camera_blocks_return_and_release(self):
        result = self.controller("below_range", 5, "error").run(TASK, initial_volume_ml=0)
        self.assertEqual(result.events[-1].state, TaskState.ABORTED)
        self.assertIsNone(result.reset)
        self.assertNotIn("pulse_reference_verified", progress(result))
        self.assertNotIn("reset", [a.phase for a in self.actions])

    def test_resume_rereads_before_reapproach(self):
        for readings, approaches in (([40], 1), ([25, 40], 2)):
            task = self.controller("below_range", 5, "error", *readings, operator=lambda _: "resume")
            result = task.run(TASK, initial_volume_ml=0)
            self.assertTrue(result.success, result.error)
            self.assertEqual(progress(result).count("approach"), approaches)
            self.assertEqual(progress(result)[-1], "place position=right_far")
            if approaches == 2:
                epochs = {a.epoch for a in self.actions if a.phase == "pour"}
                self.assertEqual(len(epochs), 2)

    def test_bad_final_pose_blocks_return_even_after_goal(self):
        from controller.examples.round_trip import _prepare
        # The pour module raises on its own end verification, so the successful
        # PourResult never reaches the state machine. The gate still holds.

        class Tilted:
            """Report the pulse normally, then show a tilt that never settled."""

            def __init__(self, pulse):
                self.ready = pulse.ready
                self._pulse = pulse
                self.drifted = False

            def tilt_to(self, angle, speed):
                return self._pulse.tilt_to(angle, speed)

            def return_upright(self):
                return self._pulse.return_upright()

            def get_state(self):
                state = self._pulse.get_state()
                if self.drifted:
                    return PourState(5., False, True, True)
                return state

            def stop(self):
                self._pulse.stop()

        wrapper = []

        def incomplete(devices, ready):
            tilted = Tilted(_prepare(devices, ready))
            wrapper.append(tilted)
            return tilted

        # The pour policy re-verifies the hold between pulses, so the drift must
        # appear only after the final target reading and before the reset handoff.
        with patch("controller.examples.round_trip._prepare", incomplete):
            controller = self.controller("below_range", 40, 40)
            readings = iter(controller.reader.read.side_effect)
            hits = []

            def trigger():
                reading = next(readings)
                if reading.status == "ok" and reading.volume_ml == TASK.target_ml:
                    hits.append(reading)
                    if len(hits) == 2:
                        wrapper[0].drifted = True
                return reading

            controller.reader.read.side_effect = trigger
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "unverified_upright_hold")
        self.assertEqual(len(hits), 2, "the pour read the target before the pose check failed")
        self.assertIsNone(result.reset)
        self.assertNotIn("reset", [a.phase for a in self.actions])

    def test_drive_failure_never_advances_to_next_step(self):
        from controller.examples.round_trip import _transport

        for route in ("to_tray_2", "return_home"):
            def travel(devices, held, goal, report, failed_route=route):
                if goal == failed_route:
                    raise RuntimeError("drive_failed")
                _transport(devices, held, goal, report)

            with self.subTest(route=route), patch("controller.examples.round_trip._transport", travel):
                result = self.controller("below_range", 40, 40).run(TASK, initial_volume_ml=0)
                self.assertEqual(result.error, "drive_failed")
                self.assertNotIn("place position=right_far", progress(result))
                if route == "to_tray_2":
                    self.reader.read.assert_not_called()
                else:
                    self.assertEqual(result.failed_at, TaskState.RETURNING)

    def test_conflicting_pulse_binding_cannot_tilt(self):
        pulse = Mock()
        with patch("controller.examples.round_trip._prepare", return_value=pulse):
            result = self.controller("below_range").run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "invalid_prepared_handoff")
        pulse.tilt_to.assert_not_called()
        self.assertIsNone(result.reset)

    def test_missing_callbacks_fail_during_assembly(self):
        with self.assertRaisesRegex(TypeError, "observe_hold"):
            RoundTrip(Mock(), None, Mock(), Mock())
        with self.assertRaisesRegex(TypeError, "pour_factory"):
            LiveBindings.round_trip(pinch_pose=fake_fk, ik=fake_ik, trip=Mock(),
                                    hold_factory=LiveHoldMonitor, pour_factory=None)
        with self.assertRaisesRegex(TypeError, "executor binding"):
            J6Setup(Mock(), None)

    def test_site_pour_rejects_invalid_handoff_before_motion(self):
        from controller.examples import site_pour

        plan = site_pour.build_pulses(TASK)
        self.assertIs(plan.bind, site_pour.bind_pulses)
        wrist = Mock()
        with self.assertRaisesRegex(ValueError, "expected_live_preparation"):
            plan.bind(Mock(mode="live"), SimpleNamespace(arm="right"), Mock(), wrist)
        wrist.rotate_j6_to.assert_not_called()


class SharedLeaseTests(ConsoleCase):
    def test_live_assembly_with_fake_grasp_route_and_wrist_feedback(self):
        self.use_fake_devices()
        log = TaskLog()
        held = []

        def pick(devices, color):
            grip = devices.gripper.close("left", context=action(devices))
            self.assertEqual(grip.status, "SUCCEEDED")
            held.append(replace(picked(devices.session_id, "left_near"), opening_rad=.5))
            return held[0]

        def observe(devices, bottle):
            self.assertIs(bottle, held[0])
            first = devices.get_observation(required=(), timeout_s=1)
            last = devices.get_observation(required=(), timeout_s=1)
            report = sample_hold_report(devices.session_id, bottle.color, uuid4().hex,
                                        first.observation_id, last.observation_id)
            report["request"]["environment"] = "live"
            return report

        def place(devices, bottle):
            self.assertIs(bottle, held[0])
            self.assertEqual(devices.phase, "reset")
            self.assertEqual(devices.gripper.open("left", .8, context=action(devices)).status, "SUCCEEDED")

        def feedback(status):
            holding_status(status)
            if self.job and self.job["state"] == "succeeded" and self.posts[-1].get("side") == "left":
                status["readings"]["left_joints"]["position"] = self.posts[-1]["targets"][0]
            else:
                status["readings"]["left_joints"]["position"] = self.posts[4]["targets"][0]

        start = POUR_POSE_DEG["left"]
        approach = SimpleNamespace(pose=SimpleNamespace(frame="left_zero"), joints_deg=start, preview=SimpleNamespace(
            problem=None, start_j6_deg=start[5], end_j6_deg=start[5]+30))

        def align(devices, ready):
            self.assertEqual(devices.phase, "pour")
            self.hook = feedback
            self.advance(1)
            return approach

        def bind(devices, ready, result, wrist):
            self.assertIs(result, approach)
            # A synthetic mapping only for this fixture. The production mapping
            # belongs to the pour owner.
            state = PourState(0, True, True, True)
            pulse = Mock(ready=ready)
            pulse.get_state.return_value = state

            def tilt(angle, speed):
                wrist.rotate_j6(angle, speed).result(timeout=2)
                return MotionResult(True, PourState(angle, False, True, True))

            def back():
                self.assertAlmostEqual(wrist.return_to_ready(10).result(timeout=2).actual_deg, start[5])
                return MotionResult(True, state)

            pulse.tilt_to.side_effect = tilt
            pulse.return_upright.side_effect = back
            return pulse

        def pour(config, progress):
            return volume_pour(
                config, progress, prepare=J6Setup(align, bind), planner=FixedStartAnglePlanner(),
                probe=PourProfile(20, .2, 3), search=VolumeAngleSearchConfig(empty_baseline_zero=True),
                sleep_fn=lambda _: None,
            )

        hooks = LiveBindings.round_trip(
            pinch_pose=fake_fk, ik=fake_ik, trip=RoundTrip(pick, observe, place, log.progress),
            hold_factory=LiveHoldMonitor, pour_factory=pour,
        )
        reader = DemoReader([{"status": "below_range"}] + [
            {"status": "ok", "volume_ml": value} for value in (5, 5, 40)
        ])
        runtime, controller = build(
            self.connection, log=log, reader=reader, grasp_factory=hooks.grasp_factory,
            reset_factory=hooks.reset_factory, hold_factory=hooks.hold_factory, pour_factory=hooks.pour_factory,
        )
        with patch("controller.adapters.round_trip.move_base") as drive, \
                patch("pouring_api.j6.sleep", self.advance), runtime:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual([call.args[1] for call in drive.call_args_list], ["to_tray_2", "return_home"])
        self.assertTrue(all(call.kwargs["held"] is held[0] for call in drive.call_args_list))
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertEqual(len(self.posts), 14)
        self.assertNotIn("/api/stop", self.requests)
