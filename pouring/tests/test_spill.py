"""Phone review and adjustment with local frames, synthetic model replies and no hardware."""
from importlib.util import find_spec
from io import BytesIO
import json
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from PIL import Image

from controller.types import MotionResult, PourState, Task, VolumeReading
from grab_and_move.spill import Spill, inspect_spill, phone_image
from pouring.spill import SpillMonitor
from pouring.volume_policy import VolumePlan
from robot.errors import RobotError


def jpeg(shade):
    stream = BytesIO()
    Image.new("RGB", (12, 10), (shade, 0, 0)).save(stream, "JPEG")
    return stream.getvalue()


MISS = Spill("before", "after", "drops", "left", 20.)


def answer(payload):
    message = SimpleNamespace(refusal=None, content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])


class SpillTests(TestCase):
    def replay(self, readings, reviews, *, capture=None, adjustment_error=None):
        ready = SimpleNamespace(bottle=SimpleNamespace(color="red"))
        home = PourState(0., True, True, True)
        self.executor = Mock(ready=ready)
        self.executor.get_state.return_value = home
        self.executor.tilt_to.return_value = MotionResult(True, PourState(20., False, True, True))
        self.executor.return_upright.return_value = MotionResult(True, home)
        self.reader = Mock()
        self.reader.read.side_effect = [VolumeReading("ok", x) for x in readings]
        self.compare = Mock(side_effect=reviews)
        self.adjust = Mock(side_effect=adjustment_error)
        self.capture = capture or Mock(side_effect=[jpeg(i) for i in range(0, 240, 20)])
        self.events = []
        reference = SimpleNamespace(tilt_at_delta=lambda angle: 30 + angle, delta_for_tilt=lambda goal, limit: goal - 30)
        monitor = SpillMonitor(self.capture, self.compare, self.adjust, self.events.append, lambda executor: reference)
        policy = VolumePlan.round_trip().build(self.events.append, sleep_fn=lambda _: None)
        policy.spill = monitor
        result = policy.run(Task("red", 40.), ready, self.executor, self.reader)
        self.angles = [c.args[0] for c in self.executor.tilt_to.call_args_list]
        return result

    def test_probe_and_formal_misses_never_raise_angle_or_reuse_old_water(self):
        result = self.replay([0, 0, 5, 5, 5, 40], [MISS, None, MISS, None])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.angles, [20, 20, 22, 22])
        self.assertEqual(self.adjust.call_count, 2)
        self.assertEqual(self.capture.call_count, 7)  # Initial, four returns and two new baselines.
        pairs = [c.args[:2] for c in self.compare.call_args_list]
        self.assertEqual(pairs[1][1], pairs[2][0])
        self.assertNotEqual(pairs[0][1], pairs[1][0])
        self.assertEqual(pairs[0], (phone_image(jpeg(0)), phone_image(jpeg(20))))
        self.executor.stop.assert_not_called()

    def test_last_pulse_is_classified_even_when_it_reaches_target(self):
        result = self.replay([0, 40, 40], [MISS])
        self.assertTrue(result.success)
        self.compare.assert_called_once()
        self.adjust.assert_not_called()
        self.assertEqual(self.angles, [20])
        self.assertTrue(any("spill_detected" in msg for msg in self.events))

    def test_no_extra_dose_after_repeated_spills_or_failed_adjustment(self):
        result = self.replay([0, 0, 0, 0], [MISS] * 3)
        self.assertIn("spill_correction_limit", result.error)
        self.assertEqual((result.attempts, self.adjust.call_count), (3, 2))
        self.executor.stop.assert_called_once()
        result = self.replay([0, 6, 6, 6], [None, MISS], adjustment_error=RuntimeError("blocked"))
        self.assertIn("blocked", result.error)
        self.assertEqual(self.angles, [20, 22])
        self.executor.stop.assert_called_once()

    def test_uncertain_retries_replace_probe_and_formal_no_flow_steps(self):
        result = self.replay([0, 0, 0, 5, 5, 5, 40], ["uncertain", "uncertain", None, "uncertain", None])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.angles, [20, 22, 24, 26, 28])
        self.assertEqual(self.capture.call_count, 6)
        self.adjust.assert_not_called()
        self.assertTrue(any("spill_uncertain_retry=3/5" in msg for msg in self.events))

    def test_uncertain_limit_is_shared_even_after_clear(self):
        result = self.replay([0] * 7, ["uncertain"] * 6)
        self.assertIn("spill_uncertain_retry_limit", result.error)
        self.assertEqual(self.angles, [20, 22, 24, 26, 28, 30])
        self.executor.stop.assert_called_once()
        result = self.replay([0, 0] + [5] * 7, ["uncertain", None] + ["uncertain"] * 5)
        self.assertIn("spill_uncertain_retry_limit", result.error)
        self.assertEqual(self.angles, [20, 22, 24, 26, 28, 30, 32])
        self.executor.stop.assert_called_once()

    def test_uncertain_does_not_override_stop_or_confirmed_miss(self):
        result = self.replay([0, 40, 40], ["uncertain"])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.angles, [20])
        result = self.replay([0, 5, 5, 40], [None, "uncertain"])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.angles, [20, 22])
        result = self.replay([0, 0, 0, 40, 40], ["uncertain", MISS, None])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.angles, [20, 22, 22])
        self.adjust.assert_called_once()

    def test_missing_image_or_invalid_verdict_stops_before_next_dose(self):
        result = self.replay([0], [], capture=Mock(side_effect=TimeoutError("timeout")))
        self.assertEqual(self.angles, [])
        self.assertIn("spill_prepare_failed", result.error)
        for failure in (RobotError("invalid_spill_reply"), TimeoutError("timeout")):
            result = self.replay([0], [failure])
            self.assertIn("spill_check_failed", result.error)
            self.assertEqual(self.angles, [20])
            self.executor.stop.assert_called_once()
            self.adjust.assert_not_called()

    def test_structured_verdict_and_image_order(self):
        client = Mock()
        request = client.chat.completions.create
        request.side_effect = [answer(dict(outcome=verdict, evidence=kind, side=side)) for verdict, kind, side in (
            ("spill", "wall", "right"), ("clear", "none", "unknown"), ("uncertain", "none", "unknown"),
            ("uncertain", "wall", "unknown"), ("spill", "none", "left"), ("clear", "puddle", "right"),
            ("unknown", "wall", "left"))]
        args = (client, "offline", "first", "second", 25)
        self.assertEqual(inspect_spill(*args), Spill("first", "second", "wall", "right", 25))
        content = request.call_args.kwargs["messages"][1]["content"]
        self.assertEqual([x["image_url"]["url"] for x in content if "image_url" in x], ["first", "second"])
        self.assertIsNone(inspect_spill(*args))
        self.assertEqual(inspect_spill(*args), "uncertain")
        for _ in range(4):
            with self.assertRaises(RobotError):
                inspect_spill(*args)


@skipUnless(find_spec("openai"), "Serial vision uses the root .venv")
class SerialSpillTests(TestCase):
    def setUp(self):
        import os
        from dataclasses import asdict
        from grab_and_move.test import test_pivot as pivot
        from pouring.serial_spill import serial_spill
        from pouring.controller import PourProfile
        from pouring.pulse import VolumePulse

        scene = pivot.SessionTests()
        self.addCleanup(scene.doCleanups)
        scene.setUp()
        self.scene = scene
        cal = scene.cal | {"neutral_origin_m": dict(left=pivot.ARM.origin.tolist(), right=[.3, -.2, .5])}
        handoff = scene.root / "handoff.json"
        record = dict(host=scene.http.host, side="left", calibration=cal["id"], head=pivot.ARM.head, warnings=[],
                      joints_deg=pivot.np.rad2deg(scene.http.q).tolist(), rim_m=pivot.J6_RIM.tolist(),
                      bottle=asdict(pivot.BOTTLE))
        handoff.write_text(json.dumps(record))
        args = SimpleNamespace(arm="left", server=scene.http.host+":50051", volume_url="http://phone/read",
                               onset_mode="volume", joint_index=5, direction=1, max_angle=55., spill_approach=handoff)
        self.enterContext(patch.dict(os.environ, OPENAI_MODEL="offline", OPENAI_API_KEY="offline"))
        self.enterContext(patch("pouring.serial_spill.PickHTTP", return_value=scene.http))
        self.enterContext(patch("pouring.serial_spill.calibration", return_value=cal))
        self.enterContext(patch.object(pivot.Reference, "load", return_value=scene.ref))
        client = self.enterContext(patch("pouring.serial_spill.OpenAI"))
        client.return_value.__enter__.return_value = scene.api
        self.monitor = serial_spill(args)
        self.monitor.capture = lambda: jpeg(0)
        self.monitor.pending = MISS
        self.pulse = VolumePulse(PourProfile(20., .5, 3.))
        self.executor = Mock()
        self.executor.pourer.arm = scene.http
        self.executor.pourer.upright = tuple(scene.http.q)
        self.executor.get_state.return_value = PourState(0., True, True, True)

        def update(*, expected_deg):
            pivot.np.testing.assert_allclose(expected_deg, pivot.np.rad2deg(scene.http.q))
            self.executor.pourer.upright = tuple(scene.http.q)
            return MotionResult(True, self.executor.get_state())

        self.executor.update_upright_reference.side_effect = update

    def plan(self, dx):
        from grab_and_move.test import test_pivot as pivot

        def respond(**request):
            data = pivot.unpack(request)
            self.assertEqual(data["spill"]["phone_side"], "left")
            self.assertEqual(data["limits"]["step_m"], .020)
            self.assertEqual(data["limits"]["total_m"], .020)
            self.assertEqual(data["limits"]["max_moves"], 1)
            content = request["messages"][1]["content"]
            self.assertEqual([x["image_url"]["url"] for x in content if "image_url" in x][-2:],
                             ["before", "after"])
            reply = self.scene.observation(data, rim=pivot.J6_RIM)
            reply.update(data["current"]["left"])
            if "last_move" in data:
                reply.update(action="j6_ready")
            else:
                reply["position_m"][0] += dx
                reply.update(action="move")
            return answer(reply)

        self.scene.api.chat.completions.create.side_effect = respond

    def test_uncertain_uses_nominal_tilt_without_tracking_compensation(self):
        import numpy as np
        from grab_and_move.test.test_pivot import ARM, BOTTLE

        self.monitor.pending = None
        self.monitor.compare = Mock(return_value="uncertain")
        self.monitor.before(self.executor, self.pulse, limit_deg=55.)
        self.pulse.observe(19.2559)
        correction = self.pulse.after_return(55., None)
        self.assertTrue(self.monitor.after(self.executor, self.pulse))
        with self.assertRaisesRegex(RobotError, "spill_retry_outside_j6_sweep"):
            self.monitor.before(self.executor, correction, limit_deg=21.)
        retry = self.monitor.before(self.executor, correction, limit_deg=55.)

        def tilt(delta):
            joints = self.scene.http.q.copy()
            joints[5] += np.deg2rad(delta)
            return BOTTLE.angle(ARM.fk(joints))

        self.assertAlmostEqual(tilt(retry.command_deg) - tilt(20.), 2.)
        self.assertEqual(retry.correction, 0)
        self.assertEqual(self.scene.http.pose_count, 0)

    def test_retry_preserves_absolute_goal_across_rebind_and_requires_full_clearance(self):
        from dataclasses import replace
        from grab_and_move.pivot_control import J6Sweep
        from grab_and_move.test.test_pivot import ARM, np

        previous = self.monitor.approach(self.executor)
        joints = np.array(previous.joints_deg)
        joints[5] += 1.
        fresh = replace(previous, joints_deg=tuple(joints), pose=ARM.fk(np.deg2rad(joints)))
        blocked = replace(fresh, sweep=J6Sweep(joints[5] + 20.))
        # The shared controller can rebind after a read interruption.
        monitor = SpillMonitor(self.monitor.capture, Mock(return_value="uncertain"), Mock(), Mock(),
                               Mock(side_effect=[previous, blocked, fresh]))
        monitor.before(self.executor, self.pulse, limit_deg=55.)
        monitor.after(self.executor, self.pulse)
        with self.assertRaisesRegex(RobotError, "spill_retry_outside_j6_sweep"):
            monitor.before(self.executor, self.pulse, limit_deg=55.)
        retry = monitor.before(self.executor, self.pulse, limit_deg=55.)
        self.assertAlmostEqual(retry.command_deg, 21.)
        self.assertAlmostEqual(fresh.tilt_at_delta(retry.command_deg), previous.tilt_at_delta(20.) + 2.)

    def test_adjusts_once_then_rechecks_and_adopts_new_reference(self):
        self.plan(.0015)
        self.monitor.before(self.executor, self.pulse, limit_deg=55.)
        self.assertEqual(self.scene.http.pose_count, 1)
        self.assertEqual(self.scene.api.chat.completions.create.call_count, 2)
        self.executor.update_upright_reference.assert_called_once()
        self.assertIsNone(self.scene.http._token)
        self.assertIsNone(self.monitor.pending)

    def test_spill_travel_limit_applies_to_plan_and_actual_motion(self):
        from dataclasses import replace
        from grab_and_move.pivot import SPILL_LIMITS
        from grab_and_move.test.test_pivot import ARM, BOTTLE, J6_RIM, POSE, Q, check_adjustment, check_move, np

        view = SimpleNamespace(pose=POSE, active_joints=np.rad2deg(Q))
        def shifted(dx):
            return replace(POSE, position_m=(POSE.position_m[0]+dx, *POSE.position_m[1:]))

        target = shifted(.020)
        check_move(ARM, BOTTLE, view, target, J6_RIM, SPILL_LIMITS, approach_only=True)
        check_adjustment(ARM, BOTTLE, POSE, target, target, ARM.solve(target, Q), J6_RIM, "spill")
        actual = shifted(.0201)
        with self.assertRaisesRegex(RobotError, "实测步长超限"):
            check_adjustment(ARM, BOTTLE, POSE, target, actual, ARM.solve(actual, Q), J6_RIM, "spill")

    def test_within_limit_still_requires_j6_alignment(self):
        self.plan(.012)
        with self.assertRaisesRegex(RobotError, "预计出液点偏离筒口"):
            self.monitor.before(self.executor, self.pulse, limit_deg=55.)
        self.assertEqual(self.scene.http.pose_count, 0)
        self.executor.update_upright_reference.assert_not_called()

    def test_oversize_gpt_proposal_never_moves_or_rebinds(self):
        self.plan(.0201)
        with self.assertRaisesRegex(RobotError, "步长超限"):
            self.monitor.before(self.executor, self.pulse, limit_deg=55.)
        self.assertEqual(self.scene.http.pose_count, 0)
        self.executor.update_upright_reference.assert_not_called()
