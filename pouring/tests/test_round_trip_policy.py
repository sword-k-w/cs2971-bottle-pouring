"""Replay the launcher's actual third command and the shared site without devices."""

import os
import shlex
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from controller.live_runner import LiveConfig
from controller.types import MotionResult, PourState, Task, VolumeReading
from pouring import live_cli
from pouring.integration import AdaptivePourConfig
from pouring.site_pour import build_pulses
from pouring.volume_policy import VolumePlan

ROOT = Path(__file__).resolve().parents[2]
TASK = Task("red", 40.)
EMPTY = VolumeReading("below_range")
HIDDEN = VolumeReading("unreadable", reason="meniscus_not_visible")


class RoundTripPolicyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        preview = subprocess.check_output(
            ["bash", "scripts/live-round-trip"], cwd=ROOT, text=True,
            env={"PATH": os.defpath, "POSITION": "left_near", "COLOR": TASK.color},
        )
        command = next(line for line in preview.splitlines() if " -m pouring.live_cli " in line)
        cls.argv = shlex.split(command)[4:]  # python -B -m pouring.live_cli ...

    def shared(self, *, max_attempts=None, settle_s=2.):
        site = LiveConfig.load(ROOT / "controller/live.example.json")
        config = AdaptivePourConfig(max_attempts=site.max_attempts if max_attempts is None else max_attempts,
                                    retry_read_errors=False, settle_s=settle_s)
        return build_pulses(TASK).make_pour(config, Mock(), setup=Mock()).policy

    def replay(self, samples, *, standalone):
        actions = []
        ready = live_cli._ready("left", TASK.color)
        executor = Mock(ready=ready, stopped=False)
        home = PourState(0., True, True, True)
        executor.get_state.return_value = home

        def tilt(angle, speed):
            actions.append(("tilt", angle, speed))
            return MotionResult(True, PourState(angle, False, True, True))

        def back():
            actions.append(("return",))
            return MotionResult(True, home)

        def wait(seconds):
            actions.append(("wait", seconds))

        def read():
            actions.append(("read",))
            sample = next(values)
            return sample if isinstance(sample, VolumeReading) else VolumeReading("ok", sample)

        executor.tilt_to.side_effect = tilt
        executor.return_upright.side_effect = back
        values = iter(samples)
        reader = Mock()
        reader.read.side_effect = read
        if standalone:
            build = VolumePlan.build
            with patch.object(live_cli, "_confirm") as confirm, \
                    patch.object(live_cli, "_serial_spill") as spill, \
                    patch.object(live_cli, "connect_x2robot"), patch.object(live_cli, "X2JointPourer"), \
                    patch.object(live_cli, "X2PourExecutor", return_value=executor), \
                    patch.object(live_cli, "_ready", return_value=ready), \
                    patch.object(live_cli, "VolumeHttpClient", return_value=reader), \
                    patch.object(live_cli, "_save") as save, redirect_stdout(StringIO()), \
                    patch.object(VolumePlan, "build", lambda plan, progress: build(plan, progress, sleep_fn=wait)):
                status = live_cli.main(self.argv)
            spill.assert_not_called()
            confirm.assert_called_once_with("MOVE")
            report = save.call_args.args[1].copy()
            self.assertEqual(report.pop("exit_code"), status)
            self.assertEqual(status, 0 if report["success"] else
                             3 if report["issue"] == "goal_unreached" else 1)
        else:
            policy = self.shared()
            policy.sleep = policy.onset_searcher.sleep = wait
            report = vars(policy.run(TASK, ready, executor, reader))
        executor.stop.assert_not_called()
        return actions, report

    def compare(self, samples):
        actual = self.replay(samples, standalone=False)
        self.assertEqual(actual, self.replay(samples, standalone=True))
        return actual

    def test_empty_baseline_probes_beyond_eight_until_angle_limit(self):
        actions, report = self.compare([EMPTY] * 37)
        self.assertEqual(report["attempts"], 36)
        self.assertEqual(report["issue"], "goal_unreached")
        expected = [("read",)]
        for angle in range(20, 56):
            expected.extend([("tilt", angle, angle / 3), ("wait", .5), ("return",), ("wait", 2), ("read",)])
        self.assertEqual(actions, expected)

    def test_ninth_probe_finds_flow_and_counts_toward_total_limit(self):
        # Baseline, eight empty probes, onset, confirmation, then 91 small doses.
        actions, report = self.compare([0.] * 9 + [5., 5.] + [5. + i * .2 for i in range(1, 92)])
        self.assertEqual(report["error"], "attempt_limit")
        self.assertEqual(report["attempts"], 100)
        self.assertEqual(sum(a[0] == "tilt" for a in actions), 100)

    def test_overshoot_preserves_shared_result_for_serial_handoff(self):
        _, report = self.compare([0., 5., 42.01])
        self.assertEqual(report["issue"], "goal_unreached")
        self.assertEqual(report["measured_ml"], 42.01)

    def test_baseline_at_or_above_threshold_never_tilts(self):
        for baseline in (38., 43.):
            with self.subTest(baseline=baseline):
                actions, report = self.compare([baseline])
                self.assertEqual(actions, [("read",)])
                self.assertEqual(report["attempts"], 0)
                self.assertEqual(report["error"], "baseline_at_stop_threshold")

    def test_onset_levels_regression_and_retry(self):
        error = VolumeReading("error", reason="read_timeout")
        actions, report = self.compare([HIDDEN, EMPTY, 5, 5, 4.9, 5.05, 33, error, 38, 40])
        self.assertTrue(report["success"])
        self.assertEqual(report["measured_ml"], 38.)
        self.assertEqual([a[1] for a in actions if a[0] == "tilt"], [20, 21, 23, 24, 25, 22])
        self.assertEqual([a[1] for a in actions if a[0] == "wait" and a[1] < 2],
                         [.5, .5, .8, .8, .8, .4])

    def test_unrelated_unreadable_never_becomes_empty(self):
        actions, report = self.compare([VolumeReading("unreadable", reason="blur")] * 3)
        self.assertEqual(report["attempts"], 0)
        self.assertEqual(actions, [("read",), ("wait", .5), ("read",), ("wait", .5), ("read",)])

    def test_site_defaults_and_explicit_local_budget(self):
        policy = self.shared()
        self.assertEqual(policy.config.max_attempts, 100)
        self.assertEqual(policy.onset_searcher.config.max_attempts, 100)
        self.assertEqual(policy.config.max_angle_deg, 55.)
        self.assertTrue(policy.config.retry_read_errors)
        self.assertTrue(policy.config.tolerate_pulse_regression)
        local = self.shared(max_attempts=3, settle_s=4.)
        self.assertEqual(local.config.max_attempts, 3)
        self.assertEqual(local.onset_searcher.config.max_attempts, 3)
        self.assertEqual(local.config.settle_s, 4.)
        self.assertEqual(local.onset_searcher.config.settle_s, 2.)
