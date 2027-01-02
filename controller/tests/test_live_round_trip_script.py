"""Exercise the five-command launcher with isolated, recording Python stubs."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


@skipUnless(shutil.which("bash"), "live-round-trip requires Bash")
class LiveRoundTripScriptTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="trip with spaces ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "scripts/live-round-trip"
        self.script.parent.mkdir()
        repo = Path(__file__).resolve().parents[2]
        shutil.copy2(repo / "scripts/live-round-trip", self.script)
        (self.root / "pouring").mkdir()
        shutil.copy2(repo / "pouring/round_trip.args", self.root / "pouring")

    def run_script(self, *args, **env):
        return subprocess.run(
            ["bash", str(self.script), *args], cwd=self.root.parent,
            env={"PATH": os.defpath, **env}, text=True, capture_output=True, timeout=10, check=False,
        )

    def run_controller(self, *args, stdin=None, **env):
        # execve replaces the CLI process. Point it at the isolated script before
        # parsing arguments, including in tests that intentionally pass --execute.
        return subprocess.run(
            [sys.executable, "-B", "-c",
             ("import sys; from pathlib import Path; import controller.run as cli; "
              "cli._SERIAL_SCRIPT = Path(sys.argv.pop(1)); sys.exit(cli.main())"),
             str(self.script), "--mode", "serial", "--color", "green", *args],
            cwd=Path(__file__).resolve().parents[2], env={"PATH": os.defpath, **env}, input=stdin,
            text=True, capture_output=True, timeout=10, check=False,
        )

    def test_serial_matches_all_five_commands_for_every_slot(self):
        url = "http://volume.local:8444/read?camera=1&sample=2"
        for position, target in (("left_near", "5"), ("left_far", "32.5"),
                                 ("right_near", "40"), ("right_far", "50")):
            with self.subTest(position=position):
                direct = self.run_script(POSITION=position, COLOR="green", TARGET_ML=target,
                                         ROBOT_IP="robot.local", VOLUME_URL=url)
                serial = self.run_controller("--position", position, "--target-ml", target,
                                             "--robot-ip", "robot.local", "--volume-url", url,
                                             POSITION="wrong", COLOR="red", TARGET_ML="11",
                                             ROBOT_IP="wrong", VOLUME_URL="wrong")
                self.assertEqual(direct.returncode, 0, direct.stderr)
                self.assertEqual(serial.returncode, 0, serial.stderr)
                self.assertEqual(serial.stdout, direct.stdout)
                self.assertIn(f"--target-ml {target} ", serial.stdout)
                self.assertIn("--direction -1 " if position.startswith("right") else "--direction 1 ",
                              serial.stdout)

    def test_serial_rejects_ambiguous_or_incompatible_requests(self):
        for args in ((), ("--position", "unknown"), ("--position", "right_near", "--target-ml", "51"),
                     ("--position", "left_far", "--config", "ignored.json"),
                     ("--position", "left_far", "--readings", "40"),
                     ("--position", "left_far", "--exec"),
                     ("--position", "left_far", "--mode", "live", "--execute"),
                     ("--mode", "mock", "--execute")):
            with self.subTest(args=args):
                result = self.run_controller("--target-ml", "40", *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("[1/5", result.stdout)

    def test_preview_needs_no_venv_and_propagates_overrides(self):
        result = self.run_script(POSITION="right_far", COLOR="green", ROBOT_IP="robot.local",
                                 VOLUME_URL="http://volume.local:8444/read")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [shlex.split(line) for line in result.stdout.splitlines() if " -m " in line]
        self.assertEqual(len(commands), 5)
        self.assertEqual([cmd[cmd.index("--server") + 1] for cmd in commands],
                         ["robot.local:" + port for port in ("50051", "8088", "50051", "50051", "8088")])
        for cmd in (commands[0], commands[2], commands[4]):
            self.assertEqual(cmd[cmd.index("--color") + 1], "green")
        pour = commands[2]
        self.assertNotIn("--approach-output", result.stdout)
        self.assertNotIn("--spill-approach", result.stdout)
        self.assertEqual(pour[0], str(self.root.resolve() / "exp/.venv/bin/python"))
        self.assertEqual(pour[pour.index("--target-ml") + 1], "40")
        self.assertEqual(pour[pour.index("--volume-url") + 1], "http://volume.local:8444/read")
        self.assertEqual(pour[pour.index("--onset-mode") + 1], "volume")
        for command in commands[1:4]:
            self.assertEqual(command[command.index("--arm") + 1], "right")
        self.assertEqual(pour[pour.index("--direction") + 1], "-1")
        self.assertEqual(commands[0][commands[0].index("--position") + 1], "right_far")
        self.assertEqual(commands[4][commands[4].index("--position") + 1], "right_far")

    def test_spill_handoff_requires_explicit_opt_in(self):
        args = ("--position", "right_far", "--target-ml", "40", "--detect-spill")
        preview = self.run_controller(*args)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        commands = [shlex.split(line) for line in preview.stdout.splitlines() if " -m " in line]
        pivot, pour = commands[1:3]
        self.assertEqual(pivot[pivot.index("--approach-output") + 1], pour[pour.index("--spill-approach") + 1])
        self.assertEqual(pivot[0], pour[0])
        for manual in ("--manual-volume", "--manual-pour"):
            self.assertEqual(self.run_controller(*args, manual).returncode, 2)
            self.assertEqual(self.run_script("--detect-spill", manual, POSITION="right_far").returncode, 2)

    def test_invalid_inputs_fail_before_device_access(self):
        for env in ({}, {"POSITION": "unknown"}, {"POSITION": "left_far", "COLOR": "purple"}):
            with self.subTest(env=env):
                self.assertEqual(self.run_script("--execute", **env).returncode, 2)
        for target in ("", "4.99", "50.01", "nan", "40 --execute"):
            with self.subTest(target=target):
                self.assertEqual(self.run_script(POSITION="left_far", TARGET_ML=target).returncode, 2)

    def test_operator_volume_only_changes_third_step(self):
        args = ("--position", "right_far", "--target-ml", "32.5")
        preview = self.run_controller(*args, "--manual-volume", VOLUME_URL="http://phone/read")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        commands = [shlex.split(line) for line in preview.stdout.splitlines() if " -m " in line]
        self.assertEqual(len(commands), 5)
        self.assertIn("pouring.live_cli", commands[2])
        self.assertIn("--manual-volume", commands[2])
        self.assertNotIn("--spill-approach", preview.stdout)
        self.assertNotIn("--approach-output", preview.stdout)
        self.assertEqual(commands[2][commands[2].index("--onset-mode") + 1], "volume")
        self.assertNotIn("volume-url", preview.stdout)
        self.assertNotIn("phone", preview.stdout)
        self.assertNotIn("DONE", preview.stdout)
        self.assertEqual(self.run_controller(*args, "--manual-volume", "--manual-pour").returncode, 2)
        self.assertEqual(self.run_script("--manual-volume", "--manual-pour", POSITION="right_far").returncode, 2)

    def test_manual_preview_and_console_handoff_never_need_pour_environment(self):
        (self.root / "pouring/round_trip.args").unlink()
        args = ("--manual-pour", "--position", "right_far", "--target-ml", "40")
        preview = self.run_controller(*args, LC_ALL="en_US.UTF-8")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("持瓶侧 right，无液量读数", preview.stdout)
        self.assertIn("DONE", preview.stdout)
        self.assertNotIn("volume-url", preview.stdout)
        self.assertNotIn("pouring.live_cli", preview.stdout)
        self.assertIn("return --server 192.168.31.126:50051 --arm right", preview.stdout)
        stub = self.root / ".venv/bin/python"
        stub.parent.mkdir(parents=True)
        stub.write_text('#!/bin/sh\nif [ "$2" != "-c" ]; then echo "$3" >> calls; fi\n')
        stub.chmod(0o755)
        calls = self.root / "calls"
        trip = "grab_and_move.test.live_trip"
        steps = [trip, "grab_and_move.test.live_pivot", trip, "grab_and_move.test.live_place"]
        for answer in ("DONE", "ABORT", "not-done", ""):
            with self.subTest(answer=answer):
                calls.write_text("")
                result = self.run_controller(*args, "--execute", stdin=answer+"\n" if answer else "",
                                             OPENAI_MODEL="offline", OPENAI_API_KEY="offline")
                self.assertEqual(result.returncode, 0 if answer == "DONE" else 1, result.stderr)
                self.assertEqual(calls.read_text().splitlines(), steps if answer == "DONE" else steps[:2])

    def run_automatic(self, *args, serial=True, **codes):
        # Both interpreters are isolated stubs. Only the third command can report a volume outcome.
        for relative in (".venv/bin/python", "exp/.venv/bin/python"):
            stub = self.root / relative
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.write_text("""#!/bin/sh
if [ "$2" = "-c" ]; then exit 0; fi
case "$3" in
    grab_and_move.test.live_trip) echo "$4" >> calls
        if [ "$4" = return ]; then exit "${RETURN_CODE:-0}"; fi
        exit "${OUTBOUND_CODE:-0}" ;;
    grab_and_move.test.live_pivot) echo pivot >> calls; exit "${PIVOT_CODE:-0}" ;;
    pouring.live_cli) echo pour >> calls; exit "${POUR_CODE:-0}" ;;
    grab_and_move.test.live_place) echo place >> calls; exit "${PLACE_CODE:-0}" ;;
    *) exit 99 ;;
esac
""")
            stub.chmod(0o755)
        calls = self.root / "calls"
        calls.write_text("")
        env = dict(OPENAI_MODEL="offline", OPENAI_API_KEY="offline", LC_ALL="en_US.UTF-8", **codes)
        if serial:
            result = self.run_controller("--execute", "--position", "left_near", "--target-ml", "40",
                                         *args, **env)
        else:
            result = self.run_script("--execute", *args, POSITION="left_near", **env)
        return result, calls.read_text().splitlines()

    def test_automatic_pour_handoff_preserves_volume_outcome(self):
        for serial in (False, True):
            for args in ((), ("--manual-volume",)):
                for code in (0, 3):
                    with self.subTest(serial=serial, args=args, code=code):
                        result, calls = self.run_automatic(*args, serial=serial, POUR_CODE=str(code))
                        self.assertEqual(calls, ["outbound", "pivot", "pour", "return", "place"])
                        self.assertEqual(result.returncode, code, result.stderr)
                        self.assertNotIn("执行失败", result.stderr)
                        self.assertEqual("液量未达标" in result.stderr, code == 3)
                        self.assertEqual("已完成返程和放瓶" in result.stderr, code == 3)

    def test_execution_stops_on_first_failure(self):
        for serial in (False, True):
            for code in (1, 2, 9, 130):
                with self.subTest(serial=serial, code=code):
                    result, calls = self.run_automatic(serial=serial, POUR_CODE=str(code))
                    self.assertEqual(result.returncode, code)
                    self.assertEqual(calls, ["outbound", "pivot", "pour"])
                    self.assertIn(f"[3/5 定量倾倒 40 mL] 执行失败，退出码 {code}。", result.stderr)

    def test_only_pour_can_continue_on_three_and_later_failures_take_priority(self):
        steps = ["outbound", "pivot", "pour", "return", "place"]
        for step, code in (("outbound", 3), ("pivot", 3), ("return", 3), ("place", 3),
                           ("return", 1), ("place", 2)):
            with self.subTest(step=step, code=code):
                result, calls = self.run_automatic(POUR_CODE="3", **{f"{step.upper()}_CODE": str(code)})
                self.assertEqual(calls, steps[:steps.index(step) + 1])
                self.assertEqual(result.returncode, code)
                self.assertIn(f"执行失败，退出码 {code}。", result.stderr)
                self.assertNotIn("已完成返程和放瓶", result.stderr)
