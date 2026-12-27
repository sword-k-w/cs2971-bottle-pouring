"""Exercise the five-command launcher with isolated, recording Python stubs."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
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
        shutil.copy2(Path(__file__).resolve().parents[2] / "scripts/live-round-trip", self.script)

    def run_script(self, *args, **env):
        return subprocess.run(
            ["bash", str(self.script), *args], cwd=self.root.parent,
            env={"PATH": os.defpath, **env}, text=True, capture_output=True, timeout=10,
        )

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
        self.assertEqual(pour[pour.index("--volume-url") + 1], "http://volume.local:8444/read")
        self.assertEqual(pour[pour.index("--onset-mode") + 1], "volume")
        for command in commands[1:4]:
            self.assertEqual(command[command.index("--arm") + 1], "right")
        self.assertEqual(pour[pour.index("--direction") + 1], "-1")
        self.assertEqual(commands[0][commands[0].index("--position") + 1], "right_far")
        self.assertEqual(commands[4][commands[4].index("--position") + 1], "right_far")

    def test_invalid_inputs_fail_before_device_access(self):
        for env in ({}, {"POSITION": "unknown"}, {"POSITION": "left_far", "COLOR": "purple"}):
            with self.subTest(env=env):
                self.assertEqual(self.run_script("--execute", **env).returncode, 2)

    def test_execution_stops_on_first_failure(self):
        # Neither interpreter can import project modules or contact a device.
        for relative in (".venv/bin/python", "exp/.venv/bin/python"):
            stub = self.root / relative
            stub.parent.mkdir(parents=True)
            stub.write_text("""#!/bin/sh
if [ "$2" = "-c" ]; then exit 0; fi
echo "$3" >> calls
if [ "$3" = "$FAIL" ]; then exit 9; fi
""")
            stub.chmod(0o755)
        modules = ["grab_and_move.test.live_trip", "grab_and_move.test.live_pivot",
                   "pouring.live_cli", "grab_and_move.test.live_trip", "grab_and_move.test.live_place"]
        calls = self.root / "calls"
        for fail, expected in (("pouring.live_cli", modules[:3]), ("", modules)):
            with self.subTest(fail=fail):
                calls.write_text("")
                result = self.run_script("--execute", POSITION="left_near", OPENAI_MODEL="offline",
                                         OPENAI_API_KEY="offline", FAIL=fail)
                self.assertEqual(result.returncode, 9 if fail else 0, result.stderr)
                self.assertEqual(calls.read_text().splitlines(), expected)
