"""Live pose CLI, using a simulated HTTP console only."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from grab_and_move.test import live_prepare
from grab_and_move.test.test_prepare import ConsoleCase


class LivePrepareTests(ConsoleCase):
    def setUp(self):
        super().setUp()
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))

    def run_cli(self, *args):
        return live_prepare.main(["--server", "offline:50051", *args])

    def test_read_only(self):
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.posts, [])
        self.assertIn("只读检查", self.output.getvalue())

    def test_existing_cli_uses_only_console(self):
        with patch.object(live_prepare, "prepare_pour_pose", wraps=live_prepare.prepare_pour_pose) as action:
            self.assertEqual(self.run_cli("--execute-held", "left"), 0, self.output.getvalue())
        action.assert_called_once()
        self.assertTrue(action.call_args.kwargs["wait_for_success"])
        self.assertEqual(self.job["state"], "succeeded")
        self.assertTrue(all(call.args == ("offline", 8088) for call in self.http.call_args_list))
        self.assertEqual([j["side"] for j in self.jobs], ["left", "right"])
        self.assertIn("持物标志未知", self.output.getvalue())
        self.assertIn("双臂控制台任务进度均已达到 100%", self.output.getvalue())

    def test_empty_success(self):
        self.assertEqual(self.run_cli("--execute-empty"), 0)
        self.assertEqual(len(self.jobs), 2)

    def test_empty_with_contact(self):
        self.contact = True
        self.assertEqual(self.run_cli("--execute-empty"), 1)
        self.assertEqual(self.posts, [])

    def test_wrong_side(self):
        self.assertEqual(self.run_cli("--execute-held", "right"), 1)
        self.assertEqual(self.posts, [])

    def test_interrupt_stops_and_releases(self):
        def interrupt(status):
            if status["job"]:
                raise KeyboardInterrupt
        self.hook = interrupt
        self.assertEqual(self.run_cli("--execute-held", "left"), 130)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])
        self.assertEqual(len(self.jobs), 1)

    def test_flags_exclusive(self):
        with self.assertRaises(SystemExit):
            self.run_cli("--execute-held", "left", "--execute-empty")
        self.http.assert_not_called()
