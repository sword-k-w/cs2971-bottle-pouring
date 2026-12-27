"""用模拟控制台验证真机测试命令，不连接机器人。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from grab_and_move.test import live_move_pose
from grab_and_move.test.test_prepare import ConsoleCase


class LiveMovePoseTests(ConsoleCase):
    def setUp(self):
        super().setUp()
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))

    def run_cli(self, *args):
        return live_move_pose.main(["--server", "offline:8088", *args])

    def test_read_only_even_with_action(self):
        for args in ((), ("prepare",), ("finish",)):
            self.assertEqual(self.run_cli(*args), 0)
        self.assertEqual(self.posts, [])
        for text in ("只读检查", "40.00 cm", "关节位置", "右臂 J1", "左臂 J1"):
            self.assertIn(text, self.output.getvalue())

    def test_cold_start_waits_for_staggered_readings_without_takeover(self):
        def wake(status):
            if self.t < 100.4:
                status["reading_times"].pop("lift")
            if self.t < 100.8:
                status["reading_times"]["mode"] -= 27.
                status["reading_times"]["left_joints"] -= 33.
                status["reading_times"]["right_joints"] -= 33.
            status["arm_poll_paused"] = self.t < 101.

        self.hook = wake
        self.assertEqual(self.run_cli(), 0)
        self.assertGreaterEqual(self.t, 101.)
        self.assertNotIn("暂不可用", self.output.getvalue())
        self.assertIn("关节位置", self.output.getvalue())
        self.assertEqual(self.posts, [])

    def test_stale_lift_times_out_without_takeover(self):
        self.hook = lambda s: s["reading_times"].update(lift=self.t - 3.)
        self.assertEqual(self.run_cli("prepare", "--execute-empty"), 1)
        self.assertIn("lift", self.output.getvalue())
        self.assertLess(self.t, 106.)
        self.assertEqual(self.posts, [])

    def test_read_only_wakes_lift_and_arm_pages(self):
        pages = []

        def delayed(status):
            page = self.http.return_value.request.call_args.args[1]
            pages.append(page)
            if "/api/status?page=lift-head" not in pages[:-1]:
                status["reading_times"]["lift"] -= 581.
            if "/api/status?page=arms" not in pages[:-1]:
                status["reading_times"]["mode"] -= 30.

        self.hook = delayed
        self.assertEqual(self.run_cli(), 0, self.output.getvalue())
        self.assertIn("关节位置", self.output.getvalue())
        self.assertEqual(self.posts, [])

    def test_unavailable_optional_arms_do_not_hide_height(self):
        self.hook = lambda s: s.update(arm_poll_paused=True)
        self.assertEqual(self.run_cli(), 0)
        self.assertIn("40.00 cm", self.output.getvalue())
        self.assertIn("关节读数暂不可用", self.output.getvalue())
        self.assertEqual(self.posts, [])

    def test_prepare_empty(self):
        self.assertEqual(self.run_cli("prepare", "--execute-empty"), 0)
        self.assertEqual(self.jobs[0]["target"], .50)
        self.assertEqual([job["sides"] for job in self.jobs[1:]], [["right"], ["left"]])
        self.assertIn("50.00 cm", self.output.getvalue())
        self.assertEqual(self.posts[-1], "/api/control/release")

    def test_finish_held_without_arm_commands(self):
        self.contact = True
        self.height_m = .50
        self.assertEqual(self.run_cli("finish", "--execute-held", "left"), 0)
        self.assertEqual(self.jobs, [{"target": .40, "speed": .05}])
        self.assertIn("40.00 cm", self.output.getvalue())

    def test_load_mismatch_before_takeover(self):
        self.contact = True
        self.assertEqual(self.run_cli("prepare", "--execute-empty"), 1)
        self.assertEqual(self.run_cli("finish", "--execute-held", "right"), 1)
        self.assertEqual(self.posts, [])

    def test_invalid_flags_do_not_connect(self):
        for args in (("--execute-empty",), ("prepare", "--execute-empty", "--execute-held", "left"),
                     ("finish", "--execute-e")):
            with self.assertRaises(SystemExit) as error:
                self.run_cli(*args)
            self.assertEqual(error.exception.code, 2)
        self.http.assert_not_called()

    def test_interrupt_during_lift(self):
        def interrupt(status):
            if status["job"]:
                raise KeyboardInterrupt
        self.hook = interrupt
        self.assertEqual(self.run_cli("prepare", "--execute-empty"), 130)
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_read_error_after_success_does_not_repeat_motion(self):
        def lose_feedback(status):
            if self.jobs and not self.owned:
                raise TimeoutError
        self.hook = lose_feedback
        self.assertEqual(self.run_cli("finish", "--execute-empty"), 1)
        self.assertIn("任务完成后读取状态失败", self.output.getvalue())
        self.assertEqual(len(self.jobs), 1)
