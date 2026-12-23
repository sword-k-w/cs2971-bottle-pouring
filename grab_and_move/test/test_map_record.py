"""Paired odometry / map recording tests. Only synthetic feedback and temporary files."""

from contextlib import redirect_stdout
from io import StringIO
import json
from math import cos, pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move.routes import load_route
from grab_and_move.test import live_move
from grab_and_move.tools import record_demo
from grab_and_move.tools.move_log import report
from grab_and_move.tools.record_route import PairedReader


def message(frame, ms, x):
    pose = Obj(position=Obj(x=x, y=2.), orientation=Obj(x=0., y=0., z=sin(.4), w=cos(.4)))
    header = Obj(frame_id=frame, stamp=Obj(sec=123, nanosec=ms*1_000_000))
    return Obj(header=header, pose=Obj(pose=pose) if frame == "odom" else pose)


class MapTests(TestCase):
    def setUp(self):
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.args = ["--server", "offline", "--with-map", "--dir", str(self.directory)]
        self.enterContext(patch.object(record_demo, "MAP_RUNS", self.directory))

    def test_reader_rejects_bad_frames_and_recovers(self):
        chassis = Mock()
        chassis.get_odometry.side_effect = [message("odom", i, 1.) for i in (0,100,200,300,400)]
        frames = [message("map", 10, 3.), message("map", 10, 3.), message("map", 50, 3.),
                  message("odom", 310, 3.), message("map", 420, 4.)]
        chassis.get_pose_stream.side_effect = lambda timeout: (p for p in [frames.pop(0)])
        reader = PairedReader(chassis)
        sample = reader.read(required=True)
        self.assertEqual(sample[3:6], (123000000000, 123010000000, 3.))
        self.assertAlmostEqual(sample[-1], .8)
        self.assertIsNone(reader.read(required=False)[4])
        self.assertIsNone(reader.read(required=False)[4])
        with self.assertRaises(ValueError):
            reader.read(required=True)
        self.assertEqual(reader.read(required=True)[5], 4.)
        self.assertEqual({call[0] for call in chassis.method_calls}, {"get_odometry", "get_pose_stream"})

    def test_five_rounds_no_control_and_separate_statistics(self):
        def trip(n):
            t = 10**15 + n*10**9
            return [
                [0, 0., 0., 0., t, t+10000000, 1., 0., pi-.01],
                [.1, .1, 0., 0., t+100000000, None, None, None, None],
                [.2, .1, 0., .1, t+200000000, t+210000000, 1.01, 0., -pi+.01],
            ]

        with (patch.object(record_demo, "capture_from_server", side_effect=[trip(i) for i in range(10)]) as read,
              patch.object(live_move, "PoseConnection") as connect,
              patch.object(live_move, "move_base") as move):
            record_demo.main([*self.args, "--rounds", "5"])
        connect.assert_not_called()
        move.assert_not_called()
        read.assert_called_with("offline", with_map=True)
        self.assertEqual(read.call_count, 10)
        runs = [json.loads(p.read_text()) for p in sorted(self.directory.glob("*.json"))]
        self.assertEqual([(r["round"], r["route"]) for r in runs],
                         [(i, leg) for i in range(1,6) for leg in ("to_tray_2", "return_home")])
        first = runs[0]
        self.assertEqual(first["samples"][0], [0.,0.,0.,0.,False,False])
        self.assertEqual(first["map_samples"][0][:3], [.01, 1., 0.])
        self.assertEqual(first["stamps"][0], [10**15, 10**15+10000000])
        self.assertIsNone(first["map_samples"][1])
        self.assertEqual(first["samples"][1][1], .1)
        self.assertIn("完整往返 5 轮", self.stdout.getvalue())
        self.assertIn("odom 首尾距离平均 10.00 cm，朝向绝对偏差平均 5.73°", self.stdout.getvalue())
        self.assertIn("map 首尾距离平均 1.00 cm，朝向绝对偏差平均 1.15°", self.stdout.getvalue())
        report(self.directory, manual=True)
        self.assertIn("尚无真机记录", self.stdout.getvalue())

    def test_invalid_modes_cannot_connect(self):
        with patch.object(live_move, "PoseConnection") as connect, patch("sys.stderr"):
            for flags in (["--rounds", "5"], ["--with-map", "to_tray_2"]):
                with self.assertRaises(SystemExit):
                    live_move.main(["--execute-empty", "--server", "offline", *flags])
        connect.assert_not_called()

    def test_three_demo_pairs_can_be_loaded_but_do_not_move(self):
        directory = self.directory / "demos"
        args = ["--server", "offline", "--rounds", "3", "--demo-dir", str(directory)]
        def leg(sign):
            return [[i/10, sign*i/10, 0., 0., 100000000*i, 100000000*i+10000000,
                     1+sign*i/10, 1., 0.] for i in range(11)]
        with (patch.object(record_demo, "capture_from_server", side_effect=[leg(1), leg(-1)]*3) as read,
              patch.object(live_move, "PoseConnection") as connect, patch.object(live_move, "move_base") as move):
            record_demo.main(args)
            with self.assertRaises(SystemExit):
                record_demo.main(args)
        connect.assert_not_called()
        move.assert_not_called()
        self.assertEqual(read.call_count, 6)
        read.assert_called_with("offline", with_map=True)
        self.assertEqual(len(list(directory.glob("*.json"))), 6)
        for n in range(1,4):
            folder = directory / f"round_{n}"
            for name, sign in (("to_tray_2", 1), ("return_home", -1)):
                self.assertAlmostEqual(load_route(name, folder)[-1].x_m, sign)
                data = json.loads((folder / f"{name}.json").read_text())
                self.assertEqual(data["map_samples"][-1][1], 1+sign)
                self.assertTrue((directory / data["source"]).is_file())

    def test_demo_rejects_gaps_and_mixed_round_trip_but_keeps_raw_data(self):
        directory = self.directory / "failed"
        def samples(xs):
            return [[i/10, x, 0., 0., i*100000000, i*100000000+10000000, x, 0., 0.]
                    for i, x in enumerate(xs)]
        missing = samples([0., .1, .2])
        missing[1][5:] = [None]*4
        mixed = samples([0., .1, .2, .3, .2, .1])
        with patch.object(record_demo, "capture_from_server", side_effect=[missing, mixed]):
            record_demo.main(["--rounds", "1", "--demo-dir", str(directory), "--server", "offline"])
        self.assertEqual(len(list(directory.glob("*.json"))), 2)
        self.assertFalse((directory / "round_1").exists())
        self.assertIn("本次通过示教校验 0/2", self.stdout.getvalue())
