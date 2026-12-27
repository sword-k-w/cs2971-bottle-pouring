"""Synthetic X1 and loopback WALL-OSS tests. Never use a real token or robot."""

import base64
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from controller.adapters.x1_observation import capture_observation
from controller.models.vla import ARMS, CAMERAS, Prediction, WallOssError, jpeg_bytes
from controller.models.wall_oss import EMBODIMENT, WallOssClient, load_api_key
from controller.wall_oss import main

try:
    import msgpack
    import msgpack_numpy
    import numpy as np
    from PIL import Image
    from websockets.sync.server import serve
except ImportError:
    HAVE_DEPS = False
else:
    HAVE_DEPS = True


def response():
    return {"embodiment": EMBODIMENT, "actions": {
        arm: {"position": [[0.31, 0.0, 0.2], [0.32, 0.0, 0.2]],
              "rotation_rpy": [[0, 0, 0], [0, 0, 0]], "gripper": [0.3, 0.4]}
        for arm in ARMS}}


def jpeg():
    stream = BytesIO()
    Image.new("RGB", (8, 4), "green").save(stream, format="JPEG")
    return stream.getvalue()


def fake_robot():
    # No control methods on the fake.
    def header(frame="camera_frame"):
        return NS(frame_id=frame, stamp=NS(sec=10, nanosec=0))

    def image():
        return Mock(return_value=NS(data=jpeg() + b"\0"*5, header=header()))

    def arm(side):
        pose = NS(position=NS(x=0.3, y=0, z=0.2), orientation=NS(x=0, y=0, z=0, w=1))
        return NS(get_end_pose=Mock(return_value=NS(header=header(side+"_arm_neutral"), pose=pose)))

    def gripper(raw):
        return NS(get_position=Mock(return_value=NS(header=header(), position=raw)))

    return NS(head_camera=NS(get_rgb_image=image()), left_arm_camera=NS(get_raw_image=image()),
              right_arm_camera=NS(get_raw_image=image()), left_arm=arm("left"), right_arm=arm("right"),
              left_gripper=gripper(-0.009), right_gripper=gripper(1.526))


class PredictionTests(unittest.TestCase):
    def test_valid_rows_and_roundtrip(self):
        parsed = Prediction.parse({**response(), "valid_rows": 1}, EMBODIMENT)
        self.assertEqual(parsed.left_arm.positions, ((0.31, 0., 0.2),))
        self.assertEqual(parsed.right_arm.grippers, (0.3,))
        self.assertEqual(Prediction.parse(parsed.as_dict(), EMBODIMENT), parsed)

    def test_reject_invalid_response(self):
        for n in (0, -1, 3, True, 1.5):
            with self.subTest(n=n), self.assertRaises(WallOssError):
                Prediction.parse({**response(), "valid_rows": n}, EMBODIMENT)
        for action in ({"position": [[0, 0, 0]]}, {"gripper": [True, 1]},
                       {"rotation_rpy": [[1, 2, float("nan")], [0, 0, 0]]},
                       {"position": [[1], [2]]},
                       {"position": [[1]*3], "rotation_rpy": [[0]*3], "gripper": [0.2]}):
            bad = response()
            bad["actions"]["left_ee"].update(action)
            with self.subTest(action=action), self.assertRaises(WallOssError):
                Prediction.parse(bad, EMBODIMENT)
        bad = response()
        bad["actions"]["lift"] = [0.1]
        with self.assertRaises(WallOssError):
            Prediction.parse(bad, EMBODIMENT)

    def test_credentials(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            path = Path(temp)/"test-key"
            with patch("controller.models.wall_oss.KEY_FILE", path):
                with self.assertRaises(ValueError):
                    WallOssClient.from_env()
                path.write_text("test-file\n", encoding="utf-8")
                self.assertEqual(load_api_key(), "test-file")
                os.environ["WALL_OSS_API_KEY"] = "test-environment"
                self.assertEqual(load_api_key(), "test-environment")
        with self.assertRaises(ValueError):
            WallOssClient("dummy", endpoint="ws://example.com")


@unittest.skipUnless(HAVE_DEPS, "Install controller/models/requirements-wall-oss.txt")
class WallOssTests(unittest.TestCase):
    def test_padded_jpeg(self):
        data = jpeg()
        self.assertEqual(jpeg_bytes(data+b"\0"*5), data)
        self.assertEqual(jpeg_bytes("data:image/jpeg;base64," + base64.b64encode(data).decode()), data)
        for bad in (data[:-2], b"\xff\xd8invalid\xff\xd9", data+b"extra", "not-base64"):
            with self.assertRaises(WallOssError):
                jpeg_bytes(bad)

    def test_capture(self):
        robot = fake_robot()
        obs = capture_observation(robot)
        self.assertEqual(len(obs["timestamps_s"]), 7)
        self.assertEqual(set(obs["images"]), set(CAMERAS))
        self.assertEqual(jpeg_bytes(obs["images"]["front"]), jpeg())
        self.assertEqual(obs["state"]["left_ee"]["rotation_rpy"], [0, 0, 0])
        self.assertEqual(obs["state"]["left_ee"]["gripper"], -0.009)
        robot.left_arm.get_end_pose.return_value.header.frame_id = "wrong"
        with self.assertRaisesRegex(WallOssError, "frame"):
            capture_observation(robot)

    def test_skew_retries_complete_round_but_rpc_failure_does_not(self):
        robot = fake_robot()
        get = robot.right_gripper.get_position
        ok = get.return_value
        delayed = deepcopy(ok)
        delayed.header.stamp.sec += 1
        get.side_effect = [delayed, ok, delayed, OSError("offline")]
        capture_observation(robot)
        self.assertEqual(robot.head_camera.get_rgb_image.call_count, 2)
        with self.assertRaisesRegex(WallOssError, "spans"):
            capture_observation(robot, attempts=1)
        with self.assertRaises(OSError):
            capture_observation(robot)
        self.assertEqual(get.call_count, 4)

    def test_bad_input_never_connects(self):
        client = WallOssClient("dummy")
        obs = capture_observation(fake_robot())
        with patch.object(client, "_request") as send:
            for key, value in (("gripper", 4.5), ("position", [1, 2, float("inf")])):
                bad = deepcopy(obs)
                bad["state"]["left_ee"][key] = value
                with self.assertRaises(WallOssError):
                    client.predict(bad, "hold")
            with self.assertRaises(WallOssError):
                client.predict(obs, " ")
            del obs["images"]["front"]
            with self.assertRaises(WallOssError):
                client.predict(obs, "hold")
            send.assert_not_called()

    def test_loopback(self):
        received = []

        def handler(ws):
            ws.send(msgpack.packb({"action_horizon": 2, "valid_rows": 1}))
            received.append((ws.request.headers, msgpack.unpackb(ws.recv(timeout=3), raw=False)))
            reply = response()
            block = reply["actions"]["left_ee"]
            block["position"] = np.array(block["position"], dtype=np.float32)
            ws.send(msgpack.packb(reply, default=msgpack_numpy.encode))

        obs = capture_observation(fake_robot())
        with serve(handler, "127.0.0.1", 0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.socket.getsockname()[1]
            client = WallOssClient("dummy", endpoint=f"ws://127.0.0.1:{port}", timeout_s=5)
            result = client.predict(obs, "hold")
        thread.join(timeout=3)
        self.assertEqual(result.valid_rows, 1)
        self.assertAlmostEqual(result.left_arm.positions[0][0], 0.31)
        (headers, request), = received
        self.assertEqual(headers["Authorization"], "Bearer dummy")
        self.assertEqual(headers["model-version"], "wall-oss-1.0")
        self.assertEqual(request["return_body"], dict.fromkeys(("car_pose", "head_pose", "lift"), False))
        self.assertEqual(request["normalization"], "provided")
        self.assertEqual(request["instruction"], "hold")
        wire = request["observation"]
        self.assertEqual(set(wire), {"images", "state"})
        self.assertEqual(wire["images"]["front"], jpeg())
        self.assertEqual([wire["state"][k]["gripper"] for k in ARMS], [0., 1.52])
        self.assertEqual(obs["state"]["right_ee"]["gripper"], 1.526)

    def test_pouring_compatibility(self):
        from pouring import WallOssApiClient, X2WallOssRuntime

        observation = X2WallOssRuntime(fake_robot(), "left").observe()
        with patch.object(WallOssClient, "_request", return_value={**response(), "valid_rows": 1}):
            old_client = WallOssApiClient("dummy")
            saved = old_client.predict({**observation, "instruction": "hold"})
        self.assertEqual(saved["actions"]["left_ee"]["position"], [[0.31, 0.0, 0.2]])

    def test_transport_errors(self):
        client = WallOssClient("dummy-secret")
        hello = msgpack.packb({"action_horizon": 32})
        error = msgpack.packb({"error": {"code": "401", "message": "dummy-secret"}})
        unsafe = msgpack.packb({b"nd": True, b"kind": b"O", b"data": b"x"})
        for frames in ([error], [msgpack.packb({"unexpected": 1})], [hello, error], [hello, "text"], [hello, unsafe], [TimeoutError()]):
            with patch("websockets.sync.client.connect") as connect:
                socket = connect.return_value.__enter__.return_value
                socket.recv.side_effect = frames
                with self.assertRaises(WallOssError) as caught:
                    client.predict(capture_observation(fake_robot()), "hold")
                self.assertNotIn("dummy-secret", str(caught.exception))
                self.assertEqual(socket.send.call_count, len(frames)-1)
                connect.assert_called_once()

    def test_capture_infer_preview_are_separate(self):
        robot = fake_robot()
        obs = capture_observation(robot)
        out = StringIO()
        with TemporaryDirectory() as tmp, redirect_stdout(out), redirect_stderr(out), \
                patch.dict(os.environ, WALL_OSS_API_KEY="test-only"), \
                patch("controller.wall_oss.capture_from_server", return_value=obs) as capture, \
                patch.object(WallOssClient, "_request", return_value=response()) as request:
            snap, log = str(Path(tmp)/"obs.json"), str(Path(tmp)/"result.json")
            self.assertEqual(main(["capture", "--server", "fake", "--output", snap]), 0)
            request.assert_not_called()
            args = ["infer", "--input", snap, "--instruction", "hold", "--output", log]
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 1)
            self.assertEqual(main(["preview", "--input", log]), 0)
            capture.assert_called_once()
            request.assert_called_once()
            saved = Path(log).read_text(encoding="utf-8")
            self.assertEqual(json.loads(saved)["executed_rows"], 0)
            self.assertNotIn("images", saved)
            self.assertNotIn("test-only", saved + out.getvalue())
            self.assertIn("2 valid rows, 0 executed", out.getvalue())
