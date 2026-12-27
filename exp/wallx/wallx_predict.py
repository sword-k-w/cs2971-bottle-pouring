"""Predict one WALL-X action chunk from live EX001 cameras. Does not publish robot commands."""

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
import time


CPU = "root@100.82.2.72"
PROJECT = "/inspire/hdd2/project/multimodal-discrete-diffusion/public/steerwam/project/pouring"
ENDPOINT = "wss://maas-api.x2robot.com/v1/vla/wallx"
EMBODIMENT = "quanta_x1_pro/gripper-g"
TASK = ("Grasp and hold the transparent bottle containing yellow liquid in the white tray. "
        "Either arm or both arms may move. Keep the base, head and lift stationary. Do not pour.")


def observe(server, instruction):
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import grpc
    import numpy as np
    from scipy.spatial.transform import Rotation

    from common import connect_robot, decode_image

    robot = connect_robot(server)
    cameras = {"front": robot.head_camera.get_rgb_image,
               "left_wrist": robot.left_arm_camera.get_raw_image,
               "right_wrist": robot.right_arm_camera.get_raw_image}
    readers = {**cameras, "lift": robot.lift.get_lift_position, "head": robot.head.get_pose}
    for side in ("left", "right"):
        readers[side] = getattr(robot, side + "_arm").get_end_pose
        readers[side + "_jaw"] = getattr(robot, side + "_gripper").get_position

    def read(method):
        for attempt in range(4):
            try:
                return method(timeout=1)
            except grpc.RpcError as error:
                if attempt == 3 or error.code() != grpc.StatusCode.UNAVAILABLE:
                    raise
                time.sleep(0.1)

    with ThreadPoolExecutor(max_workers=len(readers)) as pool:
        for _ in range(5):
            messages = dict(zip(readers, pool.map(read, readers.values())))
            stamps = [messages[name].header.stamp for name in cameras]
            times = [s.sec + s.nanosec * 1e-9 for s in stamps]
            if max(times) - min(times) < 0.1:
                break
        else:
            raise RuntimeError("Could not obtain three RGB views within 100 ms")

    images = {}
    for name in cameras:
        frame = decode_image(messages[name])
        if frame is None:
            raise ValueError(f"Missing camera image: {name}")
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise ValueError(f"JPEG encoding failed: {name}")
        images[name] = jpeg.tobytes()

    head = messages["head"]
    state = {"lift": [messages["lift"].position], "head_pose": [head.yaw, head.pitch]}
    for side in ("left", "right"):
        msg = messages[side]
        if msg.header.frame_id != side + "_arm_neutral":
            raise ValueError(f"Unexpected {side} end-effector frame: {msg.header.frame_id}")
        pos, rot = msg.pose.position, msg.pose.orientation
        jaw = messages[side + "_jaw"].position
        if not np.isfinite(jaw):
            raise ValueError(f"Missing {side} gripper position")
        state[side + "_ee"] = {
            "position": [pos.x, pos.y, pos.z],
            "rotation_rpy": Rotation.from_quat([rot.x, rot.y, rot.z, rot.w]).as_euler("xyz").tolist(),
            "gripper": float(np.clip(jaw, 0, 1.526)),
        }
    # Validate numeric fields and keep the caller's observation separate from the prediction.
    json.dumps(state, allow_nan=False)
    return {"embodiment": EMBODIMENT, "normalization": "provided", "instruction": instruction,
            "return_body": {"car_pose": False, "head_pose": False, "lift": False},
            "observation": {"images": images, "state": state}}


def predict_on_cpu(packet):
    root = Path(PROJECT).resolve(strict=True)
    if Path.cwd() != root:
        raise RuntimeError("Unexpected remote working directory")
    for setting, folder in (("TMPDIR", "runtime/tmp"), ("XDG_CACHE_HOME", "runtime/cache")):
        path = (root / folder).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_dir():
            raise RuntimeError("Cache or temporary directory outside project")
        os.environ[setting] = str(path)
    import msgpack
    import msgpack_numpy
    import numpy as np
    from websockets.sync.client import connect

    fd = os.open(root / ".wallx-api-key", os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as keyfile:
        mode = os.fstat(keyfile.fileno()).st_mode
        if not stat.S_ISREG(mode) or mode & 0o077:
            raise PermissionError("Expected a private regular WALL-X key file")
        key = keyfile.read().strip()
    if not key:
        raise ValueError("Empty WALL-X key file")

    def receive(socket):
        response = msgpack.unpackb(socket.recv(timeout=120), raw=False, object_hook=msgpack_numpy.decode)
        if not isinstance(response, dict) or "error" in response:
            raise RuntimeError("WALL-X returned an error response")
        return response

    with connect(ENDPOINT, proxy=None, compression=None, open_timeout=20, close_timeout=3,
                 max_size=12 * 1024**2, additional_headers={"Authorization": "Bearer " + key}) as socket:
        metadata = receive(socket)
        if "model" not in metadata and "action_horizon" not in metadata:
            raise ValueError("Missing WALL-X handshake")
        socket.send(packet)
        result = receive(socket)
    if result.get("embodiment") != EMBODIMENT:
        raise ValueError("Unexpected response embodiment")
    actions = {}
    for side in ("left_ee", "right_ee"):
        fields = result["actions"][side]
        pos, rot, jaw = (np.asarray(fields[k], dtype=float) for k in ("position", "rotation_rpy", "gripper"))
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape != rot.shape or jaw.shape != (len(pos),):
            raise ValueError(f"Invalid action dimensions for {side}")
        actions[side] = {"position": pos.tolist(), "rotation_rpy": rot.tolist(), "gripper": jaw.tolist()}
    total = len(actions["left_ee"]["position"])
    valid = int(result.get("valid_rows", total))
    if len(actions["right_ee"]["position"]) != total or not 1 <= valid <= total:
        raise ValueError("Invalid action count")
    return {"embodiment": EMBODIMENT, "valid_rows": valid, "actions": actions, "executed_rows": 0}


def main():
    import msgpack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="192.168.31.124:50051")
    parser.add_argument("--instruction", default=TASK)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    payload = observe(args.server, args.instruction)

    # The worker runs on the project CPU. Its stdin is the observation, never the key.
    source = base64.b64encode(Path(__file__).read_bytes()).decode("ascii")
    run_worker = f"import base64; exec(compile(base64.b64decode('{source}'), '<wallx-worker>', 'exec'))"
    command = (f"cd -- {shlex.quote(PROJECT)} && "
               f"exec ./x2real/vla-bottle-uAsy61/infer/bin/python -B -c {shlex.quote(run_worker)} --cpu-worker")
    response = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", CPU, command],
        input=msgpack.packb(payload, use_bin_type=True), stdout=subprocess.PIPE, check=True, timeout=180)
    result = json.loads(response.stdout)
    args.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="wallx-predict-", dir=args.output_root))
    path = directory / "official-actions.json"
    path.write_text(json.dumps({**result, "instruction": args.instruction,
                                "initial_state": payload["observation"]["state"]}, indent=2, allow_nan=False))
    print(f"{result['valid_rows']} valid rows, 0 executed\n{path.resolve()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--cpu-worker"]:
        try:
            print(json.dumps(predict_on_cpu(sys.stdin.buffer.read()), allow_nan=False))
        except Exception as error:
            # The remote process has the bearer token. Never dump HTTP request headers.
            print(f"WALL-X inference failed ({type(error).__name__})", file=sys.stderr)
            sys.exit(1)
    else:
        main()
