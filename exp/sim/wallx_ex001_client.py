"""Translate the local Quanta X1 checkpoint's native response to its EX001 wire."""
import json
import sys

import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect


def main():
    request = json.load(sys.stdin)
    semantic = request["state"]
    base, lift, head = (np.asarray(semantic[field], dtype=np.float32)
                        for field in ("velocity_decomposed_odom", "lift", "head_pos"))
    state = {
        "velocity_decomposed": np.r_[lift, head],
        "velocity_decomposed_odom": np.r_[lift, head],
        "lift": base[2:3],
        "head_pos": base[:2],
    }
    for key in ("follow1_pos", "follow2_pos"):
        arm = np.asarray(semantic[key], dtype=np.float32)
        arm[6] *= 1.89
        state[key] = arm
    request["state"] = state

    with connect(sys.argv[1], max_size=None, compression=None, open_timeout=10) as ws:
        metadata = ws.recv(timeout=10)
        if not isinstance(metadata, bytes) or not isinstance(
            msgpack.unpackb(metadata, object_hook=msgpack_numpy.decode), dict
        ):
            raise RuntimeError("unexpected WALL-X handshake")
        ws.send(msgpack.packb(request, default=msgpack_numpy.encode))
        response = ws.recv(timeout=180)
        if not isinstance(response, bytes):
            raise RuntimeError(response)
    response = msgpack.unpackb(response, object_hook=msgpack_numpy.decode)

    # This checkpoint's native field names are swapped; the existing calibrated
    # deployment uses head_pos for planar base velocity and lift for yaw rate.
    arms = [np.asarray(response[key], dtype=np.float32).reshape(-1, 7).copy()
            for key in ("follow1_pos", "follow2_pos")]
    for chunk in arms:
        chunk[:, 6] = np.clip(chunk[:, 6] / 1.89, 0, 1)
    base_xy = np.asarray(response["head_pos"], dtype=np.float32).reshape(-1, 2)
    yaw = np.asarray(response["lift"], dtype=np.float32).reshape(-1, 1)
    lift_and_head = np.asarray(response["velocity_decomposed_odom"], dtype=np.float32).reshape(-1, 3)
    wire = np.column_stack((*arms, base_xy, yaw, lift_and_head))
    print(json.dumps(wire.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
