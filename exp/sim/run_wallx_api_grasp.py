"""Run the official WALL-X WebSocket policy on a simulated EX001 and a blue bottle."""

import argparse
import base64
import json
import os
from pathlib import Path
import time

import msgpack
import msgpack_numpy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from sim_camera import SensorNoise
from run_wallx_ex001 import CAMERAS, Rollout, local_pose


ENDPOINT = "wss://maas-api.x2robot.com/v1/vla/wallx"
EMBODIMENT = "quanta_x1_pro/gripper-g"
GRIP_OPEN = 1.526
TASK = ("Pick up the bottle containing blue liquid with the LEFT gripper. "
        "Reach around its body, close both fingers and lift it 10 cm clear of the tray. "
        "Keep the right arm still.")


def key_from(path):
    if path is None:
        return os.environ["WALLX_API_KEY"].strip()
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Use a private, regular key file (permissions 0600)")
    return path.read_text().strip()


def neutral_flanges(sim):
    # Both flange origins coincide with the gripper mounts in the EX001 asset.
    # Compute the two absolute zero-joint references independently of episode reset.
    zero = mujoco.MjData(sim.model)
    zero.qpos[:] = sim.data.qpos
    for ids in sim.arm_ids:
        zero.qpos[sim.model.jnt_qposadr[ids]] = 0
    mujoco.mj_forward(sim.model, zero)
    return [local_pose(zero, mount, sim.lift) for mount in sim.mounts]


def observe(sim, neutral, cycle, instruction=TASK):
    observed = sim.observation(cycle, instruction, include_target_position=True)
    state = {}
    for i, arm in enumerate(sim.arms):
        pos, rot = local_pose(sim.data, sim.mounts[i], sim.lift)
        origin, orientation = neutral[i]
        state[arm + "_ee"] = {
            "position": (pos - origin).tolist(),
            "rotation_rpy": (rot * orientation.inv()).as_euler("xyz").tolist(),
            "gripper": float(sim.grip[i] * GRIP_OPEN),
        }
    state.update(lift=[float(sim.data.qpos[sim.lift_pos])],
                 head_pose=sim.data.qpos[sim.head].tolist(), car_pose=[0., 0., 0.])
    image_names = ("front", "left_wrist", "right_wrist")
    images = {name: base64.b64decode(observed["views"][camera])
              for name, camera in zip(image_names, CAMERAS)}
    payload = {"embodiment": EMBODIMENT, "normalization": "provided", "use_agent": True,
               "instruction": observed["instruction"], "return_body": {
                   "car_pose": False, "head_pose": False, "lift": False},
               "observation": {"images": images, "state": state}}
    (sim.output / f"{cycle:03d}-request.json").write_text(json.dumps(
        {**payload, "observation": {"images": list(images), "state": state}}, indent=2))
    return payload


def trajectory(response):
    if response.get("embodiment") != EMBODIMENT:
        raise ValueError("Official API returned a different embodiment")
    arms = {}
    for side in ("left_ee", "right_ee"):
        fields = response["actions"][side]
        xyz, rpy, jaw = (np.asarray(fields[key], dtype=float)
                         for key in ("position", "rotation_rpy", "gripper"))
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != rpy.shape or jaw.shape != (len(xyz),):
            raise ValueError(f"Malformed action chunk for {side}")
        arms[side] = np.column_stack((xyz, rpy, jaw))
        if not np.isfinite(arms[side]).all():
            raise ValueError(f"Non-finite action in {side}")
    if len(arms["left_ee"]) != len(arms["right_ee"]):
        raise ValueError("Left/right trajectory lengths differ")
    count = int(response.get("valid_rows", len(arms["left_ee"])))
    if not 1 <= count <= len(arms["left_ee"]):
        raise ValueError("Invalid action count")
    return arms, count


def sim_row(sim, neutral, left):
    # Convert the API absolute zero-reference pose to the simulator's reset-relative wire.
    pos0, rot0 = neutral[0]
    home, home_rot = sim.home[0]
    row = np.zeros(20)
    row[:3] = pos0 + left[:3] - home
    row[3:6] = (Rotation.from_euler("xyz", left[3:6]) * rot0 * home_rot.inv()).as_euler("xyz")
    row[6] = np.clip(left[6] / GRIP_OPEN, 0, 1)
    # Explicit right-arm hold at the starting flange pose, with its gripper open.
    row[13] = 1.
    row[17] = sim.data.qpos[sim.lift_pos]
    row[18:20] = sim.data.qpos[sim.head]
    return row


def receive(socket):
    message = socket.recv(timeout=120)
    if not isinstance(message, bytes):
        raise ValueError("Expected a binary WALL-X response")
    reply = msgpack.unpackb(message, raw=False, object_hook=msgpack_numpy.decode)
    if "error" in reply:
        error = reply["error"]
        code = error.get("code", "unknown") if isinstance(error, dict) else "unknown"
        raise RuntimeError(f"Official WALL-X API error ({code})")
    return reply


class PolicySession:
    def __init__(self, key):
        self.key = key
        self.socket = None
        self.reconnects = 0
        self.version = "unspecified"

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def predict(self, payload):
        packet = msgpack.packb(payload, use_bin_type=True)
        for attempt in range(5):
            try:
                if self.socket is None:
                    self.socket = connect(ENDPOINT, proxy=None, compression=None,
                                          additional_headers={"Authorization": "Bearer " + self.key},
                                          open_timeout=25, close_timeout=3, max_size=12 * 1024**2)
                    metadata = receive(self.socket)
                    if metadata.get("model", "wall-x") != "wall-x" or int(metadata.get("action_horizon", 32)) != 32:
                        raise RuntimeError("Unexpected policy server handshake")
                    if "model" not in metadata and "action_horizon" not in metadata:
                        raise RuntimeError("Missing policy server capabilities")
                    self.version = str(metadata.get("model_version", "unspecified"))
                self.socket.send(packet)
                return trajectory(receive(self.socket))
            except (ConnectionClosed, TimeoutError, OSError, InvalidStatus) as exc:
                self.close()
                if isinstance(exc, InvalidStatus) and exc.response.status_code not in (502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                # Only retry the outstanding observation. No sim action has been applied yet.
                self.reconnects += 1
                print(f"Retrying unexecuted observation ({type(exc).__name__})", flush=True)
                time.sleep(min(2 ** attempt, 6))


def run(args):
    key = key_from(args.key_file)
    if not key:
        raise ValueError("Empty WALL-X API key")
    args.output.mkdir(parents=True, exist_ok=False)
    sim = Rollout(json.loads(args.geometry.read_text()), args.output, base_standoff=args.standoff, sensor_noise=SensorNoise.from_args(args))
    neutral = neutral_flanges(sim)
    right = sim.model.jnt_qposadr[sim.arm_ids[1]]
    parked = sim.data.qpos[right].copy()
    frames = [sim.data.qpos.copy()]
    result = {"source": "official WALL-X API", "embodiment": EMBODIMENT, "use_agent": True,
              "instruction": args.instruction, "base_standoff_m": args.standoff,
              "passed": False, "queries": 0, "executed_rows": 0, "lifted_m": 0.0}
    policy = PolicySession(key)
    try:
        for cycle in range(args.cycles):
            payload = observe(sim, neutral, cycle, args.instruction)
            arms, count = policy.predict(payload)
            result["queries"] += 1
            np.savez(args.output / f"{cycle:03d}-actions.npz", **arms, valid_rows=count)
            for left in arms["left_ee"][:min(count, args.execute)]:
                status = sim.step(sim_row(sim, neutral, left))
                if "rejected" in status:
                    result["stopped"] = status
                    return result
                if np.max(np.abs(sim.data.qpos[right] - parked)) > 1e-6:
                    raise RuntimeError("Parked right arm drifted in simulation")
                frames.append(sim.data.qpos.copy())
                result["executed_rows"] += 1
                result.update(grasp=status["grasp"], lifted_m=status["lifted_m"])
                if status["grasp"] == "left" and status["lifted_m"] >= .10:
                    result["passed"] = True
                    return result
            print(f"Query {cycle + 1}: {result['executed_rows']} executed, "
                  f"grasp={result['grasp']}, bottle lift={result['lifted_m']:.4f} m", flush=True)
        result["stopped"] = "query budget reached"
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        raise
    finally:
        policy.close()
        result.update(model_version=policy.version, retries=policy.reconnects)
        sim.renderer.close()
        np.save(args.output / "sim-qpos.npy", np.asarray(frames))
        (args.output / "report.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path, help="New directory for this trial")
    parser.add_argument("--key-file", type=Path, help="Otherwise read WALLX_API_KEY")
    parser.add_argument("--standoff", type=float, default=.40)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--execute", type=int, default=8)
    parser.add_argument("--instruction", default=TASK)
    args = parser.parse_args()
    if not (args.cycles > 0 and 1 <= args.execute <= 32 and .25 <= args.standoff <= .7):
        parser.error("invalid cycle count, execution horizon or standoff")
    print(json.dumps(run(args), indent=2))
