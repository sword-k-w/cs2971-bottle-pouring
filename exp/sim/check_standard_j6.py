"""Run the known +0.010 rad left-wrist check in the EX001 MuJoCo model only."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as Xml

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from check_ex001_grasp import build_model


def run(geometry):
    # Empty-space actuator check, not identification of the hardware controller.
    xml = build_model(geometry, [-1.5, 0, 0], "BlueBottle", xml_only=True)
    options = Xml.SubElement(xml, "option", timestep=".002", gravity="0 0 0", integrator="implicitfast")
    Xml.SubElement(options, "flag", contact="disable")
    actuators = Xml.SubElement(xml, "actuator")
    joints = [el.get("name") for el in xml.find("worldbody").iter("joint")]
    for name in joints:
        # General actuator supports the same PD law on older MuJoCo schemas.
        Xml.SubElement(actuators, "general", name=name + "_position", joint=name,
                       gaintype="fixed", gainprm="100", biastype="affine", biasprm="0 -100 -15")
    model = mujoco.MjModel.from_xml_string(Xml.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    arm = [model.joint(f"left_arm_joint{i}").id for i in range(1, 7)]
    wrist = model.body("left_arm_gripper_base_link").id
    lift = model.joint("lift_joint").id
    lift_addr = model.jnt_qposadr[lift]
    data.qpos[lift_addr] = np.clip(.5, *model.jnt_range[lift])
    for name in joints:
        jid = model.joint(name).id
        addr = model.jnt_qposadr[jid]
        data.qpos[addr] = np.clip(data.qpos[addr], *model.jnt_range[jid])
        data.ctrl[model.actuator(name + "_position").id] = data.qpos[addr]
    mujoco.mj_forward(model, data)
    addresses = model.jnt_qposadr[arm]
    axis = model.actuator("left_arm_joint6_position").id
    initial = float(data.ctrl[axis])
    delta, rate, position_tolerance_rad = .010, np.deg2rad(.2), .001
    if not model.jnt_range[arm[-1], 0] <= initial + delta <= model.jnt_range[arm[-1], 1]:
        raise ValueError("J6 target is outside the simulated joint range")

    def observe():
        return {"time_s": float(data.time), "command_j6_rad": float(data.ctrl[axis]),
                "joint_rad": data.qpos[addresses].tolist(), "wrist_xyz_m": data.xpos[wrist].tolist(),
                "wrist_quat_wxyz": data.xquat[wrist].tolist()}

    start = observe()
    samples = []
    duration = delta / rate
    steps = int(np.ceil((duration + 1.5) / model.opt.timestep))
    for i in range(steps):
        data.ctrl[axis] = initial + min(delta, rate * (i + 1) * model.opt.timestep)
        mujoco.mj_step(model, data)
        if data.ncon:
            raise RuntimeError("Unexpected contact during empty-space standard action")
        if i % 10 == 0 or i == steps - 1:
            # Recompute body transforms at the same state as the sampled joints.
            mujoco.mj_forward(model, data)
            samples.append(observe())

    end = samples[-1]
    measured = end["joint_rad"][-1] - start["joint_rad"][-1]
    final_error = measured - delta
    observed_joints = np.array([s["joint_rad"] for s in samples])
    other_motion = float(np.max(np.abs(observed_joints[:, :5] - start["joint_rad"][:5])))
    q0, q1 = [Rotation.from_quat(np.roll(s["wrist_quat_wxyz"], -1)) for s in (start, end)]
    return {"mode": "ex001_mujoco_standard_action", "hardware_connected": False,
            "plant": "simplified MuJoCo position servos; gravity and contact disabled", "requested_delta_rad": delta,
            "command_rate_deg_s": .2, "tolerance_rad": position_tolerance_rad, "start": start,
            "measured_j6_delta_rad": measured, "final_j6_error_rad": final_error,
            "peak_other_left_joint_delta_rad": other_motion,
            "wrist_displacement_mm": float(np.linalg.norm(np.subtract(end["wrist_xyz_m"], start["wrist_xyz_m"])) * 1000),
            "wrist_rotation_deg": float(np.degrees((q1 * q0.inv()).magnitude())),
            "passed": bool(abs(final_error) <= position_tolerance_rad and other_motion <= position_tolerance_rad),
            "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="Existing EX001 geometry JSON")
    parser.add_argument("--output", type=Path, help="Write a new trace JSON")
    args = parser.parse_args()
    report = run(json.loads(args.geometry.read_text()))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
