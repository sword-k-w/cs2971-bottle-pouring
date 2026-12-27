"""Compare the Dec 8 torso proxy and current self-check on saved frames only.

No SDK, controller or output suitable for execution. Distances describe models.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from grasp.x1_real_kinematics import arm_chain_tfs
from safety.self_collision import REQUIRED, clearance


def legacy_gap(side, q, lift):
    # Reconstructed from the Dec 8 check_arm_safety bytecode. Diagnostic only.
    tf = arm_chain_tfs(side, q, lift)
    elbow, joint4, wrist = (tf[k][:3, 3] for k in ("link3", "link4", "link5"))
    def gap(p, radius):
        x, y = p[:2]
        return float(np.hypot(max(0., -.220-x, x-.195), max(0., abs(y)-.185))-radius)
    return min(gap(elbow, .055), gap((elbow+joint4)/2, .048), gap(wrist, .045))


def compare(body, goals, step):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid interpolation step")
    lift = body["lift_m"]
    report = {"scope": "Offline model comparison only. No physical clearance inferred.",
              "required_mm": REQUIRED*1000, "step_rad": step, "at_rest": {}, "paths": {}}
    for side in ("left", "right"):
        q = np.array(body["q_"+side])
        gap, link, other, upper = clearance(side, q, lift, body["head_pitch_yaw_rad"])
        report["at_rest"][side] = dict(legacy_mm=1000*legacy_gap(side, q, lift),
            current_pair=[link, other], lower_mm=1000*gap,
            upper_mm=None if upper is None else 1000*upper)
    for tag, plan in goals.items():
        side = tag.split("_")[0]
        q = np.array(body["q_"+side])
        delta = np.array(plan["q_goal"])-q
        n = max(1, int(np.ceil(np.max(abs(delta))/step)))
        if "reason" in plan and not plan["reason"].startswith(f"Step 1/{n}:"):
            raise ValueError(f"{tag}: check frame and step against the recorded first-step rejection")
        first = q+delta/n
        gap = clearance(side, first, lift, body["head_pitch_yaw_rad"])[0]
        old = legacy_gap(side, first, lift)
        report["paths"][tag] = dict(samples=n, first_legacy_mm=old*1000,
            first_legacy_below_20mm=old < .020, first_current_unresolved=gap < REQUIRED)
    report["summary"] = dict(paths=len(goals),
        legacy_below_20mm=sum(row["first_legacy_below_20mm"] for row in report["paths"].values()),
        current_unresolved=sum(row["first_current_unresolved"] for row in report["paths"].values()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("body", type=Path, help="Saved body_state.json")
    parser.add_argument("--refinement", type=Path, help="Same observation's refinement.json")
    parser.add_argument("--step", type=float, default=.006)
    args = parser.parse_args()
    plans = json.loads(args.refinement.read_text())["approaches"] if args.refinement else {}
    print(json.dumps(compare(json.loads(args.body.read_text()), plans, args.step),
                     indent=2, allow_nan=False))
