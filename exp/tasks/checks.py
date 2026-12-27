"""Independent checks, never an authorization to execute a motion."""
import numpy as np

from grasp.x1_real_kinematics import solve_arm_ik, validate_joint_path
from planners.base import vector


def check_real(c, plan):
    body, scene = c["body"], c["scene"]
    side = plan["arm"]
    q0 = np.array(body["q_"+side])
    yaw, pitch, roll = plan["zyx_deg"]
    q, info = solve_arm_ik(side, plan["xyz_m"], pitch, yaw, body["lift_m"], q0, roll)
    if q is None:
        return dict(passed=False, ik=info, reason="IK")
    obstacles = [vector(o, 4) for o in scene.get("obstacles_xyr_top_m", [])]
    if any(o[2] <= 0 for o in obstacles):
        raise ValueError("Obstacle radii must be positive")
    ok, reason, points = validate_joint_path(side, q0, q, body["lift_m"], body[f"grip_{side}_rad"],
                                             scene["table_z_m"], step_rad=c.get("step_rad", .020), obstacles_xyr=obstacles,
                                             head_pitch_yaw_rad=body.get("head_pitch_yaw_rad"))
    return dict(passed=bool(ok), reason=reason, ik=info, q_goal=q.tolist(), samples=len(points),
                scope="Single arm, torso, table and supplied obstacles only. No full swept-volume check.")


def check_sim(c, plan, geometry):
    from sim.check_ex001_grasp import check
    table = next(o for o in geometry["objects"] if o["name"] == "_PouringTabletop_Table")
    y = c["bottle"]["center_xy_m"][1]
    base = [table["position"][0]-table["size"][0]/2-.35,
            y + (-.266 if plan["arm"] == "left" else .266), 0.]
    yaw, pitch, roll = plan["zyx_deg"]
    return check(geometry, c["target"].title()+"Bottle", plan["arm"], base, .58, pitch, None,
                 pinch_goal=plan["xyz_m"], yaw_deg=yaw, roll_deg=roll)


def evaluate(c, candidates, geometry):
    attempts = []
    for plan in candidates:
        if c["stage"] == "dock":
            return dict(status="unverified_base_goal", plan=plan, attempts=[])
        arms = ("left", "right") if plan["arm"] == "auto" else (plan["arm"],)
        for side in arms:
            actual = dict(plan, arm=side)
            report = check_sim(c, actual, geometry) if geometry is not None else check_real(c, actual)
            attempts.append(dict(plan=actual, check=report))
            if report.get("passed"):
                return dict(status="simulation_passed" if geometry else "preview_passed",
                            plan=actual, attempts=attempts)
    return dict(status="rejected", attempts=attempts)
