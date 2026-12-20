"""Single arm segment adapter for an already supervised SDK session.

There is deliberately no file-to-motion CLI. The onsite host owns the control
lease, measured obstacles, scene freshness, swept-volume check and verified stop.
"""
import time

import numpy as np

from grasp.x1_real_kinematics import pinch_pose, validate_joint_path
from navigation.station_motion import Blocked, cartesian_path
from planners.base import validate, vector
from .checks import check_real


def move_segment(controller, context, proposal, *, supervisor):
    """Recompute a single IK target. The supervisor must explicitly approve every step."""
    for name in ("approve_path", "approve_step", "verify_result", "stop"):
        if not callable(getattr(supervisor, name, None)):
            raise ValueError(f"Missing supervision method: {name}")
    if context["frame"] != "chassis_base_link" or context["stage"] == "dock":
        raise ValueError("Not a real arm target")
    plan = validate(proposal, context)
    side = plan["arm"]
    if side not in ("left", "right"):
        raise ValueError("Select a concrete arm before execution")
    if controller.q_right_hold is not None and side == "right":
        raise RuntimeError("Right arm is held by the legacy left-arm session")
    idle = "right" if side == "left" else "left"

    def read():
        state = supervisor.read()
        for arm in (side, idle):
            vector(state["q_"+arm], 6)
            vector([state["grip_"+arm+"_rad"]], 1)
        vector([state["lift_m"]], 1)
        return state

    state = read()
    live = dict(context, body=state)
    scene = context["scene"]
    hold = np.asarray(state["q_"+idle])
    if context.get("carried"):
        path = cartesian_path(state, plan, scene, context["carried"])
    else:
        check = check_real(live, plan)
        if not check["passed"]:
            raise Blocked(check["reason"])
        ok, reason, path = validate_joint_path(
            side, np.asarray(state["q_"+side]), check["q_goal"], state["lift_m"], state[f"grip_{side}_rad"],
            scene["table_z_m"], step_rad=context.get("step_rad", .020), obstacles_xyr=scene["obstacles_xyr_top_m"],
            head_pitch_yaw_rad=state.get("head_pitch_yaw_rad"))
        if not ok:
            raise Blocked(reason)
    if supervisor.approve_path(context, state, plan, path) is not True:
        raise RuntimeError("Live scene, control lease or clearance not confirmed")

    def feedback(final):
        position, rotation = pinch_pose(side, final["q_"+side], final["lift_m"])
        return dict(body=final, xyz_m=position.tolist(),
                    zyx_deg=rotation.as_euler("ZYX", degrees=True).tolist())

    from x2robot.sdk import JointPositions
    try:
        for index, target in enumerate(path):
            current = read()
            if supervisor.approve_step(current, index, target) is not True:
                raise RuntimeError("Live interlock denied step")
            for arm, joints in ((idle, hold), (side, target)):
                reply = getattr(controller.robot, arm+"_arm").set_joint_positions(
                    JointPositions(positions=joints.tolist()), timeout=.8)
                if reply.is_success is not True:
                    raise RuntimeError(f"{arm} arm rejected step {index}")
            time.sleep(.085)
            measured = read()
            if (np.max(abs(measured["q_"+idle]-hold)) > .055 or
                    np.max(abs(measured["q_"+side]-target)) > .16):
                raise RuntimeError("Idle drift or tracking lag")
            if (index+1 < len(path) and not context.get("carried") and not supervisor.payload
                    and not plan.get("set_down") and supervisor.empty_arm_refresh_due() is True):
                # Discard the rest of this path. A partial move is never completion.
                supervisor.stop()
                time.sleep(.35)
                result = feedback(supervisor.review_empty_endpoint(side))
                supervisor.record("arm_scene_refresh", arm=side, steps=index+1, total=len(path),
                                  measured=result)
                result["replan_reason"] = ("Empty-arm segment paused before scene expiry. "
                                           "Use new observation and measured pose. Target not confirmed.")
                return result
        time.sleep(.35)
        result = feedback(read())
        if supervisor.verify_result(plan, result) is not True:
            if context.get("carried") or supervisor.payload or plan.get("set_down"):
                raise RuntimeError("Final feedback did not confirm loaded target")
            supervisor.record("pose_endpoint_warning", level="warning", arm=side, measured=result)
            result = feedback(supervisor.review_empty_endpoint(side))
            result["replan_reason"] = "Empty gripper settled off target. Replan from measured pose."
        return result
    except BaseException:
        supervisor.stop()
        raise
