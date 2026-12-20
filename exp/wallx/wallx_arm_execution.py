"""Send prepared WALL-X wrist targets and record measured motion."""

from concurrent.futures import wait
import time

import grpc
import numpy as np
from scipy.spatial.transform import Rotation


SIDES = ("left", "right")


def read_arm_feedback(robot, pool):
    for attempt in range(4):
        poses = {side: pool.submit(robot.pose, side) for side in SIDES}
        joints = {side: pool.submit(robot.joints, side) for side in SIDES}
        wait([*poses.values(), *joints.values()])
        try:
            measured = {}
            angles = {}
            for side in SIDES:
                xyz, quat, _ = poses[side].result()
                measured[side] = (xyz, Rotation.from_quat(quat))
                angles[side] = np.asarray(joints[side].result()["position_rad"])
            return measured, angles
        except grpc.RpcError as error:
            if (attempt == 3 or error.code() != grpc.StatusCode.UNAVAILABLE
                    or error.details() != "No recent end_pose data available"):
                raise
            # Reacquire both arms together while the command stream is paused.
            time.sleep(0.08)


def send_arm_steps(steps, robot, pool, initial_feedback, check_status, check_clearance, record):
    """Yield each bilateral SDK acceptance. Tracking error is telemetry only."""
    previous, previous_joints = initial_feedback
    for row, end_of_row, targets in steps:
        check_status()
        positions = {side: targets[side][0].tolist() for side in SIDES}
        record("substep_requested", row=row, targets=positions)
        replies = {}
        for side in SIDES:
            xyz, orientation = targets[side]
            replies[side] = pool.submit(robot.set_pose, side, xyz, orientation.as_quat())
        wait(replies.values())
        for side, reply in replies.items():
            if reply.exception() is None:
                record("sdk_accepted", row=row, side=side, xyz=positions[side])
            else:
                record("sdk_error", row=row, side=side, message=str(reply.exception()))
        for reply in replies.values():
            reply.result()
        if end_of_row:
            record("row_sent", index=row)
        yield row, end_of_row

        time.sleep(0.08)
        measured, joints = read_arm_feedback(robot, pool)
        error_mm = {}
        angle_error_deg = {}
        for side in SIDES:
            xyz, orientation = measured[side]
            target_xyz, target_orientation = targets[side]
            error_mm[side] = round(float(np.linalg.norm(target_xyz - xyz)) * 1000, 2)
            angle_error_deg[side] = round(float(np.rad2deg((target_orientation * orientation.inv()).magnitude())), 2)
        record("feedback", row=row, xyz={s: measured[s][0].tolist() for s in SIDES},
               error_mm=error_mm, angle_error_deg=angle_error_deg,
               angles_rad={s: joints[s].tolist() for s in SIDES})

        check_clearance(joints)
        for side in SIDES:
            xyz, orientation = measured[side]
            last_xyz, last_orientation = previous[side]
            if (np.linalg.norm(xyz - last_xyz) > 0.012
                    or np.max(np.abs(joints[side] - previous_joints[side])) > 0.09
                    or (orientation * last_orientation.inv()).magnitude() > 0.10):
                record("unexpected_motion_stop", side=side)
                result = robot.robot.robot_control.emergency_stop(timeout=1)
                record("emergency_stop", accepted=result.is_success)
                raise RuntimeError(f"{side} arm feedback indicates a sudden movement")
        previous, previous_joints = measured, joints
