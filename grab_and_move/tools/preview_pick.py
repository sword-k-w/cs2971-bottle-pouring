"""离线几何回归示例。只使用合成场景，不调用 GPT 或机器人。"""

import argparse
from dataclasses import asdict, replace
import json
from math import dist

from ..pick_motion import Measurement, PosePlanner, TcpPose, move_to
from ..pick_plan import (Bottle, HandoffObservation, Plan, Scene, Selector, plan_receive,
                         plan_regrasp, plan_right_retreat, plan_transfer, right_release)


def mock_pose_planner(data: dict) -> dict:
    """仅用于无网络测试，模拟模型每次返回一个短动作。GPT 模式不调用此函数。"""
    obs, goal = data["observation"], data["goal"]
    current = obs["pose"]
    delta = [b-a for a, b in zip(current["rpy_deg"], goal["rpy_deg"])]
    scale = max(1., dist(current["tcp_m"], goal["tcp_m"])/.12, sum(map(abs, delta))/16.)
    if scale == 1.:
        return {"capture_seq": obs["capture_seq"], **goal}
    return {"capture_seq": obs["capture_seq"], **{
        key: [x+(y-x)/scale for x, y in zip(current[key], goal[key])]
        for key in ("tcp_m", "rpy_deg")
    }}


def _preview_steps(plan: Plan, start: TcpPose, planner: PosePlanner,
                   other_pose: TcpPose | None = None) -> tuple[dict, Measurement]:
    result = asdict(plan)
    result["start"] = asdict(start)
    scene = plan.scene
    arm = plan.steps[0].arm
    current = Measurement(scene.capture_seq, start, asdict(scene), arm, other_pose,
                          plan.stage == "receive")
    held_offset = None
    closed_seq = None
    for step, record in zip(plan.steps, result["steps"], strict=True):
        if step.tcp_m is None:
            if step.action == "close":
                closed_seq = scene.capture_seq + 1
                held_offset = current.pose.tcp_m[2] - scene.target.bottom_m[2]
            elif step.action == "open":
                held_offset = None
            scene = replace(scene, capture_seq=scene.capture_seq+1)
            verified = current.right_grip_verified or (arm == "right" and step.action == "verify_grip")
            current = replace(current, capture_seq=scene.capture_seq, scene=asdict(scene),
                              right_grip_verified=verified)
            continue
        record["targets"] = []

        def simulate(target):
            nonlocal scene
            record["targets"].append(asdict(target))
            bottle = scene.target
            if held_offset is not None:
                x, y, z = target.tcp_m
                bottle = replace(bottle, bottom_m=(x, y, z-held_offset))
            scene = replace(scene, capture_seq=scene.capture_seq+1, target=bottle)
            return replace(current, capture_seq=scene.capture_seq, pose=target, scene=asdict(scene))

        current = move_to(current, plan.target(step), simulate, planner=planner, stage=plan.stage,
                          action=step.action, tolerance_m=.001, tolerance_deg=.2,
                          right_hold_pose=plan.right_hold_pose)
    if plan.stage == "receive":
        # 模拟两爪已分别确认夹稳。真实执行器必须提供独立反馈。
        obs = HandoffObservation(scene, current.pose, other_pose,
                                 right_grip_verified=current.right_grip_verified,
                                 left_grip_verified=held_offset is not None,
                                 upright=True, stationary=True)
        release = right_release(plan, closed_seq, obs)
        result["steps"] = (*result["steps"], asdict(release))
        current = replace(current, right_grip_verified=False)
    return result, current


def preview(select: Selector, *, planner: PosePlanner,
            start: TcpPose = TcpPose((-.25, .20, .30), (0., 0., 0.)),
            side: str = "left",
            right_start: TcpPose = TcpPose((-.25, -.20, .30), (0., 0., 0.))) -> dict:
    if side not in ("left", "right"):
        raise ValueError("未知瓶子侧别")
    y = .08 if side == "left" else -.08
    target = Bottle("blue", (.02, y, .015), .03, .18)
    scene = Scene(1, target, (
        Bottle("red", (.02, -y, .015), .03, .18),
        Bottle("yellow", (-.09, .08, .015), .03, .18),
        Bottle("green", (-.09, -.08, .015), .03, .18),
    ), .16, .18, .045, (-.4, .4, -.5, .5), front_xy_m=(-.20, 0.))
    first = plan_transfer(scene, select, side=side)
    if first.stage == "right_transfer":
        transfer, after = _preview_steps(first, right_start, planner, start)
        observed = replace(target, bottom_m=after.scene["target"]["bottom_m"])
        fresh = replace(scene, capture_seq=after.capture_seq+1, target=observed)
        obs = HandoffObservation(fresh, start, after.pose, right_grip_verified=after.right_grip_verified,
                                 left_grip_verified=False, upright=True, stationary=True)
        second = plan_receive(first, obs, select)
        receive, released = _preview_steps(second, obs.left_pose, planner, obs.right_pose)
        retreat = plan_right_retreat(first, replace(fresh, capture_seq=released.capture_seq+1), obs.right_pose)
        withdrawn, _ = _preview_steps(retreat, obs.right_pose, planner, released.pose)
        return {"synthetic": True, "right_transfer": transfer, "receive": receive,
                "right_retreat": withdrawn, "held_arm": "left"}
    transfer, after = _preview_steps(first, start, planner, right_start)
    # 仅用于演示，模拟暂放后瓶子在实际落点基础上沿 x 方向偏移 3 mm。
    x, y, _ = after.scene["target"]["bottom_m"]
    observed = replace(target, bottom_m=(x+.003, y, 0.))
    second = plan_regrasp(first, replace(scene, capture_seq=after.capture_seq+1, target=observed), select)
    regrasp, _ = _preview_steps(second, after.pose, planner, right_start)
    return {"synthetic": True, "transfer": transfer, "regrasp": regrasp, "held_arm": "left"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), default="left", help="模拟目标瓶所在半区")
    args = parser.parse_args()
    result = preview(lambda data: {"choice": next(iter(data["choices"]))}, side=args.side,
                     planner=mock_pose_planner)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
