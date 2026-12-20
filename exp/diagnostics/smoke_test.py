"""交互式冒烟测试：逐项小幅验证各执行器 API（每项输入 y 才动作）。

顺序: 夹爪 → 腰身 → 头部 → 机械臂(单关节小角度) → 底盘(相对模式直线往返)。
目的: 核对 API 语义（单位、方向、正负号、限位），不是调参数。
安全: 全程专人守急停；机械臂动作前请助教确认姿态安全；底盘动作前清空周边。

用法: python -m diagnostics.smoke_test --server 192.168.10.1:50051
"""
import argparse
import math
import time

from common import ask, connect_robot, enter_sdk_mode

# X1 六轴限位（弧度，与官方 arm_control.py 一致）
JOINT_LOWER = [-2.792, 0.0, -3.14, -1.57, -1.4, -1.745]
JOINT_UPPER = [2.792, 3.44, 0.0, 1.57, 1.4, 1.745]

# G 型夹爪的 SDK 指令值是电机转角（弧度）。
G_GRIPPER_MAX = 1.89
GRIPPER_TEST_DELTA = 0.20
GRIPPER_READBACK_TOLERANCE = 0.02

# X1 的 set_pose 服务限值（弧度）。
HEAD_PITCH_LIMITS = (-0.06, 0.90)
HEAD_YAW_LIMITS = (-1.20, 1.20)
HEAD_TEST_DELTA = math.radians(5.0)


def step(msg: str) -> bool:
    print()
    print("=" * 62)
    print("下一步:", msg)
    if not ask("确认执行？"):
        print("已跳过")
        return False
    return True


def clip_joints(q):
    return [
        max(lo, min(hi, v)) for v, lo, hi in zip(q, JOINT_LOWER, JOINT_UPPER)
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="192.168.10.1:50051")
    args = ap.parse_args()

    robot = connect_robot(args.server)
    enter_sdk_mode(robot)

    from x2robot.sdk import (
        ChassisControlMode,
        ChassisControlModeParam,
        ChassisPosition,
        GripperPosition,
        HeadPose,
        JointPositions,
        LiftPosition,
    )

    # 1. G 型左夹爪：从当前位置小幅往返。
    if step("G 型左夹爪: 从当前位置小幅移动 0.20 rad，再回到起始位置"):
        gripper = robot.left_gripper
        measured = gripper.get_position().position
        tolerance = GRIPPER_READBACK_TOLERANCE
        if not -tolerance <= measured <= G_GRIPPER_MAX + tolerance:
            print(f"左夹爪读数异常 ({measured:.3f} rad)，已跳过夹爪动作")
        else:
            # 容许端点附近的读数误差，所有发送值仍须在 G 型范围内。
            start = min(max(measured, 0.0), G_GRIPPER_MAX)
            target = start + GRIPPER_TEST_DELTA
            if target > G_GRIPPER_MAX:
                target = start - GRIPPER_TEST_DELTA
            print(f"左夹爪目标 (rad): {target:.3f} → {start:.3f}")
            for pos in (target, start):
                result = gripper.set_position(GripperPosition(position=pos))
                if not result.is_success:
                    raise RuntimeError(f"左夹爪拒绝目标 {pos:.3f} rad: {result.error_message}")
                time.sleep(1.0)
            print("左夹爪当前:", gripper.get_position())

    # 2. 腰身（行程 0~0.78 m）
    if step("腰身: 从当前位置 +5cm，再回原位"):
        cur = robot.lift.get_lift_position().position
        print(f"当前腰身: {cur:.3f} m")
        robot.lift.set_lift_position(LiftPosition(position=cur + 0.05))
        time.sleep(2)
        robot.lift.set_lift_position(LiftPosition(position=cur))
        time.sleep(2)

    # 3. 头部云台：以实测姿态为起点，每次只移动一个轴。
    if step("头部: 俯仰、偏航各从当前姿态移动约 5°，再回到起始姿态"):
        head = robot.head
        start = head.get_pose()
        if not (
            HEAD_PITCH_LIMITS[0] <= start.pitch <= HEAD_PITCH_LIMITS[1]
            and HEAD_YAW_LIMITS[0] <= start.yaw <= HEAD_YAW_LIMITS[1]
        ):
            print(f"头部读数超出 SDK 范围 (rad): pitch={start.pitch:.3f}, yaw={start.yaw:.3f}，已跳过")
        else:
            pitch_target = start.pitch + HEAD_TEST_DELTA
            if pitch_target > HEAD_PITCH_LIMITS[1]:
                pitch_target = start.pitch - HEAD_TEST_DELTA
            yaw_target = start.yaw + HEAD_TEST_DELTA
            if yaw_target > HEAD_YAW_LIMITS[1]:
                yaw_target = start.yaw - HEAD_TEST_DELTA

            for pose in (
                HeadPose(pitch=pitch_target, yaw=start.yaw),
                start,
                HeadPose(pitch=start.pitch, yaw=yaw_target),
                start,
            ):
                print(f"头部目标 (rad): pitch={pose.pitch:.3f}, yaw={pose.yaw:.3f}")
                result = head.set_pose(pose)
                if not result.is_success:
                    raise RuntimeError(f"头部指令被拒绝: {result.error_message}")
                time.sleep(1)
            print("头部当前 (rad):", head.get_pose())

    # 4. 机械臂：单关节小角度往返（只动 J1，其余保持）
    if step("左臂: J1 关节 ±0.15 rad 往返，其余关节不动"):
        js = robot.left_arm.get_joint_states()
        q = list(js.position)
        print("当前关节角(rad):", [f"{v:.3f}" for v in q])
        for delta in (0.15, -0.30, 0.15):
            q[0] += delta
            cmd = JointPositions(positions=clip_joints(q))
            robot.left_arm.set_joint_positions(cmd)
            time.sleep(2)
        js2 = robot.left_arm.get_joint_states()
        print("动作后关节角(rad):", [f"{v:.3f}" for v in js2.position])

    # 5. 底盘：相对坐标模式，直线往返（先设虚拟零点）
    if step("底盘: 相对模式前进 0.2 m 再退回（动作慢，各等 5 秒）"):
        robot.chassis.set_control_mode(
            ChassisControlModeParam(mode=ChassisControlMode.RELATIVE)
        )
        robot.chassis.set_virtual_zero_point(ChassisPosition(x=0.0, y=0.0, yaw=0.0))
        time.sleep(0.5)
        robot.chassis.move_to_relative_position(ChassisPosition(x=0.2, y=0.0, yaw=0.0))
        time.sleep(5)
        robot.chassis.move_to_relative_position(ChassisPosition(x=0.0, y=0.0, yaw=0.0))
        time.sleep(5)

    print()
    print("冒烟测试流程结束，请记录各项的现场结果和跳过项")


if __name__ == "__main__":
    main()
