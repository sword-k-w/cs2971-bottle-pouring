"""抓取指定颜色的瓶子。"""

from dataclasses import dataclass

from controller.types import Color
from robot.interfaces import Robot
from robot.types import Arm, Vector3


@dataclass(frozen=True)
class HeldBottle:
    """抓取时记录的信息。原瓶底中心使用同一会话的里程计坐标，单位为米。"""

    session_id: str
    color: Color
    arm: Arm
    original_bottom_odom_m: Vector3
    opening_rad: float


def pick_bottle(devices: Robot, color: Color) -> HeldBottle:
    """在底盘停稳后选瓶、抓取和试提。确认夹持成功后返回原瓶位和夹持信息。"""
    raise NotImplementedError("pick_bottle")
