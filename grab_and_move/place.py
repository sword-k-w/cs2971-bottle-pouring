"""放下瓶子并撤回机械臂。"""

from robot.interfaces import Robot
from robot.types import Vector3

from .pick import HeldBottle


def place_bottle(
    devices: Robot, held: HeldBottle, *, bottom_odom_m: Vector3 | None = None,
) -> None:
    """在指定瓶底中心放瓶，默认放回原位。确认支撑后松爪，撤回并复核放置结果。"""
    raise NotImplementedError("place_bottle")
