"""现场倾倒模块模板：复制为 local_x1.py 并填入张恩同的 bind 实现。

真机入口要求 `controller/live.local.json` 的 `site_module` 指向本模块
（或其副本），例如 `"controller.examples.site_pour"` 或 `"local_x1"`。
总控只调用 `build_pulses(task)` 获取 [Pulses](../x1_site.py)；任务执行到
粗调完成后才经 `J6Setup` 调用 `bind`。未填写 bind 前，装配与
`--check-bindings` 可以离线通过，任务会在首次倾倒前停止，不会误动作。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from controller.interfaces import PourExecutor
from controller.types import PourReady, Task
from controller.x1_site import Pulses
from pouring.controller import PourProfile
from pouring.integration import VolumeAngleSearchConfig
from pouring.source_level import FixedStartAnglePlanner
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult


def build_pulses(task: Task) -> Pulses:
    """每轮任务创建一次。planner/probe/search 的取值按张恩同的策略调整。"""
    return Pulses(
        bind=bind_pulses,
        planner=FixedStartAnglePlanner(),
        probe=PourProfile(20.0, 0.2, 3),
        search=VolumeAngleSearchConfig(empty_baseline_zero=True),
    )


def bind_pulses(devices: ArmRobot, ready: PourReady, result: ApproachResult,
                wrist: J6Controller) -> PourExecutor:
    """把策略角度转成 J6 动作，返回绑定本次交接的执行器。

    契约（不满足会在总控侧被拒绝或停止）：
    - 返回的执行器必须绑定同一个 `ready`，否则报 invalid_prepared_handoff。
    - 所有动作经 `wrist` 下发。`wrist` 已绑定总控的共享租约、粗调起点和
      预览限位，禁止自行接管控制权、直连 SDK，也禁止操作其他设备。
    - `tilt_to(angle_deg, speed_deg_s)`：angle_deg 是瓶身相对竖直的绝对
      倾角（0° 竖直，正向朝量筒），速度单位 °/s。换算成 J6 目标、等待
      Future 并复核实测反馈后返回 `MotionResult(True, state)`；失败返回
      `MotionResult(False, error=...)` 或抛异常。
    - `return_upright()`：回到粗调参考位（`wrist.return_to_ready`），复核
      后返回。结束后的 `get_state()` 须相对粗调起点报告直立（angle 0）。
    - `get_state()`：按实测反馈报告当前倾角与夹持，不发送动作。
    - `stop()`：请求停止，不隐含回正。
    - 试流与正式脉冲共用本执行器，总控保证每轮脉冲结束只回正一次。
    """
    raise NotImplementedError("待张恩同提供策略角→J6 绑定")
