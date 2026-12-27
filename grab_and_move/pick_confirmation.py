"""单次抓瓶的确认策略。独立于运动限制、设备检查和子任务完成判断。"""

from dataclasses import dataclass
from typing import Callable, Protocol

from robot.errors import RobotError
from robot.types import Arm

from .pick_gpt import EndPose


@dataclass(frozen=True)
class Checkpoint:
    word: str
    prompt: str
    arm: Arm | None = None
    target: EndPose | None = None


class ConfirmationPolicy(Protocol):
    def __call__(self, point: Checkpoint) -> bool: ...


class HumanConfirmation:
    def __call__(self, point: Checkpoint) -> bool:
        answer = input(f"{point.prompt}，输入 {point.word} 确认，其他输入中止 > ")
        return answer.strip() == point.word


@dataclass(frozen=True)
class AutomaticConfirmation:
    """只接受判断器明确返回的 True。未确认时不回退到人工或免确认。"""

    evaluate: Callable[[Checkpoint], bool]

    def __call__(self, point: Checkpoint) -> bool:
        return self.evaluate(point) is True


class ConfirmationFree:
    """跳过所有交互确认，不修改控制台反馈或任何程序检查。"""

    def __call__(self, point: Checkpoint) -> bool:
        return True


def confirm(policy: ConfirmationPolicy, prompt: str, word: str, *,
            arm: Arm | None = None, target: EndPose | None = None) -> None:
    point = Checkpoint(word, prompt, arm, target)
    if policy(point) is not True:
        raise RobotError(f"现场中止，未通过确认 {word}")
