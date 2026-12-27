"""四种颜色逐瓶离线测试。运行真实抓瓶流程，模拟相机、GPT 回复和控制台。"""

import argparse
from dataclasses import dataclass, replace
from itertools import product
import json
from math import ceil, dist
from types import SimpleNamespace
from typing import get_args
import unittest
from unittest.mock import Mock

from controller.types import Color
from grab_and_move.pick import pick_bottle
from grab_and_move.pick_gpt import EndPose, Snapshot, VIEWS, gpt_pose_planner
from robot.feedback import Observation
from robot.fixtures import sample_feedback, sample_frames


COLORS = get_args(Color)
SIDES = ("left", "right")
LABEL = {"red": "红", "green": "绿", "blue": "蓝", "yellow": "黄", "left": "左", "right": "右"}
ACTION = {"close_empty": "空载闭合", "open": "张开", "close": "闭合", "grasp": "斜向接近", "lift": "抬升",
          "stage": "移至盘左侧", "lower": "放至桌面", "retreat": "撤离",
          "regrasp": "水平重抓", "transfer": "移至机身前方", "receive": "水平接瓶"}
RGB = {"red": b"\xff\x00\x00", "green": b"\x00\xff\x00",
       "blue": b"\x00\x00\xff", "yellow": b"\xff\xff\x00"}
ZERO = (0., 0., 0.)
# 只在测试中让末端与指垫中心重合。两个零位原点分别位于桌面中线两侧 20 cm。
CAL = {"id": "synthetic", "tcp_offset_m": {"left": ZERO, "right": ZERO},
       "neutral_origin_m": {"left": (0., .2, .5), "right": (0., -.2, .5)}}


@dataclass(frozen=True)
class Step:
    arm: str
    action: str
    goal: EndPose | None = None


def expected_steps(side, far):
    """独立于生产 TASKS 的验收顺序。合成瓶高 21 cm，半径 3 cm，盘半宽 18 cm。"""
    x = .50 if far else .36
    left, right = SIDES

    def move(arm, action, x, y, z, pitch=30.):
        return Step(arm, action, EndPose(arm+"_zero", (x, y, z), (0., pitch, 0.)))

    if side == left:
        # 桌面暂放处瓶心距中线 31 cm，瓶身与盘沿净距 10 cm。
        return [
            Step(left, "open"), move(left, "grasp", x, -.12, .12), Step(left, "close"),
            move(left, "lift", x, -.12, .22), move(left, "stage", x, .11, .22),
            move(left, "lower", x, .11, .105), Step(left, "open"),
            move(left, "retreat", x-.12, .11, .175),
            move(left, "regrasp", x, .11, .06, 0.), Step(left, "close"),
            move(left, "lift", x, .11, .16, 0.),
        ]
    # 盘底高 1.5 cm，右爪抓瓶底上方 16.5 cm，左爪在瓶底上方 7 cm 接瓶。
    return [
        Step(right, "open"), move(right, "grasp", x, .12, .18), Step(right, "close"),
        move(right, "lift", x, .12, .33), move(right, "transfer", .30, .20, .33),
        Step(left, "open"), move(left, "receive", .30, -.20, .235, 0.),
        Step(left, "close"), Step(right, "open"), move(right, "retreat", .21, .12, .36),
        Step(right, "close_empty"),
    ]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class PickTrial:
    """每轮独立创建。四个瓶位由模拟识别回复提供，测试场景不读取或推断真实瓶位。"""

    def __init__(self, color, side, row):
        self.color, self.side = color, side
        self.session_id = f"offline-{color}-{side}-{row}"
        far = row == "far"
        self.steps = expected_steps(side, far)
        self.index = self.seq = self.moves = self.requests = self.step_moves = 0
        self.held = set()
        self.verified = set()
        self.trace = []
        self.poses = {arm: EndPose(arm+"_zero", (.20, 0., .30), ZERO) for arm in SIDES}
        # 头图用四块色条表示两排瓶子。左右交换后仍然测试同一目标颜色。
        rows = [("green", "yellow"), ("red", "blue")]
        if (color in rows[0]) != far:
            rows.reverse()
        if (color in ("red", "green")) != (side == "left"):
            rows = [pair[::-1] for pair in rows]
        self.head = b"".join((RGB[a]*3 + RGB[b]*3)*5 for a, b in rows)
        u, v = (1 if side == "left" else 4), (2 if far else 7)
        self.detection = dict(capture_seq=1, target_color=color, position=side+"_"+row,
                              bottle_center_pixel=[u, v], bottle_top_pixel=[u, v-2],
                              bottle_bottom_pixel=[u, v+2])

    def get_observation(self, *, required, timeout_s):
        check(set(required) == set(VIEWS), "未请求完整四路观测")
        self.seq += 1
        frames = sample_frames(self.seq)
        frames["head_rgb"] = replace(frames["head_rgb"], shape=(10, 6, 3), data=self.head)
        state = sample_feedback(self.session_id)
        grips = {a: replace(g, opening_rad=.2, contact="CANDIDATE") if a in self.held else g
                 for a, g in state.grippers.items()}
        state = replace(state, sample_seq=self.seq, sampled_at_s=self.seq, grippers=grips)
        return Observation(self.session_id, str(self.seq), self.seq, self.seq, state, frames, CAL["id"])

    def confirms_observation(self, observation_id):
        return observation_id == str(self.seq)

    def snapshot(self, observation):
        return Snapshot(observation, self.poses["left"], self.poses["right"], CAL)

    def respond(self, **request):
        content = request["messages"][1]["content"]
        data = json.loads(content[0]["text"])
        name = request["response_format"]["json_schema"]["name"]
        check(sum(item["type"] == "image_url" for item in content) == 4, "模型请求缺图")
        check(data["capture_seq"] == self.seq, "请求帧号过期")
        self.requests += 1
        if self.requests == 1:
            check(name == "identify_bottle" and self.seq == 1, "首轮应仅识别")
            check(data["target_color"] == self.color and "side" not in data, "识别请求目标有误")
            reply = self.detection
        elif name == "inspect_left_grip":
            check(self.side == "right" and self.index == len(self.steps), "交接未结束就检查夹持质量")
            reply = dict(capture_seq=self.seq, secure=True, middle=True, parallel=True)
        else:
            step = self.steps[self.index]
            arm, goal = step.arm, step.goal
            check(name == "next_end_pose" and goal is not None, "非移动阶段请求了位姿")
            check(data["color"] == self.color and data["initial_detection"] == dict(self.detection, side=self.side),
                  "规划中目标瓶发生变化")
            check(data["arm"] == arm and data["subtask"]["action"] == step.action
                  and data["subtask_number"] == self.index+1, "请求的子任务顺序有误")
            pose = data["arms"][arm]["endpoint"]
            xyz, rpy = pose["position_m"], pose["rpy_deg"]
            check(tuple(xyz) == self.poses[arm].position_m and tuple(rpy) == self.poses[arm].rpy_deg,
                  "规划未使用最新位姿")
            # 模拟模型每轮只给一个绝对目标，单步至多 12 cm、15°。
            n = max(1, ceil(dist(xyz, goal.position_m)/.12), ceil(dist(rpy, goal.rpy_deg)/15))

            def advance(start, end):
                return [a+(b-a)/n for a, b in zip(start, end, strict=True)]

            reply = dict(capture_seq=self.seq, frame=goal.frame, is_final_step=n == 1,
                         position_m=advance(xyz, goal.position_m), rpy_deg=advance(rpy, goal.rpy_deg))
            if step.action == "receive":
                reply["blocked"] = False
        message = SimpleNamespace(content=json.dumps(reply), refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    def _record_if_reached(self, pose):
        step = self.steps[self.index]
        if dist(pose.position_m, step.goal.position_m) > 1e-8 or dist(pose.rpy_deg, step.goal.rpy_deg) > 1e-8:
            return False
        self.trace.append(f"{LABEL[step.arm]}臂{ACTION[step.action]}×{self.step_moves}")
        self.step_moves = 0
        self.index += 1
        return True

    def move_and_wait(self, arm, target, sample):
        check(self.requests == self.moves+2, "每次移动前必须重新规划")
        check(arm == self.steps[self.index].arm and target.frame == arm+"_zero", "操作臂错误")
        check(sample.observation.capture_seq == self.seq, "执行使用了过期观测")
        self.poses[arm] = target
        self.moves += 1
        self.step_moves += 1
        # 模拟控制台按几何目标独立推进期望序列，以便核对主流程对预测的处理。
        self._record_if_reached(target)

    def grip_and_wait(self, arm, action, sample):
        check(self.requests > 0 and self.steps[self.index] == Step(arm, action), "开闭爪顺序错误")
        if action == "close":
            self.held.add(arm)
        elif action == "close_empty":
            check(arm == "right" and self.held == self.verified == {"left"}, "空爪闭合前左爪未独立持瓶")
        else:
            if arm == "right" and arm in self.held:
                check(self.verified == set(SIDES), "双爪尚未确认夹稳就松开右爪")
            self.held.discard(arm)
        self.verified.clear()
        self.trace.append(f"{LABEL[arm]}爪{ACTION[action]}")
        self.index += 1

    def grip_verified(self, arm, sample):
        if arm not in self.held or sample.observation.state.grippers[arm].contact != "CANDIDATE":
            return False
        self.verified.add(arm)
        return True

    def set_lift_arm(self, arm):
        if arm is not None:
            check(self.held == {arm}, "抬升须由单爪持瓶")

    def stop(self):
        self.trace.append("停止")

    def run(self):
        client = Mock()
        client.chat.completions.create.side_effect = self.respond
        held = pick_bottle(self, self.color, console=self, planner=gpt_pose_planner(client, "offline"))
        check(self.index == len(self.steps) and self.requests == self.moves+1+(self.side == "right"),
              "流程或规划轮次不完整")
        check(held.initial_detection.position == self.detection["position"], "原瓶位有误")
        check(held.color == self.color and held.initial_detection.side == self.side, "持瓶记录有误")
        check(held.arm == "left" and self.held == self.verified == {"left"} and held.opening_rad == .2,
              "结束时应由左爪单独夹稳")
        return held


class BottleTest(unittest.TestCase):
    def check_color(self, color):
        for side, row in product(SIDES, ("near", "far")):
            with self.subTest(color=color, side=side, row=row):
                PickTrial(color, side, row).run()

    def test_red(self):
        self.check_color("red")

    def test_green(self):
        self.check_color("green")

    def test_blue(self):
        self.check_color("blue")

    def test_yellow(self):
        self.check_color("yellow")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--color", choices=COLORS, help="只测指定颜色，默认四种")
    parser.add_argument("--side", choices=SIDES, help="只测指定半区，默认左右都测")
    parser.add_argument("--row", choices=("near", "far"), help="只测指定排，默认近远都测")
    args = parser.parse_args(argv)
    rows = [args.row] if args.row else ("near", "far")
    colors = [args.color] if args.color else COLORS
    sides = [args.side] if args.side else SIDES
    print("离线抓瓶测试，使用合成观测和模拟回复，不连接机器人或 GPT 服务。")
    total = len(colors)*len(sides)*len(rows)
    passed = 0
    for color in colors:
        for side, row in product(sides, rows):
            trial = PickTrial(color, side, row)
            print(f"\n{LABEL[color]}瓶 · {LABEL[side]}{'近' if row == 'near' else '远'}")
            try:
                trial.run()
            except Exception as exc:
                print(f"失败  第 {trial.index+1} 步  {type(exc).__name__}  {exc}")
            else:
                passed += 1
                print(f"通过  识别 1 次，规划并移动 {trial.moves} 次，最终左爪持瓶")
            print(" → ".join(trial.trace))
    print(f"\n通过 {passed}/{total}，失败 {total-passed}")
    return int(passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
