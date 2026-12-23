# 左右臂视觉抓瓶

[抓瓶入口](pick.py) 先调用一次 [GPT 识别](pick_gpt.py)，Python 按返回的半区固定本次抓取流程。此后每个移动步骤都重新采集四张图，让 GPT 给出当前操作臂的一个绝对末端目标。Python 负责夹爪开闭、检查、子任务切换和异常停止。

## 首轮识别

在首次开爪前，`identify_bottle` 请求发送四张图、目标颜色 `target_color`、采集序号 `capture_seq` 和头部 RGB 的宽高 `head_rgb_size_px`。GPT 根据机器人正对托盘时的视角判断左右半区，定位唯一匹配的瓶子。三个关键点都使用头部 RGB 原图像素，左上角为原点，向右为 u 正方向，向下为 v 正方向。以下为示例回复。

```json
{
  "capture_seq": 42,
  "target_color": "blue",
  "side": "right",
  "bottle_center_pixel": [813, 360],
  "bottle_top_pixel": [811, 270],
  "bottle_bottom_pixel": [815, 450]
}
```

Python 按 `side` 选择左侧桌面重抓或右侧空中交接，不按像素横坐标或本地三维坐标推断半区。若目标不唯一、看不清半区或无法定位，GPT 应返回 `unknown` 和三个 `null`。出现这种情况、回复字段或颜色不符、像素越界、帧号错误或观测被替换时，流程中止，不开爪、不移动。

`HeldBottle.initial_detection` 保存首帧结果。像素无法直接作为里程计坐标，当前流程返回的 `original_bottom_odom_m` 为 `None`，放回原位还需要经过标定的三维放置点。

## 四路图像与逐步规划

- `head_rgb`、`left_wrist_rgb`、`right_wrist_rgb` 和 `head_depth` 从同一份 `Observation` 读取，前三张为 RGB，最后一张为头部深度。原始浮点深度单位为米，发给模型时量化为灰度 PNG，1 至 255 表示厘米，0 表示无效或超范围。深度与头部 RGB 是否对齐须以标定为准。
- `left_zero` 是左臂六关节为零时的末端原点，`right_zero` 是右臂六关节为零时的末端原点。控制台输出为各自零位系下的米和度，X 前、Y 左、Z 上。不能直接复制另一只手的坐标，或将 `chassis_base_link` 下的指垫位置直接填到控制台。
- `Snapshot` 绑定本轮观测、两臂各自的控制台实测位姿和标定。标定 `id` 匹配观测，`tcp_offset_m.left` 和 `tcp_offset_m.right` 分别是各臂末端局部系下从控制台参考点到指垫中心的三维偏移。接入时按实测补充相机内外参、深度配准信息、两臂零位系到公共参考系的变换。零点定义本身不能推导双臂间距。标定字典会随位姿请求发送，只放空间标定数据。
- 后续 `next_end_pose` 请求包含完整任务、当前子任务、首帧识别结果 `initial_detection`、目标颜色、初始半区、当前臂、采集序号、子任务起点、双臂关节角（弧度）、夹爪开度和接触信号、升降高度及同一子任务的上次目标。首帧像素仅用于关联目标。GPT 按最新画面重新定位，每次只返回 `capture_seq`、`frame`、`position_m` 和 `rpy_deg`。
- 本地对实测起点到请求目标的末端和指垫中心三维位移都限制为 15 cm，整体最短旋转角最多 20°。不自动插值，不重发失败指令。默认每个移动子任务最多 12 轮，每次执行完成后重新观测。下一步必须重新请求 GPT。

## 子任务

左侧由左臂斜抓并抬升 10 cm。将瓶竖直暂放到托盘左侧，瓶身与托盘外缘净距至少 7 cm。确认支撑后松爪撤离，重新观察并在瓶底上方约 6 cm 处水平接近，闭爪后再抬升 10 cm。

右侧由右臂斜抓并累计抬升 30 cm，保持高度移到机身正前方。右臂固定，左爪张开、水平对准瓶底向上三分之一瓶高处，闭爪。只有两侧分别确认夹稳且瓶身直立，才允许右爪松开。最终均由左爪持瓶。

## 接入边界

以下为接入形式。调用方提供只读相机与反馈视图、已独占控制权的控制台适配器和模型客户端。模型客户端使用 OpenAI Python SDK，可配置 `max_retries=0`。实际调用会发送图像及状态并产生费用。

```python
from grab_and_move import pick_bottle
from grab_and_move.pick_gpt import gpt_pose_planner

held = pick_bottle(devices, "blue", console=console,
                   planner=gpt_pose_planner(client, model))
```

`PickConsole` 是待接入的服务协议。现有 `PourConsole` 封装了升降、单臂关节回零和倒液关节任务。真机适配器仍需提供同步采集与标定、独立夹持验证、整段路径及双臂净空检查、子任务完成判据、观测时效复核、默认速度的末端执行与开闭爪反馈。不能用任务进度、模型回复或整机持物标志代替这些检查。实际 HTTP 端点、坐标标定及硬件行为尚未联调。

## 离线验证

```bash
python3.11 -m unittest grab_and_move.test.test_pick_vision -v
python3.11 -m grab_and_move.tools.preview_pick --side left
python3.11 -m grab_and_move.tools.preview_pick --side right
```

第一条使用合成四图、模拟模型和控制台，验证首轮识别、左右分流、异常中止及后续逐轮规划。后两条仅用于保留旧版托盘坐标系的几何回归，不能生成真机指令。已移除从这些合成几何候选发起 GPT 请求的选项。
