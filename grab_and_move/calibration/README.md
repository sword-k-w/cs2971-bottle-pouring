# 抓瓶标定与参考位姿

[`live_pick`](../test/live_pick.py) 和 [`live_trip outbound`](../test/live_trip.py) 默认从本目录加载配置。路径按程序文件的位置解析，无需额外传入 `--calibration-dir`。指定目标颜色后，GPT 用首帧四图识别原瓶位，Python 按瓶位选择抓取流程和参考位姿。瓶子移动后仍沿用原瓶位。

## 五个文件如何配合

以机器人面向托盘时的视角区分左右。靠近机器人的一排为 `near`，另一排为 `far`。

| 文件 | 当前内容与用途 |
| --- | --- |
| [common.json](common.json) | 升降高度、相机参数、双臂零位原点、末端至指垫中心的偏移、可选开度范围。另存共用的暂放区上方、落桌、水平重抓与抬升示范。 |
| [left_near.json](left_near.json) | 左近的张爪接近示范及补充示范。主示范参与计算托盘高度下限。 |
| [left_far.json](left_far.json) | 左远的临界闭爪位姿，来自原绿瓶实测，适用于放在该位置的目标瓶。 |
| [right_near.json](right_near.json) | 右近独立的接近、斜抓和抬升示范。放回时第 10、11 步分别参考 `place_above_tray_reference` 和 `place_tray_down_reference`，抓瓶不使用这两组示范。通过 `handoff_from` 复用右远交接示范。 |
| [right_far.json](right_far.json) | 右远的接近、斜抓与抬升示范，以及交接点、左爪接瓶前后和右爪撤离四组示范。右远[抓瓶](../PICK.md)第 5、7 步使用专用交接示范 `pick_handoff_reference`，右近仍用原交接示范。右远[放瓶](../PLACE.md)第 1、4 步使用双爪闭合后的同帧示范 `place_handoff_reference`。右近放瓶第 4 步保留右爪闭合前的双臂示范 `place_receive_pregrasp_reference`。闭合后的 `place_receive_closed_reference` 留作实测对照，不用于判定夹稳或授权松爪。`place_mouth_above_reference`、`place_mouth_reference` 和 `place_mouth_retreat_reference` 分别记录瓶口夹持时下放前、落盘和张爪撤离后的实测位姿及开度，仅用于右远放瓶。 |

公共标定用于解释相机和机械臂的空间关系。规划时，程序按子任务选取示范，GPT 结合最新四图和实测位姿生成下一步目标。右侧交接后若夹持位置或平行度未通过检查，左爪会沿用公共桌面示范重抓，保留最初的右侧瓶位。左侧斜抓还会检查末端和指垫中心的高度下限。具体规则见[抓瓶操作说明](../PICK.md#实测标定)。

## 适用条件

- 本组标定编号为 `ex001-400-site-common`，升降高度为 0.400 m。程序允许的高度偏差为 5 mm。复用前核对机器人、相机安装、夹具、托盘相对机身的位置、盘沿高度和桌面暂放区。
- `left_zero` 和 `right_zero` 分别使用对应机械臂六关节全零时的末端坐标系。`position_m` 的单位为米，`rpy_deg` 依次为滚转、俯仰、偏航角，单位为度。开度和示范关节角的单位为弧度。
- 右臂指垫偏移采用对称估计，仍需实测核实。头部深度图未与 RGB 图配准。腕部相机原始内参与输出分辨率不同，裁剪关系尚未确认，腕部画面仅用于辅助对齐。
- 更换设备或场地后，重新核实示范的适用性。高度检查不覆盖完整运动路径、指尖外形或闭爪扫过的区域。

## 更新与验证

1. 调整公共几何参数时，更新 `common.json` 的 `id`，逐个核实受影响瓶位。每个瓶位的 `position` 与文件名一致，确认适用后将 `calibration_id` 设为公共编号。待核实的位置保留 `null`。
2. 在相同升降高度和托盘布置下，记录控制台对应操作臂的实测末端位姿。按动作阶段填写参考字段，缺少可选示范时可省略或填 `null`。右近沿用右远交接时需保留同目录下的 `right_far.json`，并在更新交接示范后复核两个位置。
3. 临时试验可将五个 JSON 文件复制到独立目录，通过 `--calibration-dir` 指定副本。`--record-grip` 会直接修改 `--calibration` 指定的瓶位文件。原始采集、恢复记录、日志和密钥请留在本目录之外。
4. 从仓库根目录运行以下离线测试，检查默认标定、四个瓶位及抓取流程。测试使用模拟控制台和模型，不连接机器人。

```bash
.venv/bin/python -B -m unittest grab_and_move.test.test_live_pick
```
