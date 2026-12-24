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

## 子任务完成判断接口

[CompletionChecker](pick_check.py) 是可替换的函数接口。传入 `pick_bottle(..., checker=...)` 或真机入口的 `main(argv, checker=...)`，默认使用 `human_check`。原先实现 `console.reached` 的调用方应将视觉判断迁移到此接口。

每个需要视觉判断的子任务，先执行一步移动并采集新的停稳观测，再调用判断器。它接收 `CheckContext`，其中 `detection` 是首帧识别，`task` 包含操作臂和子任务要求，`start` 和 `current` 分别包含子任务起始和本轮的四图、机器人状态及标定，`previous_target` 是刚执行的目标。判断器返回 `CheckResult(status, reason)`。

| 返回状态 | 默认人工输入 | Python 处理 |
| --- | --- | --- |
| `completed` | `done` | 进入下一子任务 |
| `continue` | `next` | 基于最新观测再次规划，仍受轮数限制 |
| `uncertain` | 其他输入 | 中止本次试验，请求停止，不自动松爪 |

判断期间观测失效、返回格式错误或判断器异常也会中止。抬升高度与竖直路径由 Python 独立校验，开闭爪、夹持检查、运动授权和交接松爪确认保持独立。后续接入 GPT 判断时，实现同一接口即可。当前没有额外的 GPT 判断调用。

## 接入边界

以下为接入形式。调用方提供只读相机与反馈视图、已独占控制权的控制台适配器和模型客户端。模型客户端使用 OpenAI Python SDK，可配置 `max_retries=0`。实际调用会发送图像及状态并产生费用。

```python
from grab_and_move import pick_bottle
from grab_and_move.pick_check import human_check
from grab_and_move.pick_gpt import gpt_pose_planner

held = pick_bottle(devices, "blue", console=console,
                   planner=gpt_pose_planner(client, model), checker=human_check)
```

## 逐瓶真机测试

[真机入口](test/live_pick.py) 使用 [8088 适配器](test/pick_console.py)，每次只抓一个指定颜色的瓶子。左侧桌面重抓、右侧空中交接都以左爪持瓶结束。不会主动放下、复位或继续抓下一瓶。此入口需要现场人员监护，程序没有自动碰撞检测。

### 只读检查

在仓库根目录使用独立 Python 3.11 环境。已有 `.venv` 和依赖时直接执行检查命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install Pillow numpy openai
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --check
```

默认模式读取双臂状态，调用控制台目录中四个只读相机 RPC，解码 JPEG 和毫米深度 PNG。四图设备时间差上限为 0.5 秒。此模式不调用 GPT，也不申请控制权。只读通过只表示采集成功。头部深度和 RGB 的尺寸、光学坐标系不同，不能按同一像素直接取深度。

### 仅识别

在终端环境设置 `OPENAI_API_KEY` 和 `OPENAI_MODEL`，后者也可用 `--model` 指定。模型须支持四图输入和严格 JSON Schema。不要将密钥写入仓库、标定文件或命令参数。以下命令向模型发送本次四图并打印识别结果，会产生 API 费用，无运动和控制权申请。

```bash
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --color blue --identify
```

### 实测标定

每种颜色使用独立文件，例如将 [空白模板](test/pick.example.json) 另存为 `grab_and_move/test/runs/pick.green.json`。目录不存在时先创建，已有文件不要覆盖。按本机测量填写，执行前核实双臂坐标、指垫偏移和相机参数。标定参数会随规划请求传给模型，原始开度样本与本地备注不会上传。

| 字段 | 含义 |
| --- | --- |
| `id`、`lift_m` | 实测标定编号和标定时的升降高度（米），与执行高度最多差 5 mm |
| `left_tray_grasp_reference` | 可选。该升降高度下左爪在托盘内斜抓的临界闭爪位姿，含 `left_zero` 系的 `position_m` 和 `rpy_deg`。每轮左爪首次斜抓规划时发送给 GPT，末端 Z 为固定下限。姿态改变时仍需核实闭爪净空。该提示不执行本地碰撞检测。 |
| `left_table_regrasp_reference` | 可选。左爪张开时的桌面水平重抓参考末端位姿，含 `left_zero` 系的 `position_m` 和 `rpy_deg`。仅在水平重抓各轮规划中发送给 GPT，含恢复和重新规划。模型按当前瓶位调整，不固定目标或高度下限。 |
| `left_table_regrasp_closed_reference` | 可选。同一场景左爪闭合后的实测末端位姿，可附 `opening_rad`（弧度）。用于水平重抓对齐及后续抬升示范，不改变闭合指令或夹稳检查。 |
| `left_table_lift_reference` | 可选。左爪桌面重抓后抬升的实测末端位姿，使用 `left_zero` 系的 `position_m`、`rpy_deg` 和可选的 `opening_rad`。仅在第 11 步提供给 GPT。升降柱保持不动，左臂从本次重抓闭爪起点竖直累计抬升 10 cm，示范终点仅供参考。 |
| `neutral_origin_m` | 各臂 `*_arm_neutral` 原点在 `chassis_base_link` 的 [x,y,z]（米）。本适配器要求轴向一致 |
| `tcp_offset_m` | 从各臂末端参考点到指垫中心的局部 [x,y,z] 向量（米） |
| `grip_range_rad` | 可选的额外反馈检查。可省略，或将两爪的区间留为 `null`。若已实测可填写 [下限,上限]（弧度） |
| `cameras` | 每路相机的非空标定对象，描述内参、外参、参考系、深度配准关系。程序检查是否提供，标定正确性需现场核实 |

### 直接闭合夹爪

左右流程均可跳过预采样。对准后按提示输入 `close`，程序调用网页“闭合”按钮对应的 `/api/gripper`，以控制台闭合限位为目标。夹持开度由实际接触决定。连续三次新读数均离开闭限位超过 0.10 rad，且相邻变化不超过 0.01 rad 时，程序提示现场确认。核实夹稳目标瓶且瓶身直立后输入 `held`。每次闭合分别记录本次开度，重抓时更新，交接时左右爪独立监测。不会把该值写入标定文件。

<details>
<summary>可选的开度区间采样</summary>

仅在需要额外限制开度时使用。先核实设备状态、停止充电并退出底盘驾驶。在现场监护下用网页控制台夹稳有支撑的目标瓶，停稳后执行以下命令。采样期间网页可保留控制权，程序不发动作、不调用 GPT。

```bash
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --color green --calibration grab_and_move/test/runs/pick.green.json --record-grip left
```

现场核对夹持和支撑后输入 `held`。程序读取 5 次新反馈，拒绝极差超过 0.02 rad 或接近开闭限位的读数。核对中位数 ±0.04 rad 的建议区间后输入 `save` 写入当前颜色文件。该区间仅用于开度检查，不能证明瓶子已夹稳。

若需记录右爪，将上面命令的最后一个参数换为 `right`。同一只爪的区间会用于本次所有闭合，斜抓和水平重抓开度不同时可保留 `null`。采样后恢复双爪空载、瓶子原位、升降至标定高度并释放网页控制权。

</details>

### 在场监护下执行

执行前核实控制台无人占用、双爪空载、底盘驾驶关闭、双臂停稳、设备健康、现场可急停。若 `body`、`left_gripper`、`right_gripper` 报 error，仅在现场逐项确认是已知常驻误报后输入 `verified`。充电、急停、活动故障及其他组件异常仍会阻止执行。输入 `start` 后申请控制权。控制台未设置模式时，按提示核实后输入 `joint` 切换关节模式，程序必须读到模式 1 才能执行。现场核实路径、瓶子和两爪状态后按提示逐步确认。以下四条命令分开运行，**每次结束都要现场处理持瓶并复位，不能连续粘贴运行**。

```bash
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --calibration grab_and_move/test/runs/pick.red.json --color red --execute
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --calibration grab_and_move/test/runs/pick.green.json --color green --execute
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --calibration grab_and_move/test/runs/pick.blue.json --color blue --execute
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --calibration grab_and_move/test/runs/pick.yellow.json --color yellow --execute
```

- 执行时重新采集和识别。按提示核对 GPT 返回的半区和目标颜色。每次移动前核对起点、目标、整段路径净空和当前夹持状态。等待 GPT 和人工输入期间持续发送控制台心跳。超过 60 秒或状态变化时拒绝使用旧观测下发动作。
- `/api/pose` 使用网页单臂逆解 `single_arm_ik`，平移 2.5 cm/s，角速度 10°/s。对应任务进度达到 100%（`progress == 1.0`）即进入下一轮观测。等待进度的时限为 25 秒。除下述明确未下发的规划拒绝外，任务失败、取消或被替换时中止。
- 若进度先于控制台任务结束更新，采集前会等待任务释放、机械臂停稳和末端反馈刷新。实测末端、指垫中心和转角误差只打印作参考。下一步使用最新实测位姿和四图，抬升按本次起点累计，其余移动子任务由现场按提示输入 `done` 或 `next`。
- `/api/gripper` 使用控制台的开闭限位和每秒 30% 行程速度。按开度稳定性和现场确认检查夹持。开度变化超过 0.04 rad 时中止。暂放与交接松爪前均须现场确认，开度反馈无法单独证明夹稳、瓶身直立或瓶底受支撑。
- 在接管后发生异常或中断时，控制台客户端请求停止并释放控制权。不会重发运动请求。请求停止不能证明已经停稳，现场仍需核实。退出码 0 代表所选模式完成，1 代表异常，130 代表键盘中断。

### 从左爪松开确认恢复

仅适用于第 6 步下降已完成、瓶底已稳放在托盘左侧桌面、左爪仍夹住目标瓶、右爪空载且尚未发送松爪指令的情况。使用与本次下降任务对应的本地记录。以下为绿瓶示例。

```bash
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --color green --calibration grab_and_move/test/runs/pick.green.json --resume-release grab_and_move/test/runs/resume.release.green.json --check
```

只读核对通过且现场状态未变时，保留 `--resume-release` 及路径，将 `--check` 换为 `--execute`。按提示核实夹持及桌面支撑后输入 `resume`，核对 GPT 重新识别的桌面目标后输入 `table`。再次确认瓶底受支撑、瓶身距盘左缘至少 7 cm 后输入 `release`。程序会在松爪前复核最后任务、位姿和夹爪开度。松爪后依次撤离、水平重抓并抬升 10 cm。若已松爪或状态不明，勿使用该记录。

### 从左爪水平重抓恢复

仅适用于目标瓶已直立暂放在托盘左侧桌面、左爪已撤离并张开、双爪空载、水平重抓的末端请求在规划阶段明确未下发的情况。需要本次失败对应的本地恢复记录。以下为绿瓶示例，先只读比对。

```bash
.venv/bin/python -m grab_and_move.test.live_pick --server 192.168.31.125:8088 --color green --calibration grab_and_move/test/runs/pick.green.json --resume-regrasp grab_and_move/test/runs/resume.green.json --check
```

确认现场状态后，将最后一个参数换成 `--execute`。保留 `--resume-regrasp` 和文件路径，省略它们会从托盘抓取重新开始。程序核对控制台的失败任务、标定、双臂位姿及关节、开度、升降、头部和底盘。输入 `resume` 授权接管，GPT 用新四图识别桌上目标，现场核实后输入 `table`。第 9 步使用实测位姿重新规划，原失败目标仅作为拒绝记录。仍需逐次确认 `move`、`done` 或 `next`、`close` 及 `held`。完成重抓后从新闭爪位置累计抬升 10 cm。

此入口不支持任意步骤回滚。设备状态或任务编号有变化、桌面目标识别失败时中止，不自动从头启动。恢复记录需单独准备，程序不会从控制台猜测缺失的目标姿态。

### 断线与控制台拒绝

- 查询状态、发送当前租约的心跳或读取相机时，连接中断、超时及 HTTP 502、503、504 会触发最多两次重连，分别等待 0.1 和 0.2 秒。相机中途断流会丢弃整组图像，在原采集时限内重新取四图。恢复后仍需通过原有的控制权、状态、任务和观测检查。
- 若控制台明确报告控制权丢失、令牌失效或重连次数耗尽，程序中止。程序不会自动申请新控制权，也不会自动重发运动、夹爪、模式切换等指令。收到停止或释放请求的响应前，现场应核实设备状态。
- 当本次末端任务在规划阶段失败、进度为 0，且控制台明确报告“路径不可达”或“触及关节限位”并注明“未下发运动”时，程序保留控制权，复核停稳、位姿和夹持状态，重新采集四图，在同一子任务内请求 GPT 规划新目标。无需输入 `done` 或 `next`，新目标仍需逐次输入 `move` 才会执行。
- 请求中的 `rejected_plans` 记录自上次成功移动以来的连续拒绝，含采集序号、当时的末端位姿、被拒目标、控制台原始错误及 `motion_sent=false`。`previous_target` 始终保留上次成功执行的目标。成功移动后清空拒绝记录。重规划计入每个子任务原有的 12 轮上限。GPT 重复给出本轮已拒绝的目标时中止，不再下发。

## 四色瓶离线测试

在仓库根目录运行 [test_pick_bottles.py](test/test_pick_bottles.py)。默认红、绿、蓝、黄各测左右两个位置，共 8 个独立场景。可用 `--color` 选择颜色，用 `--side` 选择模拟识别结果。

```bash
python3.11 -m grab_and_move.test.test_pick_bottles
python3.11 -m grab_and_move.test.test_pick_bottles --color red
python3.11 -m grab_and_move.test.test_pick_bottles --color green
python3.11 -m grab_and_move.test.test_pick_bottles --color blue
python3.11 -m grab_and_move.test.test_pick_bottles --color yellow
python3.11 -m grab_and_move.test.test_pick_bottles --color blue --side right
```

每个场景从双爪空载开始，运行 `pick_bottle()` 和 GPT 请求构造、解析代码。程序检查目标颜色和半区、四图请求、动作顺序、每次移动前重新规划、夹持确认及最终左爪持瓶。动作后的 ×N 表示该动作分 N 次移动完成。单个场景失败后会继续测试其余场景，有任何失败则退出码为 1。

图像、模型回复、末端位姿和接触反馈均为合成数据。测试不调用远端 API，不驱动机器人，无法验证真实识别精度、运动可达性或抓取稳定性。

## 其他离线验证

```bash
python3.11 -m unittest grab_and_move.test.test_pick_vision -v
python3.11 -m grab_and_move.tools.preview_pick --side left
python3.11 -m grab_and_move.tools.preview_pick --side right
```

第一条使用合成四图、模拟模型和控制台，验证首轮识别、左右分流、异常中止及后续逐轮规划。后两条仅用于保留旧版托盘坐标系的几何回归，不能生成真机指令。已移除从这些合成几何候选发起 GPT 请求的选项。
