# 抓放瓶与底盘移动

已实现移动前后姿态调整、底盘示教与回放、双臂倒液姿态调整。[视觉抓瓶](PICK.md)提供逐轮规划和[逐瓶真机测试入口](test/live_pick.py)，实机运动待现场标定和验证。[视觉放瓶](PLACE.md)从托盘 1 前的移动结束状态开始，按抓瓶时的原瓶位放回。

| 动作 | 调用 | 完成条件 |
| --- | --- | --- |
| [抓取指定瓶子](pick.py) | `held = pick_bottle(devices, color, console=console, planner=planner)` | GPT 识别目标瓶的初始瓶位，Python 选择标定与流程，最终由原瓶位同侧爪持瓶并保留首帧关键点 |
| [准备移动](move_pose.py) | `prepare_move("HOST:8088", held)` | 机身升至 50 cm，右臂、左臂依次完成关节回零任务 |
| [底盘移动](move.py) | `move_base(devices, "to_tray_2", held=held)` 或 `move_base(devices, "return_home", held=held)` | 到达示教终点并停稳，持瓶时检查夹持反馈 |
| [移动结束](move_pose.py) | `finish_move("HOST:8088", held)` | 机身降至 40 cm，不发送机械臂或夹爪指令 |
| [调整为倒液姿态](prepare_pour.py) | `prepare_pour_pose("HOST:8088", held)` | 左右臂控制台任务进度都达到 100% 后返回 `None` |
| [单独旋转持瓶臂 J6](../pouring_api/README.md) | `wrist = J6Controller(console, arm=held.arm)` | 相对旋转、绝对定位或返回起点，立即返回 Future，后台复核实测关节角 |
| [视觉对准与瓶口下沿倾倒](PIVOT.md) | 独立接管 `open_pour(..., side=held.arm)` 后调用 `tilt_to(angle_deg, speed_deg_s)` | 持瓶臂绕虚拟支点调整瓶身绝对倾角，30–90°、5–20°/s，待真机验证 |
| [放回原瓶位](PLACE.md) | `place_bottle(devices, held, console=console, planner=planner)` | 同侧桌面换抓，落盘松爪、撤离复核后闭合空爪，同侧手臂关节回零 |

## Python 环境

抓瓶、底盘移动和联测统一使用仓库根目录的 Python 3.11 环境 `.venv`。以下命令都从仓库根目录运行。已有环境时可直接验证依赖，无需重建或激活其他环境。

```bash
.venv/bin/python -m pip check
.venv/bin/python -c "from openai import OpenAI; from x2robot import sdk; print(sdk.ChassisControllerStub)"
```

在新机器上，请先将厂商提供的 `x2robot-1.1.2-py3-none-any.whl` 放到仓库根目录，再创建环境。安装时同时指定 [依赖清单](requirements.txt) 和本地 SDK 文件，以满足 SDK 对 NumPy 和 gRPC 的版本要求。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install ./x2robot-1.1.2-py3-none-any.whl -r grab_and_move/requirements.txt
```

## GPT 连接重试

抓瓶、去程抓瓶、放瓶和倒液视觉对准共用 [GPT 请求入口](pick_gpt.py)。遇到 OpenAI SDK 的 `APIConnectionError` 时，只重试当前模型请求，保留原图、帧号和参数。首次失败后最多再试 5 次，依次等待 0.2、0.4、0.8、1、1 秒。连接恢复后，下次请求从零计数。现场入口关闭 SDK 内置重试，避免重复计数。

重试沿用原请求的超时预算（抓放瓶 35 秒，倒液对准 40 秒），剩余时间不足时提前停止。认证错误、限流、模型回复无效等不触发此重试。重试不重发机械臂或夹爪指令，不重置观测有效期，也不增加重规划次数。连接中断前请求可能已送达服务端，重试可能额外计费。

## 目录约定

| 目录 | 职责 |
| --- | --- |
| `grab_and_move/` | 推理入口、抓取、移动、倒液姿态、放瓶，以及运行时用到的路线读取和控制台客户端 |
| [`calibration/`](calibration/README.md) | 视觉抓瓶默认使用的公共标定、四个瓶位的参考位姿及适用条件 |
| `tools/` | 单条路线录制 `record_route`、多轮示教 `record_demo`、转向标定 `live_turn`、日志分析 `move_log`、轨迹分段 `preprocess`、批处理与绘图 `preprocess_demo`、标准路线合成 `build_routes` |
| `test/` | 单元测试 `test_*.py`、移动前后姿态验证 `live_move_pose`、倒液姿态验证 `live_prepare`、SDK 底盘测试和双通道只读定位对比 `live_compare`、移动回放测试 `live_move` 和底盘测试共用的控制台接口 `chassis_console` |

推理模块不导入 `tools` 或 `test`。地图放在 `maps/`，默认路线放在 `routes/`，底盘示教和实验记录共用 `test/runs/`。旧的 `test.live_move --manual` 命令仍会转交给 `tools.record_demo`。

## 标准去程与回程

[标准去程](routes/to_tray_2.json) 和 [标准回程](routes/return_home.json) 使用 `tray_map_01` 的全局坐标。运行以下命令会从 `demo_01` 的六份示范重新计算五阶段分段，更新这两份文件，并在 `test/runs/demo_01/processed/comparison.png` 生成与原始地图轨迹的对比图。可以用 `--output` 和 `--figure` 指定其他路线目录和图像路径。

```bash
.venv/bin/python -m grab_and_move.tools.build_routes
```

- 两个方向分别合成。每个托盘的位置取三次抵达与三次出发的平均值。托盘 1 的去程起点和回程终点共用现场标定的航向 2.734°，托盘 2 的航向按示范取圆周平均。每个方向用三次拐角转向前后的平均位置作为固定转心。
- 每段行驶按弧长比例对齐、等权平均，沿全段线性分摊首尾位置修正，使转向时位置不变。阶段间共用边界位姿。对比图按原始定位点到标准折线的最短距离统计偏离。
- 版本 2 的 `start`、`goal` 和 `reference` 中的位姿依次为 x、y、航向，单位为米、米、弧度。`ROTATE` 在原地转向，`DRIVE` 的参考点间隔约 5 cm。

## 准备移动与移动结束

去程和返程均可调用这两个独立入口。调用前确认底盘停稳、升降和双臂运动范围净空、有人值守急停，并释放网页或 SDK 会话的控制权。准备移动前还需确认已切换到关节位置模式。两个函数都自行申请并释放控制权，不能嵌套在 `move_base` 的控制会话中。

```python
from grab_and_move import prepare_move, finish_move

prepare_move("HOST:8088", held)  # 出发前
# 由调用方单独接管并执行 move_base，成功停稳且释放控制权后再继续
finish_move("HOST:8088", held)   # 到达后
```

空爪时省略 `held`。持瓶时传入抓取返回的 `HeldBottle`，或在人工确认后传入 `"left"` 或 `"right"`，沿用倒液姿态的夹持监测。两个入口均不操作夹爪，也不验证碰撞或瓶身是否直立。

升降通过 `/api/lift` 下发绝对高度，使用面板默认速度 5 cm/s。等待任务成功并核对最新高度误差不超过 5 mm，最多等待 20 秒。准备移动随后按控制台单臂回零按钮的格式调用两次 `/api/joints`，各臂六个目标均为 0 rad，使用面板默认速度 5°/s。每臂最多等待 50 秒，以任务状态 `succeeded` 为准，未单独验收实际关节角误差。任务失败、超时或反馈异常时中止后续步骤，接管后发生异常会请求停止，不重发运动指令。新入口仅做过离线测试。

### 分项真机测试

在仓库根目录运行 [live_move_pose.py](test/live_move_pose.py)。以下命令使用示例控制台地址，请按现场地址替换。先只读查看高度、控制权、运动状态、机械臂模式和双臂关节角。只读模式不会申请控制权。

保持机器人上的 8088 后台服务运行即可，无需打开网页。首次查询会唤醒遥测，脚本每 0.2 秒查询一次，最多等待 5 秒，仍要求读数在 2 秒内更新。只读检查会标出暂不可用的机械臂信息。执行前若必要反馈持续缺失，程序会报告字段名并中止。准备移动需要机械臂模式，移动结束无需等待模式和关节角。持瓶时还要等指定侧的夹爪反馈。

```bash
.venv/bin/python -B -m grab_and_move.test.live_move_pose --server 192.168.31.125:8088
```

确认已释放其他会话的控制权、双爪空载、底盘停稳、全程净空且有人值守急停。确认机械臂处于关节位置模式后，执行准备移动。

```bash
.venv/bin/python -B -m grab_and_move.test.live_move_pose prepare --server 192.168.31.125:8088 --execute-empty
```

核对机身高度约 50 cm、双臂已回零。确认停稳和下降路径净空后，单独执行移动结束，核对机身高度约 40 cm。

```bash
.venv/bin/python -B -m grab_and_move.test.live_move_pose finish --server 192.168.31.125:8088 --execute-empty
```

两条命令都不会驾驶底盘。持瓶测试时确认指定侧夹稳、另一爪空载，将 `--execute-empty` 换成 `--execute-held left` 或 `--execute-held right`。省略执行参数时即使指定动作也只读。执行参数会直接启动所选动作，无二次提示。关节读数仅供核对。若提示任务完成后读取状态失败，请先用只读命令核实，避免重复执行。

### 七步空爪往返联测

[live_round_trip.py](test/live_round_trip.py) 从托盘 1 开始，依次执行准备移动、去托盘 2、移动结束、准备倾倒、准备移动、返回托盘 1、移动结束。到达两个托盘后机身均降至 40 cm。第四步仅调整双臂姿态，不抓瓶、不开合夹爪、不执行倾倒。两段底盘运动使用 `live_compare` 的 SDK 空爪闭环和短暂只读故障恢复逻辑。各步骤独立申请和释放控制权。

无参数只校验本地路线。`--check` 会读取整机状态、停稳反馈和 3 帧 SDK 定位，核对托盘 1 起点，不接管。控制台会交替查询升降和双臂页面来唤醒遥测。若定位尚未启动，先按下文的定位启动步骤操作。程序无法自动核实实际地图名称。

```bash
.venv/bin/python -B -m grab_and_move.test.live_round_trip --server 192.168.31.125:50051 --check
```

确认 `tray_map_01` 定位和起点正确、内置位置规划已停用、关节位置模式、双爪空载、升降和双臂全程无障碍、往返路线净空且有人值守实体急停。运行以下命令后输入 `GO` 才连续执行一次。确认前后均复核起点。

```bash
.venv/bin/python -B -m grab_and_move.test.live_round_trip --server 192.168.31.125:50051 --execute-empty
```

联测要求每臂任务成功后再切换，回零和准备倾倒后读取完成时间之后的双臂反馈，最大关节偏差须在 3° 内。仅准备倾倒交接复核允许上次关节任务为 `cancelled` 且进度 100%、无任务错误、实测到位，日志保留原状态。复核时若提示已知组件 error，按[现场确认说明](PIVOT.md)核实后输入 `verified`。各步骤完成后核对高度、停稳和控制权释放。遇到失败或 Ctrl+C 时中止后续动作，不自动降机身或返程。现场须核实实际停稳和姿态，日志位于 `grab_and_move/test/runs/round_trip/`。

## 去程和回程分开联测

[live_trip.py](test/live_trip.py) 每次只跑一个方向。默认只预览流程和校验本地路线。路线使用 `tray_map_01`。联测固定通过厂商 SDK（50051）读取地图位姿、切换底盘模式和下发速度。仍兼容 `--server HOST:8088` 和 `--backend sdk`，不接受 `--backend console`。8088 服务负责抓瓶、升降、关节任务、控制权、心跳、状态复核、启动定位和独立停车。

| 方向 | 动作 | 完成状态 |
| --- | --- | --- |
| `outbound` | 按颜色抓瓶 → 升至 50 cm、右臂和左臂依次回零 → 去托盘 2 → 降至 40 cm → 准备倾倒位姿 | 原瓶位同侧爪持瓶，不执行倾倒或回程 |
| `carry` | 从托盘 1 的移动准备姿态直接行驶到托盘 2 | 停稳并释放控制权，保持 50 cm 和原夹持姿态 |
| `return` | 升至 50 cm、右臂和左臂依次回零 → 返回托盘 1 → 降至 40 cm | 不开闭夹爪，不放瓶 |

先确认控制台已释放、机械臂处于关节位置模式、内置导航已停用。抓瓶、暂放、移动准备、移动结束和倾倒姿态准备均不检查充电状态。路线只读检查（`--check`）和底盘行驶仍要求确认已停止充电。直接执行去程时，即使正在充电也可能完成抓瓶和移动准备，随后在底盘行驶前中止。`live_trip --execute` 的去程和回程默认自动恢复 `tray_map_01` 定位，无需额外参数。

- 抓瓶前和底盘行驶前各检查 3 帧地图位姿。初次检查失败后最多重试 3 轮。行驶中断后，每次续跑前最多复核 3 轮，每轮须连续收到 3 帧有效位姿。连续两轮完全没有新位姿时，经控制台发送一次 `Navigation/StartLocalization`，再用 SDK 复核。间歇收到有效位姿时只复读。
- 仅在中断后已停稳、释放控制权的自动续跑复核中，单帧读取总耗时达到 200 ms（`slow_map_feedback`）按暂时性读取故障处理。整组 3 帧作废，在上述 3 轮上限内重新确认停稳并采样。慢帧本身不会触发定位重启。
- 联测控制台遇到遥测缺失或过期（如 `left_grip`）、HTTP 502、503、504、连接中断或超时时，首次读取失败后最多只读重试 30 轮。前三轮分别等待 0.1、0.2、0.4 秒，第 4 至 10 轮每轮等待 1 秒，第 11 至 30 轮每轮等待 2 秒，成功后重新计数。停稳检查会重新采集整组状态和里程计，避免混用故障前后的读数。普通查询失败不会触发地图重启。
- 到位复核时，夹爪或关节读数过期会请求 `arms`，升降读数过期会请求 `lift-head`，两类同时过期时交替请求。持瓶联测在 `lift-head` 读到过期的夹爪反馈时，同一轮会补读一次 `arms`。只有同一份快照中的持瓶和升降反馈都有效才继续，仍沿用 2 秒帧龄上限。
- [抓瓶动作轮询](PICK.md#遥测恢复)和联测中的升降、持瓶监测也会处理遥测缺失或过期。抓瓶时 `mode` 仍须在 2 秒内更新并为 1。停稳检查保留里程计 0.5 秒时差限制，行驶中持瓶反馈过期则先停车复核。不会根据过期读数推进任务。
- 行驶中遇到短暂的状态读取异常，SDK 先发零速并在原控制权和速度模式下复核。地图断流或需重新接管时，先退出速度模式，核实停稳和控制权释放。恢复后核对持瓶状态、连续 3 帧位姿与断点的偏差（最多 2.5 cm、3°），再接管并按原阶段和进度继续。首条行驶指令前中断则重新核对起点。不会重复抓瓶或重跑已完成的路段。
- **常规联测中，速度更新中断 250 ms 后会请求停车，复核通过将自动续跑，无需再次确认。** 适用于 `live_trip --execute` 的 `outbound`、`carry` 和 `return`，不含人工断点入口 `--resume-drive`。停车期间仍须保持行驶和转身范围净空、现场值守急停。要中止请按 Ctrl+C。
- 看门狗超时后，程序保留原控制权和速度模式，只从当前阶段已收到 SDK 应答的断点恢复。独立停车须在 250 ms 内明确应答，随后再确认 SDK 零速，启动新的监测线程。程序在 6 秒内复核控制权、速度模式、健康、避障和负载，分别用地图位姿和里程计确认停稳，要求位置和朝向偏离断点不超过 2.5 cm、3°。通过后按最新位姿重算速度。若停车或指令应答不明、失去控制权、复核超限或发现故障，程序中止并尝试停车和释放控制权。看门狗复核期间不会重启定位或重新申请控制权。
- 日志 `recoveries` 中带 `watchdog: true` 的事件记录独立停车应答耗时 `stop_ms`、停车与零速应答 `stop_ack` 和 `zero_ack`、复核结果 `verified`。看门狗、定位与控制台故障共用下列恢复次数及频率上限。
- **单次中断最多连续尝试恢复 3 次**，首个故障不算重试。重新接管后，完成一次有指令应答的路线控制周期或通过阶段验收，即可为下次中断重新计数。尚未恢复行驶时，定位和控制台交替报错共用这 3 次机会。只读复核通过本身不会清零续跑次数。
- **整趟无累计次数上限**。同一趟行驶中，滚动 30 秒内第 4 次独立断流时保持停车并退出。定位和控制台故障合并统计，同一次中断的重试只计一次。日志分别记录在 `map_interruptions`、`read_interruptions` 和 SDK 的 `recoveries`。阈值见 [route_recovery.py](test/route_recovery.py)。
- 只读重试不覆盖运动指令、模式切换、控制权操作或定位启动请求。写入应答不明时不会重发原动作。
- 启动应答不明确、停稳或释放未确认、位姿跳变、夹持异常等情况仍会中止。不会用里程计替代地图定位行驶。抓瓶和升降过程中不轮询定位，若此时断流，会在行驶前处理。

若仅需手动启动定位，可单独运行以下命令，也可把去程或回程命令末尾的 `--check` 替换为 `--start-localization`。程序只临时接管控制台启动定位，释放控制权后验证位姿流，不调用 GPT 或执行运动。定位已开启时请勿重复启动。

```bash
.venv/bin/python -B -m grab_and_move.test.live_trip --server 192.168.31.125:8088 --start-localization
```

定位稳定后确认地图和起点正确。`--check` 只读核对当前负载、停稳状态和三帧地图定位，只有 `outbound` 还会读取四图和公共标定，不调用模型。按机器人实际所在托盘选择一条命令。

```bash
.venv/bin/python -B -m grab_and_move.test.live_trip outbound --server 192.168.31.125:50051 --color red --check
.venv/bin/python -B -m grab_and_move.test.live_trip carry --server 192.168.31.125:50051 --check
.venv/bin/python -B -m grab_and_move.test.live_trip return --server 192.168.31.125:50051 --check
```

**执行命令通过预检后直接连续运行，不再等待终端输入。** 请先核实负载、现场常驻误报、双臂和底盘全程净空，并安排人员值守急停。不要将去程和回程连在一起运行。

去程从托盘 1 双爪空载开始。需设置 `OPENAI_API_KEY` 和 `OPENAI_MODEL`（也可用 `--model` 指定模型），按 [PICK.md](PICK.md) 准备本地标定。`--color` 支持 `red`、`green`、`blue`、`yellow`。固定使用 `ConfirmationFree`，跳过全部抓瓶人工确认，仍调用 GPT 识别和逐步规划。识别后读取对应瓶位标定。可用 `--position right_near` 等指定预期瓶位，识别不符时在开爪前停止。两侧都在同侧桌面暂放后水平重抓，随后由同一只手持瓶转运、倾倒并放回。

```bash
.venv/bin/python -B -m grab_and_move.test.live_trip outbound --server 192.168.31.125:50051 --color red --execute
```

单独持瓶移动用 `carry`。右瓶的 `carry` 和 `return` 均需加 `--arm right`，默认左臂。仅适用于机器人仍在托盘 1 的路线起点、指定爪已夹稳直立的瓶子、已完成准备移动的情况。启动时检查实测高度 50 cm（容差 5 mm）和双臂各关节距零位不超过 3°。无需提供颜色、相机或 GPT 凭据。只执行五阶段去程路线，跳过抓取、准备移动、移动结束和倾倒姿态调整。程序退出后重新运行会重新核对路线起点，不能从路途中间启动。

```bash
.venv/bin/python -B -m grab_and_move.test.live_trip carry --server 192.168.31.125:50051 --execute
```

#### 持瓶去程中断后的人工恢复

`carry --resume-drive` 支持两种原始持瓶去程日志（`outbound` 或 `carry`）。一种是独立停车请求失败，另一种是旧版日志中，行驶中断后重新接管前的定位复核有且仅有 1 帧报 `RobotError slow_map_feedback`，其余 2 帧有位姿，并且定位中断记录与最后的行驶断点一致。当前版本会自动重试慢帧，重试耗尽的日志不适用此入口。两种情况都要求日志确认已停稳、控制权已释放，并在现场排除故障。将 `LOG_PATH` 换成原始联测 JSON 文件路径。省略 `--check` 和 `--execute` 可离线核对日志。

```bash
exp/.venv/bin/python -B -m grab_and_move.test.live_trip carry --server 192.168.31.125:50051 --resume-drive LOG_PATH --check
exp/.venv/bin/python -B -m grab_and_move.test.live_trip carry --server 192.168.31.125:50051 --resume-drive LOG_PATH --execute
```

只读检查核对持瓶爪开度与原记录差值（最多 0.04 rad）、持瓶移动姿态、停稳和三帧地图位姿。直行段将停车期间沿原路线的前移量计入进度，总位移和进度变化各不超过 5 cm，扣除前移后的残差不超过 2.5 cm，航向差不超过 3°。转向段沿用 2.5 cm 和 3° 的断点限制。自动恢复的容差保持不变。

现场目视确认原瓶仍夹稳、地图正确、停车后未移车、余程净空、有人值守实体急停。执行模式下按提示输入 `RESUME` 才会接管。程序先试发独立停车指令，在 250 ms 内收到明确成功应答并复核停稳和定位后继续。再次中断时退出，不自动重新定位、接管或续跑。到托盘 2 后保持持瓶移动姿态，不执行升降、倒液准备或松爪。

回程从托盘 2 开始，默认左爪已夹稳瓶子。若现场已取走瓶子且双爪空载，检查和执行都加 `--empty`。回程不使用相机或 GPT。

```bash
.venv/bin/python -B -m grab_and_move.test.live_trip return --server 192.168.31.125:50051 --execute
```

确认持瓶后，持瓶爪开度 ≥ 0.10 rad 且离全开限位超过 0.10 rad 时，允许继续移动。去程记录抓瓶完成时的开度，回程记录起点开度，两者仅用于日志。开度超出范围、整机明确报告失去持物或已出现的持物信号消失时中止。持物信号一直未知时依赖开度，无法识别开度不变的滑脱。各阶段独立接管，核对停稳和释放后继续。中止不自动松爪、降机身或返程。执行日志在 `grab_and_move/test/runs/trip/`。

持瓶回程结束后，使用同一瓶的去程日志单独运行 [live_place](PLACE.md)。回程命令本身不会松爪。

## 移动模块默认使用 SDK

总控在已取得控制权的 X1 会话中调用 `move_base(devices, "to_tray_2", held=held)` 或 `move_base(devices, "return_home", held=held)`。空爪时省略 `held`。执行前确认已在 `tray_map_01` 开启定位、起点和朝向正确、内置位置规划已停用、路线净空且有人值守急停。程序不会自行启动定位或切换地图。

[move.py](move.py) 默认加载五阶段地图路线，通过 `X1Runtime` 读取 SDK 整机反馈、里程计、夹爪状态和地图位姿，经 SDK 切换速度模式、发速度并恢复原模式。仍需要 8088 后台服务提供控制权、心跳、设备时间、状态核对和独立停车通道，无需打开网页。若会话不支持 SDK 速度控制或执行中断，不会自动改用控制台驾驶或里程计回放。

[route_execution.py](route_execution.py) 与空爪对比脚本共用起点检查、五阶段跟踪、限速、停稳复核和超时监测。对比脚本使用独立的空爪测试会话，整机检查走控制台。正式调用还会在每次采样时核对会话和夹持反馈。显式指定 `directory` 保留旧版 v1 里程计路线接口，供 `test.live_move` 使用。

## 五阶段跟踪与离线仿真

`load_standard_route("to_tray_2")` 和 `load_standard_route("return_home")` 返回不可变的 `StandardRoute`。默认要求文件标注 `tray_map_01`，校验阶段顺序、参考点、方向、首尾衔接和折线长度。文件中的地图名不能证明真机当前启用了这张地图。

[tracking.py](tracking.py) 每次只计算一个控制周期，输入、输出使用米、秒和弧度。

- `pose_error(current, goal)` 返回平面距离和有符号最短角差。正角差表示左转。
- `track_rotation(current, goal)` 只按航向误差控制转向，转动期间不按转向中心偏差停车。第 1、3、5 阶段停稳后再验收位置，容差分别为 5、3、3 cm，航向容差均为 1°。起点校验、定位跳变检测和转角范围检查仍然生效。
- `track_drive(current, stage, progress)` 返回 `(ControlOutput, progress)`。每个直行阶段从 0 m 开始，进度单调不减。前视点沿本段参考折线取前方 18 cm，最远到本段终点。偏离超过 8 cm、进度跳变或越过终点仍未到位会抛出 `TrackingError`。
- `ControlOutput(v, w, reached)` 的速度上限为 0.10 m/s 和 0.20 rad/s。直行通常在距离终点 8 mm 内收尾，越过终点平面时仍要求距离不超过 2 cm。角度控制目标为验收容差的一半。每个阶段都要停车后重新核对，`reached` 仅代表当前观测满足控制器的结束条件。

在仓库根目录运行

```bash
.venv/bin/python -m grab_and_move.test.simulate_tracking
.venv/bin/python -m unittest discover -s grab_and_move/test -t .
.venv/bin/python -m unittest discover -s robot/tests -t .
```

结果默认写入 `test/runs/tracking/`，使用 `--output` 更换目录。仿真采用 0.1 s 周期的差速运动学，连续至少三个周期达到目标且施加速度为零才切换阶段。验收位置容差依次为 5、3、3、3、3 cm，航向容差依次为 1、3、1、3、1°。

- `tracking.png` 显示两条路线的轨迹和逐阶段位置、航向偏差。标称组从目标起点出发，起点偏移组加 2 cm 和 +6°。组合扰动组加 2 cm 和 −5°，线速度倍率 0.92、角速度倍率 1.06、每轴位置噪声标准差 1.5 mm、航向噪声标准差 0.003 rad，指令延迟一个周期。
- `trials.csv` 记录 30 组组合扰动试验，每组连续运行三次往返，只有首次出发加入起点偏移。每段沿用上段模拟停车位姿。
- `turn_shifts.csv` 单独模拟六段原始示范中的转向净位移，假设位移随转角线性累积。图中紫色为第 2 轮。地图位置变化也可能来自定位误差。此试验没有叠加组合扰动。

仿真没有模拟底盘惯性、速度死区、载荷、碰撞或定位失效。[两种底盘通信适配器](../robot/base_velocity.py) 均已读到真机定位数据。已使用 SDK 进行空爪去程和回程测试。正式总控会话内的路线执行和持瓶移动仍待真机验证。

## SDK 底盘行驶与只读定位对比

[live_compare.py](test/live_compare.py) 只允许 SDK 执行运动，目标控制频率 10 Hz，限速 0.05 m/s、0.12 rad/s。行驶通过 gRPC 读取地图位姿、切换模式及下发速度，依赖控制台服务（默认 8088）检查状态、申请控制权、维持心跳和请求异常停车。`--backend console` 仅供 `--check` 对比定位读数。

### 直接通过控制台服务启动定位

机器人上的 HTTP 服务（默认端口 8088）需要保持运行。无需打开网页，也不需要在本机启动浏览器。若网页或其他程序仍在接管，先退出速度遥控并释放控制权。确认机器人停稳且没有导航任务后，在尚未启动定位时单独运行以下命令。

```bash
.venv/bin/python -B -m grab_and_move.test.live_compare --server 192.168.31.125:50051 --start-localization
```

此命令只使用 HTTP。它检查地图列表和停稳状态，临时接管，向 `/api/rpc` 提交一次 `Navigation/StartLocalization`，使用标准路线地图 `tray_map_01` 和 `use_init_pose=false`。提交后释放控制权，等待连续 3 帧时间戳递增的有效 `map` 位姿。不会发出驾驶命令或停止已有定位。

定位配置时，申请和释放控制权各等待最多 5 秒，启动请求等待最多 8 秒。释放应答超时会只读检查控制权。启动应答丢失时不会重发，确认控制权释放后仍会检查位姿流。即使已有位姿输出，也无法仅凭位姿流核实地图名称和匹配精度。此时先核对地图再进行运动测试。

### 只读检查定位

在仓库根目录运行。无参数时只校验本地路线。`--check` 依次读取两个通道各 30 帧，不申请控制权、不切换模式、不发速度。确认底盘静止、`tray_map_01` 已启动定位，检查两个通道是否均有 30/30 帧有效。出现超时、重复帧、坐标系或解析错误时，先查看日志并排查。

```bash
.venv/bin/python -B -m grab_and_move.test.live_compare
.venv/bin/python -B -m grab_and_move.test.live_compare --server 192.168.31.125:50051 --check
```

### 分项空爪试验

确认地图、起点和朝向正确，双爪空载、双臂收好、内置位置规划停用，退出网页速度遥控并释放控制权。全程确保行驶及转向范围净空，有人值守实体急停。程序无法核实实际地图名称、规划器设置或现场净空。每次执行都要在终端输入 `GO`，完成一项并核实已停车后再进行下一项。

```bash
.venv/bin/python -B -m grab_and_move.test.live_compare --server 192.168.31.125:50051 --execute-empty --backend sdk --trial zero
```

输入 `GO` 后，脚本先用所选通道只读检查 3 帧地图位姿。失败时不申请控制权，检查记录保存在日志的 `precheck.samples`，不计入运动统计。接管后重新读取定位，确认停稳和起点再进入速度模式。若两路 `GetPoseStream` 都超时，请核实地图定位，必要时单独运行 `--start-localization`，待 `--check` 通过后再继续。

空爪运动命令保留 `--backend sdk`，通过 `--trial` 选择下表中的项目。

| `--trial` | 测试内容 |
| --- | --- |
| `zero` | 进入速度模式并持续发零速约 1 秒，检查底盘是否保持静止 |
| `turn` | 从当前朝向原地左转 12° |
| `drive` | 沿当前朝向前进 15 cm |
| `to_tray_2` | 标准五阶段去程，第一托盘到第二托盘 |
| `return_home` | 标准五阶段回程，第二托盘到第一托盘 |

去程和回程五个阶段的起点位置容差依次为 5、5、3、3、3 cm，起点航向容差依次为 3、3、3、1、3°。停稳后的位置容差依次为 5、3、3、3、3 cm，航向容差依次为 1、3、1、3、1°。每阶段结束发零速，再检查运动标志和地图位姿至少连续稳定 0.35 秒。定位跳变、控制权丢失、故障、超时或 Ctrl+C 会中止试验并尝试停车。非零速度更新中断 250 ms 时，本机监测线程尝试通过控制台请求停车。断网或进程退出时软件无法保证停车。

### 底盘停稳判定

路线执行和控制台复核共用 [wait_stationary](route_execution.py)。每次检查默认在 3 秒内按约 0.1 秒的周期采样。底盘须连续静止至少 0.35 秒，期间相对这段静止时间起点的位置变化不超过 5 mm，航向变化不超过 0.5°。仍在减速或位姿变化超限时重新累计静止时间，原截止时间保持不变。停稳超时直接中止，通信异常沿用原有处理流程。

SDK 路线执行用地图位姿。控制台复核用里程计，定位启动前、定位断流、控制权释放后和旧版回放都可以独立确认停车。导航任务未结束、时间戳异常、持瓶或健康检查失败时不能判定为停稳。阶段终点位置和航向另行验收。

### 只读通信失败后的续跑

`live_compare` 的 SDK 空爪标准去回程支持短暂的只读通信故障恢复。输入 `GO` 即确认本次行程可能短暂停车后自动继续，停车期间请保持路径和转身范围净空。人工中止请按 Ctrl+C，紧急情况使用实体急停。

行驶或转向中遇到状态查询 HTTP 502、503、504 等短暂通信错误，程序先向 SDK 发零速。收到应答且速度监测未超时后，每次最多尝试 3 轮复核，超过 6 秒不再恢复。恢复行驶后重新计数，滚动 30 秒内第 4 次独立断流时停车退出。每轮使用原控制权和速度模式，重新查询健康状态、运动标志、里程计和实时 `map` 位姿。定位须持续更新并稳定至少 0.35 秒，距离中断前最后位姿不超过 2.5 cm、航向差不超过 3°。通过后按当前位置和原阶段目标重算速度，保留行驶段进度。事件单独记录在 `recoveries` 中。

控制权丢失、急停、定位过期或跳变、速度指令结果不明、监测超时都将终止执行。不会自动重新接管、启动定位或重发非零速度。控制器只从新鲜地图帧判断定位流是否恢复，无法独立核实地图名称。启动前仍需确认使用原地图。持瓶任务和正式 `move_base` 保持原来的异常停车策略。

已退出并确认停稳和释放控制权的试验，可用 `--resume-from` 指定一次完整行程中途发生只读通信故障的 JSON 日志。先离线核对断点，将 `LOG_PATH` 替换为原始记录路径。

```bash
.venv/bin/python -B -m grab_and_move.test.live_compare --server 192.168.31.125:50051 --backend sdk --trial return_home --resume-from LOG_PATH
```

确认机器人仍在中断位置、地图和路线未变、现场满足空爪测试条件后，追加 `--execute-empty`，需要地面测量时再加 `--measure`。脚本在接管前和切换模式前后复核断点，不会从头回放。手动续跑另存为新日志并单独汇总。

### 对比结果

执行命令可加 `--measure`，释放控制权后按目标朝向输入地面标记偏差，依次为前偏 cm、左偏 cm、逆时针偏角 °，反向为负。回车跳过。现场试验各自保存在 `test/runs/compare/` 下的时间戳 JSON 中。可用 `--log-dir` 分开不同批次，汇总时指定同一目录。

```bash
.venv/bin/python -B -m grab_and_move.test.live_compare --summary
```

按项目和通道统计成功率与有效帧计数，其他列为成功试验的中位数。读取耗时包含地图位姿和控制台状态请求，指令耗时测到接口应答为止。最慢停稳时间从阶段停车请求计到稳定确认，包含观察窗口。终点平面距离和绝对航向误差分别按地图与地面实测汇总。地面测量可用于检查定位偏差。

## 旧版底盘连续示教

在仓库根目录执行，`HOST:PORT` 换成现场 SDK 地址。先从第一托盘出发录去程，再从第二托盘出发独立录归位。

```bash
.venv/bin/python -m grab_and_move.tools.record_route to_tray_2 --server HOST:PORT
.venv/bin/python -m grab_and_move.tools.record_route return_home --server HOST:PORT
```

1. 在起点停稳，回车开始录制。脚本只读底盘状态和里程计，不申请控制权。
2. 用操控台连续驾驶。转弯、倒车和原地旋转都可以连续完成，无需打点。
3. 终点停稳后再按回车。检查打印的终点坐标和朝向。Ctrl+C 只取消录制，底盘仍由操控台控制。

旧版里程计录制与回放默认使用 `grab_and_move/routes/odometry/` 下的 `to_tray_2.json` 和 `return_home.json`。默认不会覆盖。重录可以在录制和回放命令中使用同一个 `--dir 目录`。每帧记录经过时间、里程计 x、y 和偏航角，单位为秒、米、米、弧度。轮询间隔 0.1 秒，另计通信耗时。连续采样间隔超过 0.5 秒或里程计跳变的记录不用于回放。

### 网页手动驾驶，Python 只记录和测误差

保持网页控制台接管。两段分开执行，使用同一个轮次编号。下一轮将两条命令中的 `--round 1` 改为 `--round 2`，依次递增。

```bash
.venv/bin/python -m grab_and_move.tools.record_demo to_tray_2 --server 192.168.31.125:50051 --round 1 --measure
.venv/bin/python -m grab_and_move.tools.record_demo return_home --server 192.168.31.125:50051 --round 1 --measure
.venv/bin/python -m grab_and_move.tools.move_log --manual
```

每段起点停稳后在终端按回车，看到“录制中”再切回网页驾驶。到终点停稳后，回终端按回车保存。脚本只读取里程计和起终点的运动状态，不申请控制权，不发送运动或停车指令。Ctrl+C 只取消记录，停车仍由驾驶者负责。

`--measure` 会提示手动输入相对地面标记的前偏厘米、左偏厘米、逆时针偏角度数，反向填负数，例如 `2 -1 3`。回车可跳过。请在人工修正停车位置前测量。

手动记录单独保存在 `grab_and_move/test/runs/manual/`，不会创建或覆盖示教文件。没有示教文件时可直接录制，脚本显示本段相对终点，跳过单段示教误差和到位判断。已有示教时，脚本会比较本次和示教的相对终点，超出 3 cm 或 3° 的记录也计入误差统计。

无论是否有示教，汇总都会统计已录入的地面误差。相邻同轮的去程和回程还会计算往返首尾偏差与两段交接偏差，要求里程计坐标系连续。手动驾驶偏差和里程计漂移都会影响数值，实际停靠偏差请看地面实测。

### 同时记录里程计和地图坐标

在网页启动定位，保持同一张地图和连续的里程计坐标系。由网页接管驾驶，脚本只读。连续记录五轮往返可运行

```bash
.venv/bin/python -m grab_and_move.tools.record_demo --with-map --rounds 5 --server 192.168.31.125:50051
```

每段先在起点停稳，按回车，看到“录制中”再驾驶。终点停稳并等定位稳定后按回车保存。脚本按去程、回程交替提示，每段都需要单独按回车开始。可追加 `--measure` 录入地面偏差。Ctrl+C 只中断记录，当前未完成段不会保存，已保存的路段会保留。

从指定轮次续录时用 `--round 3 --rounds 3` 录第 3 至第 5 轮。也可单独录一段，例如补录第 2 轮回程。以下第二条命令可随时查看本组汇总。

```bash
.venv/bin/python -m grab_and_move.tools.record_demo return_home --with-map --round 2 --server 192.168.31.125:50051
.venv/bin/python -m grab_and_move.tools.move_log --with-map
```

默认保存至 `grab_and_move/test/runs/manual_map/`，与原来的 `manual/` 分开。每段独立保存，重复录制不会覆盖已有文件。汇总按时间顺序匹配相邻、同轮的去程和回程，分别计算两个坐标系中的首尾距离和朝向偏差。重复录制完整轮次会重复计入，可用 `--log-dir` 隔离实验组。

每个 JSON 的 `samples` 为原格式的里程计记录，`map_samples` 为同索引的地图位姿，`stamps` 为两路原始纳秒时间戳。两路相对时间均以起点里程计时间为零点。脚本用 `GetOdometry` 和 `GetPoseStream` 核对坐标系和采样时间。地图位姿缺失、过期或与里程计相差超过 100 ms 时，该帧地图记录填 `null`，不复用旧值。起终点要求两路数据均有效。里程计中断时会提示并重试，中间缺失的样本不插值。

### 录制三轮往返示范

在网页启动 `tray_map_01` 定位并接管驾驶。在第一托盘出发位停稳后运行下方命令。`demo_01` 已有三轮示范，新录制时请使用未占用的目录。

```bash
.venv/bin/python -m grab_and_move.tools.record_demo --server 192.168.31.125:50051 --rounds 3 --demo-dir grab_and_move/test/runs/demo_02
```

`--demo-dir` 自动启用双坐标记录。每段按回车开始，看到“录制中”再驾驶。每到一个托盘停稳后都要按回车保存，等下一段提示出现再按一次回车开始。不要将往返合录成一段。

目录顶层保留带时间戳的原始记录。每段通过校验后会另存到 `round_1/`、`round_2/`、`round_3/` 下的 `to_tray_2.json` 或 `return_home.json`。文件保留两套坐标，现有 `load_route` 读取其中的里程计轨迹。脚本不会替换默认路线或发送运动命令。地图缺帧、轨迹不连续、位姿跳变或疑似往返合录（地图终点到起点的距离不足途中最远距离的一半）时只保留原始记录。

若需补录第 2 轮回程，从第二托盘出发，将 `--rounds 3` 换成 `return_home --round 2`，保留其他参数。已通过校验的同名路线不会被覆盖。若要另录一整组，请更换目录。

### 离线拆分示范轨迹

在仓库根目录运行以下命令。默认读取 `demo_01/round_1` 至 `round_3` 的六份示范。可以用 `--demo-dir`、`--rounds` 和 `--output` 更换输入目录、轮数和输出目录。此命令不连接机器人。

```bash
.venv/bin/python -m grab_and_move.tools.preprocess_demo
```

分段函数 `grab_and_move.tools.preprocess.split_stages(map_samples)` 使用全局地图位姿。低平移速度（≤ 0.035 m/s）且角速度绝对值 ≥ 2°/s 的帧间变化视为转向候选。同一地点 8 cm 范围内的补转合并，累计净转角至少 45° 才记为主转向。当前针对两托盘间的 L 形路线，预期三次主转向，中间穿插两段向前行驶。缺帧、跳变或阶段不匹配会报错。

默认输出在 `grab_and_move/test/runs/demo_01/processed/`，重复运行会刷新以下三个派生文件，保留源示范。

- `stages.json` 按轮次和方向保存五个阶段。首尾帧号从 0 计，相邻阶段共用边界帧。位姿为地图中的 x、y、航向，单位为米、米、弧度。`ROTATE` 的 `delta_yaw_rad` 左正右负，`DRIVE` 的 `reference` 每约 5 cm 采一点并保留首尾，`length_m` 为参考折线长度。
- `trajectories.png` 将参考点、转向和原轨迹叠在同一地图坐标系中。
- `heading.png` 展示连续展开的航向和分段时间，含原示范中的等待时间。阶段起止时间仅用于回查记录。

### 网页手动原地转圈标定

在地面标出底盘初始朝向，确认整圈转动范围净空、双爪空载且有人值守急停。网页接管并启用速度遥控，脚本只读状态和里程计。

```bash
.venv/bin/python -m grab_and_move.tools.live_turn both --turns 3 --server 192.168.31.125:50051
```

1. 先左转，再右转。每个方向独立对齐地面标记，在静止时按回车开始。使用相同的低速设置，沿一个方向连续转 3 圈。用地面标记人工数圈，避免反向补转。
2. 在网页停车，确认停稳后回终端按回车。按地面实测输入多转的角度，正好对齐填 `0`，多转 2° 填 `2`，少转 2° 填 `-2`。两个方向的符号规则相同。圈数或角度不确定时直接回车，跳过系数计算。Ctrl+C 无法停车。
3. 每个方向的原始数据和结果独立保存在 `grab_and_move/test/runs/turn/`。仅补测单向时，把 `both` 换成 `left` 或 `right`。

程序逐帧累计相邻偏航角的最短有符号差，按指定旋转方向为正。误差等于里程计累计角度减去地面参考角度，负值表示少记。参考系数等于地面参考角度除以里程计累计角度，程序不会自动应用。采样间隔超过 0.5 秒、里程计跳变、反向回转超过 5° 或实测与累计读数相差至少半圈时保留完成采集的原始记录并跳过标定。

### 旧版里程计自动回放

先离线检查两条路线，默认不连接机器人。

```bash
.venv/bin/python -m grab_and_move.test.live_move to_tray_2
.venv/bin/python -m grab_and_move.test.live_move return_home
```

真机空爪测试前，将底盘放在与该次示教一致的物理起点和朝向，释放操控台控制权。确认路径净空、双爪空载、有人值守急停后，在对应命令后追加 `--server HOST:PORT --execute-empty`。每次只回放一条路线。底盘测试仍使用 X1Runtime，退出码 2 表示无法确认停稳，需现场核实。

回放以当前底盘为原点，保留平移约 4 cm 或转向约 4° 的路点及终点，通过 X1 的里程计导航接口整段发送。速度由导航器决定，示教时的等待时间不会复现。默认到位条件为位置误差 ≤ 3 cm、朝向误差 ≤ 3°、运动和导航标志均为假。执行中偏离路点超过 12 cm、10 秒未检测到进展或总超时 180 秒会中止。以上参数待现场验证。

此流程不使用视觉重新定位托盘，也不检测动态障碍物。起点偏差和里程计漂移会影响实际停靠位置。模拟只验证坐标变换和控制流程。真机的导航方向、轨迹跟随和停靠精度尚未验证。

### 自动回放的多轮往返记录

真机回放自动保存到 `grab_and_move/test/runs/`，每段独立一个 JSON 文件。离线模拟不写入实验记录。两次命令单独执行，确认去程停稳并核实回程起点后再运行回程。将 `HOST:PORT` 换为现场 SDK 地址。

```bash
.venv/bin/python -m grab_and_move.test.live_move to_tray_2 --server HOST:PORT --execute-empty --round 1 --measure
.venv/bin/python -m grab_and_move.test.live_move return_home --server HOST:PORT --execute-empty --round 1 --measure
.venv/bin/python -m grab_and_move.tools.move_log
```

同一轮使用相同的 `--round` 编号。下一轮改为 2、3 等。不同实验组可在三条命令中使用相同的 `--log-dir` 路径来隔离记录。

在两个托盘前分别标记标准底盘中心和朝向。加 `--measure` 后，控制会话退出、现场确认停稳后，按目标朝向测量并输入三个数。前、左、逆时针为正，单位依次为厘米、厘米、度。例如 `2 -1 3` 表示偏前 2 cm、偏右 1 cm、逆时针偏 3°。回车可以跳过，缺测值不参与地面误差统计。先记录再人工调整。

单段里程计误差比较本次起点坐标系内的实测终点与示教目标。汇总还会对相邻、同轮且到位的去程和回程计算往返首尾偏差及中间交接偏差，前提是中途没有重置里程计。首尾偏差包含示教路线本身未闭合的部分。程序到位与退出时的停稳确认分开记录。

## 倒液姿态

目标为绝对关节角，单位为度。无论哪只手持瓶，两臂都调整到各自目标。

| 机械臂 | J1 | J2 | J3 | J4 | J5 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 左臂 | -3.9 | 125.7 | -73.7 | -58.8 | 0.2 | 22.9 |
| 右臂 | 25.3231 | 119.6064 | -116.6842 | 21.6493 | 16.5785 | -6.4369 |

上表为左臂持瓶时的关节目标。右臂目标采用[无盖空瓶视觉参考](calibration/pour/reference.json)的实测关节角，表中保留四位小数。左臂仍使用原准备目标。

右臂持瓶时交换持瓶臂和观察臂角色，镜像时 J1、J5、J6 取反，J2–J4 保持。右臂目标为 `(3.9, 125.7, -73.7, -58.8, -0.2, -22.9)°`。这组镜像位姿尚未经过真机验证。

[prepare_pour_pose](prepare_pour.py) 使用独立的 HTTP 会话。调用前先释放网页或其他程序的控制权。函数通过 8088 的 `/api/control/acquire` 申请控制权，轮询时维持心跳，退出时释放控制权。它不接受 `runtime.grasp()` 返回的设备视图，不连接 SDK，也不启动 X1Runtime 或 SupervisedSession。

```python
from grab_and_move import prepare_pour_pose

# 已人工确认左爪夹稳、另一爪空载、底盘停稳、路径净空且有人值守急停
prepare_pour_pose("192.168.31.125:8088", held="left")
```

通过 `POST /api/joints` **先持瓶臂、后观察臂**（空载时先左臂），每臂提交六关节绝对目标，速度 **5°/s**。接口使用弧度和弧度每秒。单臂超时根据启动前的最大关节角差除以 5°/s，再加 10 秒。第一臂任务进度达到 `1.0` 且无异常时立即提交第二臂，即使控制台仍显示 `running`。若控制台此时明确拒绝第二臂请求并返回 HTTP 409，仅在第一臂任务转为 `succeeded` 后再次提交一次。第二臂任务进度达到 `1.0` 后返回。关节角误差仅用于诊断，后续由倒液模块微调。

本流程不读 `motion.is_moving`，不据此推断底盘是否静止。保留控制台驾驶状态、导航、故障、急停、控制权和持瓶反馈检查。任务被替换、取消、超时或持瓶与健康反馈失效时中止，已接管时请求 `/api/stop`。发送结果不明确时不重发。进度达到 100% 不代表关节角已达标或整机已停稳。现场仍需关注底盘和夹持情况，程序没有碰撞检测，不自动回原位。

## 单独测试倒液姿态

在仓库根目录运行 [live_prepare.py](test/live_prepare.py)，默认只读，不申请控制权。可写 `HOST`、`HOST:8088`，旧命令的 `HOST:50051` 也会使用 8088。可用 `--console-port` 覆盖端口。

```bash
.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088
```

确认底盘停稳、两臂及瓶子全程无障碍、有人值守急停并已释放网页控制权后，按实际情况二选一。空爪测试需人工确认双爪空载，报告持物时会中止。

```bash
.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088 --execute-empty
```

人工持瓶时确认指定侧夹稳、另一侧空载。参数可用 `left` 或 `right`，不发送夹爪开合指令。

```bash
.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088 --execute-held left
```

单测脚本启用 `wait_for_success=True`，每臂达到 100% 且返回 `succeeded` 后才切换或释放控制权。接管后和运动时持续监测持瓶爪开度，要求至少 0.10 rad 且距全开限位超过 0.10 rad。优先读取控制台限位，缺少限位时沿用现场全开值 1.526 rad。持物标志整机共用，明确报告未持物或丢失已有信号会中止。标志从开始就未知时，依赖人工确认和开度监测，无法发现开度不变的滑落。传入 `HeldBottle` 仅说明已完成抓瓶，不代表传感器曾报告持物。总控在去程、倾倒和返程共用本轮持物信号历史。脚本不验证瓶身是否直立，不执行实际倾倒。退出码 0 表示只读查询成功或双臂任务均成功，1 表示失败，130 表示手动中断。

## 与总控的分工

- 抓取阶段由 `grasp_factory` 创建的控制器依次调用 `pick_bottle`、`prepare_move`、`move_base`、`finish_move` 和 `prepare_pour_pose`。随后控制器需单独采集新观测、验证直立持瓶和交接几何并生成 `HoldReport`。总控的 [GraspAdapter](../controller/adapters/grasp.py) 校验报告并生成 `PourReady`。
- 出液对准、倾倒和回正由 `pouring/` 负责，详见[交接协议](../docs/interfaces.md)。
- 归位阶段由 `reset_factory` 创建的控制器复核交接状态，依次调用 `prepare_move`、返程 `move_base`、`finish_move` 和 `place_bottle`。

上述接入流程待实现。倒液姿态调整需单独安排控制权交接，不能与总控会话同时持有控制权。跨阶段只保存抓取记录等数据，不复用旧设备权限。动作失败时抛出异常，调用方停止后续动作并向总控报告失败。

视觉抓瓶保留首帧原瓶位和像素，`original_bottom_odom_m` 为 `None`。放瓶从 `HeldBottle.initial_detection.position` 或去程日志读取原瓶位，按当前四图和对应标定规划。抓取时的记录不能替代交接时在 `chassis_base_link` 下重新测量的瓶口和量筒口坐标。
