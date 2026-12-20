# 抓取、转运与归位联调

新版总控使用同一机器人会话，依次授权抓取、倾倒和归位。**当前只支持模拟机器人**。从仓库根目录运行下列命令。独立 X1 实验另见 [现场手册](../tasks/gpt.md)，它单独管理 SDK 和租约，不能与总控同时控制设备。

## 离线跑通一次任务

使用 Python 3.11 和已有的 `exp/.venv`。新环境可先运行 `python3.11 -m venv exp/.venv`。已有依赖时跳过安装。示例和测试不需要 API 密钥、手机或机器人。

```bash
exp/.venv/bin/python -m pip install numpy scipy opencv-python PyYAML "jsonschema>=4.18,<5"
exp/.venv/bin/python -m exp.staged.demo
exp/.venv/bin/python -m unittest exp.staged.test_cycle exp.staged.test_recovery exp.staged.test_astra -v
```

示例默认取蓝瓶、倒至 40 mL 并放回原位。输出应包含 `finished`、`40.0 ml` 和 `reset=True`。[demo.py](demo.py) 提供模拟桌面、2×2 占位图、预设动作和示例读数。默认 `controller.run` 仍运行公共示例。

## 总控接入

推荐从 [integration.py](integration.py) 的 `build_controller` 接入。每次任务新建一个 `Transfer` 和一个总控。以下代码可从仓库根目录离线运行。

```python
from controller.examples.module_fixtures import sample_reader
from controller.types import Task
from exp.staged.demo import mock_transfer
from exp.staged.integration import build_controller
from robot.mock import MockRobot

task = Task("blue", 40)
transfer = mock_transfer(color=task.color)
controller = build_controller(MockRobot(), transfer, reader=sample_reader())
result = controller.run(task, initial_volume_ml=0)
assert result.success and result.reset.success, result.error
```

已有 `TaskController` 组装代码时，使用下表的三个工厂。倾倒配套使用 [ArmRobotPourExecutor](../../pouring/arm_executor.py) 和 [AdaptivePourController](../../pouring/integration.py)。公共 [Python 协议](../../controller/interfaces.py) 与 [交接字段](../../docs/interfaces.md#交接字段) 保持不变。

| 传给总控的参数 | 总控调用 | 交付内容 |
| --- | --- | --- |
| `grasp_factory=transfer.grasp_factory` | `grasp_factory(devices).run(task, stage)` | 抓取转运后返回 `GraspResult`。成功时 `ready` 为原始 `PourReady` |
| `hold_factory=PausedHoldMonitor` | `hold_factory(view, ready).get_state()` | 从暂停阶段的只读 `RobotView` 返回持瓶臂的 `PourState`。类定义在 [integration.py](integration.py) |
| `reset_factory=transfer.reset_factory` | `reset_factory(devices, ready).run(stage)` | 归位后返回 `ResetResult`。失败时查看 `error` |

抓取与归位必须共用同一个 [Transfer](cycle.py)。它保留原瓶底的里程计坐标、夹爪开度、会话编号和交接帧编号。总控负责切换阶段，归位时传入原 `PourReady` 和新授权的设备。不要复用旧设备或重新创建 `Transfer`，否则无法核对原瓶位。

### 两次交接

1. **抓取交给倾倒**。从已对齐的源托盘前、空爪状态开始。斜抓和桌面水平重抓都核对夹爪接触、试提位移和瓶盖高度变化。转运沿实测路点进行。`hold` 停车后重新采集观测，核对瓶色、夹持、直立、瓶口和量筒口。后端返回 `HoldReport` 或 `GraspFailure`，公共 `GraspAdapter` 分配交接编号。
2. **倾倒交给归位**。倾倒模块负责对准、倾倒及回正，结束时回到交接区域。归位用最新观测复核同一只手、夹持和姿态。瓶口与量筒口各自相对交接坐标的偏差、量筒半径变化均不得超过 `transfer.position_tol_m`。同时复核瓶身与量筒的间隙、瓶口高度差。返回原托盘后检查支撑与占用，放瓶、松爪、退让并重新定位目标瓶。

瓶口和量筒口坐标以 `chassis_base_link` 为基准，单位为米。TCP 表示指垫中心，`axis_local` 表示夹爪局部坐标系中从瓶底指向瓶口的单位向量。原瓶位、暂放点和路线以同一里程计原点为基准，路点格式为 `[x_m, y_m, yaw_rad]`。现场测量见 [site.example.yaml](../configs/site.example.yaml)，间隙和高度差见 [experiment.yaml](../configs/experiment.yaml)。示例数值仅适用于模拟。

去程、返程都在升降柱升高前对准 `transport_tcp_m`。固定关节升降时，机身坐标系中的指垫中心随升降柱等量移动。行驶前按实测升降差修正目标高度，仍要求升降柱在 0.50 m 上下 5 mm 内、指垫中心与修正目标的距离不超过 10 mm。

### 暂停与恢复

正式测试（`--scenario test`）首次收到读数服务的 `error` 即上报总控中止，不会用后续正常读数掩盖断连。短时遮挡（`unreadable`）仍可保持直立补读。实验模式保留有限重试，提供 `operator` 回调时，液量无法确认可进入暂停。

每次检查从 `ready.arm` 指定的左臂或右臂读取夹爪反馈，用当前 TCP 姿态和 `axis_local` 计算瓶身倾角，沿用倾倒执行器的回正容差。暂停期间不申请运动权限。

- `check` 重新确认会话、交接、停稳、夹持和直立状态。
- `resume` 复核后重新绑定倾倒执行器，先补读再决定是否继续，保留累计倾倒次数。
- `finish` 复核后直接归位。用 `result.completed` 和 `result.goal_reached` 分别判断收尾与液量达标。
- `abort` 中止任务。正式测试模式或无操作员时，读数无法确认由总控中止。

[观测处理](motion.py)对缺帧最多补采两次，不重发动作。放置区稀疏深度冲突需两帧不同的有效背景证据才能消除。夹持丢失、错帧、错误目标或姿态异常不会按缺帧处理。

## GPT-6.3 Astra 与相机输入

显式指定 `--gpt` 会调用真实 API，按用量计费。先在环境变量中设置 `OPENAI_API_KEY`。该命令仍使用模拟设备、桌面和占位图。需要实验暂停交互时加 `--interactive`。

```bash
exp/.venv/bin/python -m controller.run --gpt --color blue --target-ml 40
```

[AstraProvider](planning.py) 使用 `gpt-6.3-astra`，缺少密钥或请求失败时不会切换到预设回复。抓取和转运共用一次模型会话，归位新建模型会话。每阶段最多 80 轮，每轮规划限 30 秒。模型在当前允许的动作、路线和范围内选择动作，也可请求补看或停止。程序核对回复编号、观测有效性和执行反馈，倾倒由独立策略负责。

使用标定图像时，替换上例中的 `mock_transfer`，同时由执行层提供对应的观测。以下为组装片段。

```python
from exp.staged.cycle import Transfer

transfer = Transfer.astra(site, settings, calibration_id, calibration=calibration_dir)
```

[相机适配器](observations.py) 要求同一帧的头部 `rgb8`、`depth_f32le_m` 和设备反馈，标定编号必须一致。模型接收头部及可用腕部彩色图、上一轮动作与前后状态、前一张头部图。试提确认还发送闭爪前图。原始深度、标定、设备权限和文件路径留在本地，请求设为 `store=false`。

## 历史回放与验证边界

以下命令依赖本地实验数据及对应相机标定，仓库不分发这些文件。

```bash
exp/.venv/bin/python -m exp.diagnostics.replay_staged
(cd exp && .venv/bin/python -m diagnostics.replay_clearance --preview data/experiments/20261214-140529-green/environment-recheck.json)
```

- [四色定位](../diagnostics/replay_staged.py)把历史图像和状态转换为公共观测并重新选瓶。差异以旧拟合为基准，不能用于判断绝对定位精度。
- [线缆回放](../diagnostics/replay_clearance.py)复核历史深度和接近轨迹。假设开爪的间隙冲突单独报告。
- [流程测试](test_cycle.py)、[暂停测试](test_recovery.py)和 [API 接口测试](test_astra.py)覆盖模拟任务和异常。API 回复在发出 HTTP 请求前替换。缺少本地记录时，归档相机用例会跳过。
- 公共执行层尚无真机版 `StagedRuntime`。实机运动学、整段路径净空、控制租约、停止确认和两次交接容差仍需联合验证。
