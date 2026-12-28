# 取瓶量液 · 公共接口约定

[系统架构与公共接口规范](module-boundaries.md) · [离线总控](architecture.md#离线总控) · [Python 接口](../controller/interfaces.py) · [数据类型](../controller/types.py)

本文对应离线总控和模拟实现。设备接口和分阶段授权见[公共机器人接口](../robot/README.md)，真机接入差异见[兼容性审查](module-boundaries.md#兼容性审查)。

从仓库根目录运行，基础示例使用 Python 3.10+ 标准库。模块按 `typing.Protocol` 的方法签名实现，无需继承。总控使用不可变的 `dataclass` 传递任务与结果。修改签名或字段时同步更新示例和测试。

各模块可在构造时接收 `ModelProvider`，自行提供提示词、观测图片和输出格式。模型调用与机器人控制会话独立，详见[模型服务接入](model-provider.md)。完整运行模型协议和 Schema 测试需要安装其中列出的可选依赖。

```bash
python -m controller.examples.robot_task
python -m controller.examples.grasp_example
python -m controller.examples.grasp_handoff_example
python -m controller.examples.volume_example
python -m controller.examples.pour_example
python -m unittest discover -s controller/tests -v
```

倾倒示例从已知空筒开始。第一次读到 28.5 mL，第二次回正后读数被遮挡，保持竖直补读得到 40 mL。预期结果为 `PourResult(True, 40.0, 40.0, 2)`。示例使用固定输入、零模拟等待时间和精确命中判断，角度、速度和判断条件仅供演示。

## 1. 总控调用方式

```python
from controller.adapters.mock import build_adaptive_controller
from controller.types import Task

task = Task(color="blue", target_ml=40.0)
controller = build_adaptive_controller([{"status": "ok", "volume_ml": 40.0}])
result = controller.run(task, initial_volume_ml=0.0)
assert result.success
```

[build_adaptive_controller](../controller/adapters/mock.py) 为总控组装模拟任务，使用 `AdaptivePourController` 和 `ArmRobotPourExecutor`。默认根据液量分档倾倒，联调试流时可以传入 `aligner=ExecutorFlowAligner(...)`。同文件的 `build_mock_controller()` 保留 `DemoPour` 和 `TrajectoryExecutor`，供总控独立测试使用。

直接构造 `TaskController` 时，传入 `robot=RuntimeSession(runtime)`、`pour`、`reader` 和以下四个工厂。总控在取得对应阶段的设备接口后才调用工厂。构造期间不得发出动作。

| 工厂 | 返回接口 | 创建时机 |
| --- | --- | --- |
| `grasp_factory(devices: Robot)` | `GraspController` | 初始化通过，进入抓取 |
| `executor_factory(devices: ArmRobot, ready)` | `PourExecutor` | 接受交接或从暂停恢复 |
| `hold_factory(view: RobotView, ready)` | `HoldMonitor` | 进入暂停，仅提供 `ready` 和 `get_state()` |
| `reset_factory(devices: Robot, ready)` | `ResetController` | 核实持瓶状态后转入归位 |

| 接口 | 同步调用 | 返回 |
| --- | --- | --- |
| 抓取转运 | `grasp.run(task, robot)` | `GraspResult(success, ready, error)` |
| 定量倾倒 | `pour.run(task, ready, executor, reader)` | `PourResult(success, target_ml, measured_ml, attempts, error, issue, last_known_ml)` |
| 暂停后补读（可选） | `pour.resume_from_hold(task, ready, executor, reader, previous)` | `PourResult` |
| 倾倒执行 | `executor.tilt_to(angle_deg, speed_deg_s)`、`executor.return_upright()` | `MotionResult(success, state, error)` |
| 状态反馈 | `executor.get_state()` | `PourState(angle_deg, upright, grip_verified, base_stopped)` |
| 液面读数 | `reader.read()` | `VolumeReading(status, volume_ml, reason)` |
| 收尾归位 | `reset.run(robot)` | `ResetResult(success, error)` |

- 完整模拟任务在创建抓取模块前读取设备反馈，要求会话一致、设备健康、无在途动作、所有设备停稳、底盘未导航、双爪接触状态均为 `NONE`。反馈缺失或状态未知时拒绝启动。独立倾倒和归位示例可以直接使用已持瓶样例。
- `Task.color` 取 `red / green / blue / yellow`，`target_ml` 为量筒最终目标体积，必须为有限正数。总控还须检查现场量程和初始液量。
- 抓取和归位的 `run` 方法分别接收本阶段的 [StageSession](../controller/adapters/stage.py)。两者共享会话编号，切换阶段后旧接口失效。设备采集时发布观测，`publish_observation()` 仅核对来源。阶段切换由总控管理，详见[共享会话与执行层交接](execution-handoff.md)。
- 各模块可以在构造时接收 `TaskLog.progress` 回调，用字符串上报抓取、悬停、回正等进度，方法签名为 `Callable[[str], None]`。总控按当前阶段记录消息，阶段切换仍由执行结果决定。
- 动作结果均使用 `success` 和 `error`。成功时 `error=None`，失败时提供非空原因。执行状态不明时可返回失败或抛出异常，由总控中止正常流程。调用方必须检查结果，不能因函数返回就假定动作完成。
- 单位统一为 m、s、mL、deg、deg/s。底层关节角沿用 rad。三维坐标为 `(x, y, z)` 元组，使用 `chassis_base_link`。唯一例外是夹爪局部向量 `axis_local`。

## 2. 抓取转运完成后的交接状态 `PourReady`

### 抓取后端接入

总控调用 [`GraspAdapter.run(task, robot)`](../controller/adapters/grasp.py)。适配器向后端传递瓶色和抓取阶段的会话接口，调用一次 `grasp_and_transfer(color=task.color, robot=robot)`。后端负责选瓶、抓取、转运和悬停，可以在内部多轮调用规划器。交接后停止下发动作，保持夹持和会话连接。

```python
from controller.adapters.grasp import GraspAdapter
from controller.adapters.stage import StageSession
from controller.examples.robot_grasp import ExampleGrasp, mock_selection
from controller.models import MockProvider
from controller.types import Task
from robot.mock import MockRobot

runtime = MockRobot()
devices = runtime.grasp()
model = MockProvider([mock_selection])
grasp = GraspAdapter(ExampleGrasp(devices, model))
result = grasp.run(Task("blue", 40), StageSession(devices))
assert result.success and result.ready is not None
```

**分阶段联调**使用 [build_controller](../exp/staged/integration.py) 组装。每次任务创建一个 [Transfer](../exp/staged/cycle.py)，将它的 `grasp_factory` 和 `reset_factory` 传给总控。暂停使用 `hold_factory=PausedHoldMonitor`，按 `ready.arm` 读取当前持瓶臂。示例数据、相机输入和恢复测试见[模块接入说明](../exp/staged/README.md)。独立 [X1 回调](../exp/tasks/gpt.md)由实验宿主管理会话。

`HoldReport` 字典沿用原交接字段。分阶段实现直接在内存中组装报告，无需读写请求文件。

1. 发出 `hold` 时，记录当前会话的 `session_id`，将本轮的 `request_id` 和 `context.observation_id` 分别存为 `hold_request_id` 和 `hold_observation_id`。
2. 确认停车反馈后，获取下一次观测，将新的请求上下文和上次反馈放入 `request`。文件式后端可从下一次 `ready` 指向的 `request.json` 读取同样的数据。新请求编号必须变化，`previous.command` 必须对应原来的 `hold` 和请求编号，`previous.executed`、`previous.result.feedback.holding` 必须为真，`previous.result.status` 必须为 `feedback_verified`。
3. 根据新观测补齐 `measurements`。`measurements.observation_id`、`request.context.observation_id`、`robot.observation_id` 必须相同，且与发出 `hold` 时的观测编号不同。

[设备接口示例](../controller/examples/robot_grasp.py)通过 `devices.get_observation()` 采集并发布观测，抓取后端沿用返回的编号。[旧版 MockSession 示例](../controller/examples/grasp_example.py)仍需调用 `robot.publish_observation(context["observation_id"], phase="grasp", handoff_id=None)` 手工发布。

已知失败返回 `{"error": "transfer_blocked"}` 等带非空原因的 `GraspFailure`。适配器将后端报告的失败或交接校验失败转换成 `GraspResult(False, error=...)`。后端须为通信和动作等待设置超时。异常直接交给总控处理，总控请求停止，不重发抓取指令，也不进入倾倒或归位。

`request.environment` 必须与当前会话的 `mock` 或 `live` 模式一致。示例中 `executed=True` 只表示模拟动作已确认。可用 `--fault color`、`--fault stale` 或 `--fault grip` 运行 [grasp_handoff_example](../controller/examples/grasp_handoff_example.py)，查看失败原因和空的 `ready`。

### 交接字段

下表中的 `context` 指 `request.context`，`payload` 指 `context.scene.payload`。后端须显式提供 `measurements` 中的测量值，适配器校验后将坐标数组转为元组，通过 `GraspResult.ready` 返回快照。

| 字段 | 语义及来源 |
| --- | --- |
| `arm` | 取 `payload.arm`，必须为实际的 `left` 或 `right`。若 `context.arm` 指定了机械臂，两者必须一致 |
| `bottle.color` | `measurements.bottle_color` 是实际核实的瓶色，和 `context.target` 都须与任务一致 |
| `bottle.height_m / radius_m / grasp_offset_m` | 对应 `height / radius / offset`，夹持偏移指从瓶底到指垫中心的轴向距离 |
| `bottle.axis_local` | 对应 `axis_local`，从瓶底指向瓶口的单位向量。无滑移时它在夹爪坐标系下固定，世界方向随夹爪转动 |
| `bottle.mouth_xyz_m` | `measurements.mouth_xyz_m` 为瓶口中心，需提供当前观测或经核实的运动学估计 |
| `cylinder.rim_xyz_m / outer_radius_m` | `measurements.rim_xyz_m` 和 `measurements.outer_radius_m` 为量筒口中心和外半径，需补充现场测量或定位结果 |
| `robot.mode / session_id / observation_id` | 当前会话模式、会话编号和交接时的 `context.observation_id`，快照中的编号保持不变 |
| `robot.handoff_id` | 抓取适配器为本次交接生成的唯一编号，抓取后端无需填写。总控接受交接后，会话使用同一编号直至归位完成或停止 |
| `robot.holding / base_stopped` | `context.scene.holding` 为真，`context.robot_status.motion` 下的 `is_moving` 和 `is_navigating` 均为假 |
| `robot.grip_verified / upright` | `payload.trial_verified` 确认试提通过，`measurements.grip_verified` 和 `measurements.upright` 分别记录当前夹持是否稳定、瓶身是否竖直 |
| `preparation` | 仅限 X1 视觉粗调交接。`measurements.preparation` 使用 `J6Preparation` 的子类 `AlignedPreparation`，包含粗调结束时的观测编号、瓶身倾角（度）、持瓶爪开度和持瓶臂六关节读数（弧度）。`approach` 保存同一次粗调结果及 J6 预览 |

若夹持中心位于瓶轴上，瓶口中心可估为 `p + (height_m - grasp_offset_m) * R.apply(axis_local)`。其中 `p, R` 是同帧实测关节和升降位置经 `pinch_pose` 计算出的指垫中心和姿态。偏心夹持或滑移会影响估计，无法核实时返回失败。

[X1 视觉往返](live-controller.md#现场往返装配)在双臂摆姿和持瓶臂粗调完成后交接，此时 `robot.upright` 可以为假。视觉适配器按实际瓶轴、瓶身各段和量筒口检查三维净空。普通交接仍要求直立。视觉往返在暂停、补读和归位交接时核对最近一次粗调的六关节参考位，保留实测瓶身倾角。撤离与回正由归位流程完成。

竖直悬停示例暂用水平侧夹、夹持高度约瓶高的 1/3、瓶身与量筒外壁净距约 0.05 m、瓶口高于量筒口约 0.03 m 作为悬停目标。净距是两个竖直轴的水平距离减去两者外半径。以上目标不代表已对准出水口，也不能代替实际几何、全程净空和可达性检查。

总控核对任务颜色、会话、运行模式、观测新鲜度、现场几何与反馈后，才将同一快照绑定到 `executor.ready`。执行层必须独立核实实时状态及控制权，始终拒绝模拟数据驱动真机。数据类只检查结构和部分数值约束，不能验证传感器或授权。

总控接受交接时，观测编号必须与抓取前不同，并与会话最新编号一致。之后会话中的观测可持续更新，总控按会话、交接编号和阶段核对执行器，并在切换阶段前复查持瓶反馈。离线几何检查要求瓶口高于量筒口、竖直两轴间距大于两者外半径之和。编号比对无法判断观测的实际时延，真机还需执行层验证观测时间、可达性和全程净空。

## 3. 分次倾倒闭环 `PourController.run()`

倾倒动作、反馈和控制阶段的约定见[执行层接口](execution-handoff.md#执行层接口)。

1. 检查 `executor.ready` 与传入交接一致，复核当前状态和初始液量。空筒需独立确认，读数失败不等于 0 mL。
2. 通用 `tilt_to` 请求相对于竖直参考的绝对倾角。X1 视觉往返的内层脉冲执行器使用粗调参考位起算的 J6 相对转角，0° 表示回到该参考位。两者均以朝量筒方向为正。倾倒模块的 `PourExecutor` 负责对准、轨迹设计和瓶口补偿，公共执行模块检查限速、夹持与净空。腕关节增量需要结合运动学换算。具体停留时间和允许范围待实测。
3. 每段执行都读取 `MotionResult`。成功需提供实测 `state`，确认夹持稳定和底盘停稳。`return_upright()` 还需确认 `state.upright`。动作失败或反馈丢失时请求停止，禁止继续倾倒、盲目回正或自动松爪。`stop()` 仅请求停止，不能代替现场急停。
4. 回正确认后按液面模块建议先静置约 2 s，再请求新读数。读数不足时由控制器决定是否继续，需限制轮数和等待时间。超过目标或量程后停止加液。
5. `attempts` 统计已发起的倾倒次数，补读不计入。`measured_ml` 为最后一次倾倒后可信的稳定读数，未知时填 `None`。成功必须有读数、达到约定精度并确认回到参考位。X1 视觉往返仅在配置 `flow_url` 后复核停流。现行总控要求精确命中。停止加液余量与达标判据分别处理，真机阈值待标定，课程评分见[任务说明](../assignment.md)。总控收到结果后再次核实状态，再决定是否进入归位。

### 倾倒未成功时的处理

`PourResult.error` 保存具体原因。可选字段 `issue` 和 `last_known_ml` 默认均为 `None`。只有在完成至少一次倾倒、已回到参考位且动作反馈明确时，倾倒模块才可填写下表中的分类。

| 失败时的 `issue` | 含义 | 总控处理 |
| --- | --- | --- |
| `goal_unreached` | 超量、超出量程或达到次数上限仍不足 | 保留读数，停止加液，核实持瓶状态后归位 |
| `reading_unavailable` | 已回到参考位，无法取得本轮稳定读数 | 先核实会话和持瓶状态，失败则进入 `ERROR`。核实通过后，正式测试终止本次任务，交互实验可暂停等待人工决定 |
| `None` | 动作失败、反馈不明或未分类的失败 | 请求停止，进入 `ERROR`，禁止继续倾倒和归位 |

倾倒模块检测到动作失败时，先保存失败的 `PourResult` 并立即请求停止。若 `executor.stop()` 同时抛出异常，按[模拟倾倒示例](../controller/examples/pour_example.py)抛出 `PourStopError(result, stop_error)`。总控保留原始故障、倾倒结果与停止异常，通过管理接口请求整机停止并核对逐设备反馈。

本轮读数未知时 `measured_ml=None`。前一轮的有效读数可保留在 `last_known_ml`，仅供追溯，不能用于计算本轮补倒量。读数超时与动作超时分别由读数适配器和执行器报告，后者不能标记为 `reading_unavailable`。

在实验场景下，总控可通过 `operator(previous)` 接收 `check`、`resume`、`finish` 或 `abort`。选择继续时，总控重新检查会话、交接和持瓶反馈，调用可选的 `ResumablePour.resume_from_hold()`。实现方必须先取得新读数，再决定是否加液，累计次数沿用 `previous.attempts`。缺少恢复接口时拒绝继续，禁止重新调用 `run()` 代替补读。人工收尾和重开条件见[离线总控](architecture.md#离线总控)。

## 4. 液面读数接口 `VolumeReader`

液面读数适配器将手机相机桥的 [GET /read](../perception/volume/README.md) 响应转换为 `VolumeReading`。`method`、耗时和补焦信息可写入实验日志，无需传入决策接口。

| status | volume_ml | 处理 |
| --- | --- | --- |
| `ok` | 有限数值 | 当前手机桥有效范围 4.0～51.0 mL |
| `below_range` | `None` | 仅知低于量程，当前示例停止加液并报告 `goal_unreached` |
| `above_range` | `None` | 停止加液，报告超量程 |
| `unreadable` | `None` | 保持竖直，有限补读，仍失败则报告 `reading_unavailable` |
| `error` | `None` | 适配器统一报告超时、断连、HTTP 错误或非法响应，保留原因 |

[HttpVolumeReader](../controller/adapters/volume.py) 与[离线示例](../controller/examples/volume_example.py)共用 `decode_read()` 校验读数。每次 `read()` 直连桥接服务发起一次 GET，只有 HTTP 200 且数据有效时才采纳读数。桥接服务可在单次请求内自动补焦。适配器不缓存、不重试，补读由倾倒模块决定。通用装配设置 `retry_read_errors=False`。X1 视觉往返按[五步脚本策略](live-controller.md#现场往返装配)处理空筒试流和有限补读，正式脉冲后允许读数回退。

连接或读取超时返回 `error` 和 `read_timeout`，连接失败返回 `bridge_unavailable` 及异常类型。非 200 响应保留 HTTP 状态码和桥接服务返回的错误原因，例如 `http_503: USB disconnected`。非法读数返回 `invalid_read_response`。以上情况均保留 `volume_ml=None`。

```python
from controller.adapters.mock import build_adaptive_controller
from controller.adapters.volume import HttpVolumeReader

reader = HttpVolumeReader("http://127.0.0.1:8444/read", timeout_s=15)
controller = build_adaptive_controller(reader=reader, settle_s=2.0)
```

构造适配器不会发起采图。单次读数和总控命令见[手机读数联调](architecture.md#手机读数联调)。

## 5. 收尾归位接口 `ResetController.run(robot)`

总控核实回正后将原交接转入 `reset` 阶段，通过 `reset_factory(devices, ready)` 创建 [ResetController](../controller/interfaces.py)。工厂绑定原交接快照和归位阶段的设备接口，总控再调用 `reset.run(stage)`。详见[归位交接约定](module-boundaries.md#倾倒交给归位)和[模拟归位](../controller/examples/robot_reset.py)。

- **调用条件**。倾倒成功、明确报告 `goal_unreached` 或交互实验中选择提前收尾。总控检查倾倒结果与任务一致、执行器仍绑定原交接快照、最新反馈确认瓶身竖直、夹持稳定、底盘停稳。模拟任务要求倾角为 0°，真机容差待标定。
- **模块职责**。归位控制器负责核实控制权和现场条件、规划与执行收尾动作、检查最终反馈。总控不直接发送运动或松爪指令。归位模块保留交接编号至返回，总控收到成功反馈后转入 `finished` 并注销交接。
- **返回结果**。确认归位完成后返回 `ResetResult(True)`。失败时返回带非空原因的结果，例如 `ResetResult(False, error="reset_blocked")`。状态不明时应报告失败或抛出异常。
- **失败处理**。归位失败时，总控保留倾倒结果和已有反馈，请求停止并进入 `ERROR`，不重复调用归位。抓取或交接失败、动作结果未知、任务已终止时禁止调用归位接口。重新开始正式测试前由现场人员恢复初始条件。
