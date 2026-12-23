# 公共机器人接口

使用 Python 3.10+ 标准库即可运行 [MockRobot](mock.py)、[ControlManager](control.py) 和离线示例。运行目录为仓库根目录。[离线总控](../controller/adapters/mock.py)与单模块示例均使用 `MockRobot`。每次完整任务创建一个新会话。

```bash
python -m controller.run --color blue --target-ml 40
python -m controller.examples.robot_task
```

## 单模块联调

每个入口单独启动，均不依赖前一个命令生成的文件。无需机器人、手机或模型服务。

| 运行命令 | 模块输入 | 预期结果 |
| --- | --- | --- |
| `python -m controller.examples.robot_grasp` | [模拟观测和模型选臂](../controller/examples/robot_grasp.py) | 闭合左爪，借助合成的试提和测量数据通过 `GraspAdapter` 校验，进入 `pour` |
| `python -m controller.examples.robot_pour` | [已交接的持瓶状态和读数序列](../controller/examples/robot_pour.py) | 执行两轮倾斜和回正，遮挡后补读到 40 mL，进入 `reset` |
| `python -m controller.examples.robot_reset` | [已回正的持瓶状态](../controller/examples/robot_reset.py) | 核实固定的模拟放置位姿，开爪并结束会话 |

### 替换为自己的模块

[接入清单](../docs/execution-handoff.md#执行层接入清单)列出分工和验收条件。保留公共协议和离线示例，在各自模块的联调入口替换示例对象。

- 抓取模块从 `MockRobot().grasp()` 取得设备接口。将该接口与 `MockProvider` 注入后端，再用 `GraspAdapter(backend).run(task, StageSession(devices))` 验证结果。示例的 `hold`、试提通过和几何均为预设条件，实际抓取仍需独立核实。
- 倾倒模块从 [prepare_pour()](../controller/examples/module_fixtures.py) 取得运行时、倾倒设备接口和 `PourReady`。可替换 `DemoPour` 与 [TrajectoryExecutor](../controller/examples/trajectory_executor.py)，沿用 `sample_reader()`，或传入自己的读数序列。原有 `DemoPour` 仅接收仓库内两种模拟执行器。
- 归位模块用 `prepare_reset()` 直接取得运行时、归位设备接口和原交接快照。它不运行倾倒策略。示例假定已到放置点，实际归位规划与放置确认需由归位模块完成。
- [跨模块测试](../controller/tests/test_robot_examples.py)演示同一会话内的完整交接、暂停后重新绑定和补读，也提供旧模型回复、错交接及偏离放置点的反例。

以下示例可直接检查暂停和恢复。只有组装方保留 `runtime`，业务模块只接收当前阶段对象。

```python
from controller.examples.module_fixtures import prepare_pour

runtime, pour, ready = prepare_pour()
paused = runtime.pause()
assert paused.handoff_id == ready.robot.handoff_id
assert paused.get_state(timeout_s=1).base.is_moving is False
resumed = runtime.resume()
assert resumed is not pour
assert resumed.session_id == pour.session_id
assert runtime.stop(reason="example_complete").confirmed
```

### 运行规则与模拟范围

1. 按 `grasp() → handoff(...) → reset() → finish()` 移交控制。倾倒可经 `pause()` 转入 `resume()` 或直接 `reset()`。每次切换撤销旧对象及其请求。模拟动作下发前复查整机健康、各设备停稳和底盘未导航。单瓶抓取闭爪前要求双爪均无接触。模拟交接要求本次采集、指定侧夹爪接触、整机停稳及工具局部 +Z 轴竖直。任务侧另行验证交接数据。模拟归位结束要求持瓶侧已释放。
2. [样例工厂](fixtures.py)提供双臂状态和 2×2 合成帧，来源为 `head_rgb`、`head_depth`、`left_wrist_rgb` 和 `right_wrist_rgb`。可向 `MockRobot(initial=..., frames=...)` 传入自定义数据。每次采集分配唯一编号，按模拟时钟重采样。缺少必需帧时不发布，缺少可选帧时返回警告。
3. 从新观测创建一次性上下文。预检不消耗请求，正式提交会消耗。下发后重新采集才能进行下一次运动。模拟器只更新终点，轨迹时间用于预算检查，不实际等待。关节和工具位姿分别记录，改变其中一个不会推算另一个。升降和底盘也不联动更新场景。模拟器不提供正逆运动学、路径碰撞、夹持力、液流或硬件安全验证。
4. 测试可注入 `clock` 控制时限，使用 `on_dispatch` 在模拟下发与完成之间插入停止、并发请求或异常。回调在调用线程中运行，应自行限制等待时间。传入 `unconfirmed=("right_arm",)` 可模拟右臂停止未确认。管理侧重复停止返回原记录，阶段接口将未确认转换为 `StopUnconfirmed`。

## 连接、控制租约与停止的离线验证

[SupervisedSession](supervision.py) 供执行层管理连接和监督线程。现阶段通过 [FakeSDK](tests/test_supervision.py) 验证，尚未接入机器人厂商 SDK 或 `controller.run`。它实现管理侧的 `RobotRuntime`，完整的 `StagedRuntime` 后端仍需提供设备接口、阶段交接和现场校验。

```bash
python3 -m unittest robot.tests.test_supervision -v
```

1. 组装方为一次会话注入 `SessionBackend` 和 `SupervisionLimits`。进入上下文建立只读连接，核对本会话反馈、设备健康、整机停稳和空爪。只读退出只关闭连接。执行前显式调用一次 `acquire()`，冲突时不接管。取得租约后重新核对心跳和反馈，再返回本会话唯一的 `ControlManager`。阶段切换沿用它，不重连。
2. 心跳、反馈采集与超时检查独立运行。反馈按主机单调时钟检查最早设备采样时间，拒绝过期、未来时间和重复序号。仅在执行期间允许当前设备报告运动。倾倒与暂停阶段核对持瓶侧接触标记。具体握持稳定性、姿态、轨迹偏差和负载几何仍需接入实测校验。
3. 后端用当前授权和一次性请求调用 `ControlManager.check(..., submit=True)`，通过后完成路径校验。每段调用 `run_step(ctx, enqueue)`。锁内的 `enqueue` 必须立即返回单段动作的 `Future`，不得同步等待 SDK、预排后续轨迹或执行用户回调。等待结果时已释放锁。后端负责在完成反馈核实后调用 `control.complete(ctx)`。校验未通过且尚未下发时也应释放请求。
4. 失去租约、关键反馈异常或动作超时会撤销授权并触发[独立停止](stopping.py)。整机停止并行收集七个设备的证据，共用一次真实单调时钟预算。底盘单独停车的记录只覆盖底盘。未收到证据时不推断停稳。重复整机停止返回同一份 `StopResult`。管理方可调用 `wait_for_stop(timeout_s)` 等待后台停止记录，等待超时返回 `None`。控制故障即使停稳也保留 `FAULT`。
5. 正常完成所有阶段后释放租约并关闭连接。持有租约但未完成时，退出先停止。清理异常保留在 `cleanup_errors`，优先传播原故障。停止未确认且没有原异常时抛出 `StopUnconfirmed`。

各超时值均由组装方显式指定，测试值仅用于离线故障注入。设备适配器必须遵守超时、支持独立停止、核实停止反馈并处理迟到调用。Python 线程无法强制终止阻塞的 SDK 调用。控制台租约、SDK 心跳退出、设备停稳判据及通信中断处置尚待现场验证。

真机数据的健康、停稳与夹持常有未知项。默认接受条件严格；现场组装传入 `SupervisionPolicy(measured_only=True)` 后改为**实测优先**：只拦实测到的坏状态（实测导航、非当前设备的实测运动、开场实测持瓶、持瓶期实测接触丢失），未知一律放行。该政策依赖操作员在场与急停，是部署前提，不替代任何人工监督。

## 离线只读反馈适配

[X1OfflineAdapter](x1_offline.py) 把一次归档的只读采样轮转译成公共 `RobotFeedback`，仅离线使用，不接触 SDK、网络或真机。按关节名提取双臂、夹爪与升降读数，用注入的正运动学计算 `chassis_base_link` 下指垫中心位姿，并校验关节范围与输出。原始告警、未知夹持和采样时间来源全部保留；缺少可信位姿或采样不同步时返回拒绝原因而不生成反馈。不把 idle 推断为静止，也不用模拟健康值填补缺测。`reference_pinch_pose` 镜像实验脚本的运动学链，仅作离线参考，不是标定。

```bash
python3 -m unittest robot.tests.test_x1_offline -v
```

## 真机执行后端

[X1Backend](x1_backend.py) 实现 `SessionBackend` 协议，是监督框架接厂商 SDK 的那一层：连接、实时反馈、控制权、心跳、独立停止与断开。反馈复用离线适配器的翻译与拒绝规则，采样时间用连接时钟的宿主接收时间；拒绝的轮次直接抛错，不拼凑状态。停止只报告诚实证据——请求未发出记为未请求，停稳确认需真机建立判据前保持未知。`X1Connection` 协议与真实 `x2robot` 调用的对应关系写在模块注释里，现场验证前只用假连接测试。现场健康政策经 `AdapterLimits` 显式配置：body 与双夹爪持续 error 用 `benign_component_faults` 放行，升降没有部件健康项用 `accepted_missing_health` 放行，原始报告均保留在告警里。`preflight()` 提供急停、活动错误、部件健康、电量与现场文件清单的离线检查。`X1Backend` 加 `SupervisionPolicy(measured_only=True)` 的完整组合见 `test_x1_backend.py` 的 live 装配测试。

```bash
python3 -m unittest robot.tests.test_x1_backend -v
```

## 真机分阶段运行时

[X1Runtime](x1_runtime.py) 把 `StagedRuntime`/`Robot` 接口装到监督会话上，业务模块用与 `MockRobot` 相同的接口驱动机器人：一个动作就是一次阻塞的 SDK 命令，经 `run_step` 下发与核实。轨迹逐点执行——每点先发关节目标，再按实测关节核对到达（`arrival_tolerance_rad`），未到达即触发会话停止；笛卡尔轨迹用注入的逆运动学（现场装配传组内运动学实现）。夹爪、升降、头部、底盘各有单段命令与到达核对。观测逐路读帧，缺必需帧则整次报错。动作成功只要求"未实测到运动"，与实测优先政策一致。退出未完成的会话会停止机器人，证据未确认时抛出 `StopUnconfirmed`，总控须按现场政策处理。

```bash
python3 -m unittest robot.tests.test_x1_runtime -v
```

## 厂商 SDK 包装层

[X1SdkConnection](x1_sdk.py) 在真机上实现 `X1Connection` 协议：gRPC 只读状态、四路相机帧、控制台租约（HTTP acquire/heartbeat/release，默认 8088 端口）、工作模式切换与各设备命令。接口名全部来自 x2robot 1.1.2 安装包的离线自省、现场只读脚本与组员控制代码；**行为**逐条标注 `[VERIFY]`，属真机验证项（停止只有臂/头的 reset，夹爪/升降/底盘无专用停止、夹爪单位、头部角度单位、底盘相对模式等）。x2robot/grpc/cv2 全部懒加载，模块本身可离线导入；离线测试用假厂商模块钉住调用映射。未获真机授权前不得构建或执行。

```bash
python3 -m unittest robot.tests.test_x1_sdk -v
```

## 选择调用接口

从 [robot.interfaces](interfaces.py) 导入业务模块所需的最小接口，由组装入口注入。实现方可按结构满足协议，无需继承。

| 接口 | 使用方 | 公开能力 |
| --- | --- | --- |
| `RobotView` | 暂停检查 | 会话信息、各设备及整机反馈、采集观测、请求停止 |
| `ArmRobot` | 倾倒执行器 | 继承查询能力，增加动作上下文、机械臂预检和轨迹执行。后端须限制为当前持瓶臂 |
| `Robot` | 抓取、归位 | 增加夹爪、升降、底盘和云台动作。具体允许的动作由阶段和现场条件决定 |
| `RobotRuntime` | 会话管理方、安全监督 | 设备动作状态与独立整机停止接口，返回分设备确认结果 |
| `StagedRuntime` | 总控的 [RuntimeSession](../controller/adapters/runtime_session.py) | 扩展 `RobotRuntime`，管理会话身份、阶段、交接和设备授权 |

这些协议约束调用方可见的方法。后端仍须在下发前验证真实权限、时限、观测和现场反馈。每次切换阶段都会撤销原设备接口，暂停后恢复也需要重新创建执行器。[StageSession](../controller/adapters/stage.py) 通过 `RobotView.confirms_observation()` 核对最新帧的授权代次，兼容旧的 `publish_observation` 方法，设备协议不允许任务模块直接发布帧。

## 离线构造轨迹

在仓库根目录可运行以下 Python 示例。两个点使用相同姿态表示保持，时间从轨迹起点计算。

```python
from robot.mock import MockRobot
from robot.trajectory import JointPoint, JointTrajectory

runtime = MockRobot()
robot = runtime.grasp()
obs = robot.get_observation(required=(), timeout_s=1)
ctx = robot.create_action_context(
    observation_id=obs.observation_id, capture_seq=obs.capture_seq, timeout_s=5,
)
angles = obs.state.arms["left"].positions_rad
path = JointTrajectory("left", (JointPoint(0, angles), JointPoint(0.5, angles)))
assert robot.arm.validate_trajectory(path, context=ctx).valid
result = robot.arm.execute_trajectory(path, context=ctx)
assert result.status == "SUCCEEDED"
```

实际调用时，从 [Observation](feedback.py) 保留 `observation_id` 和 `capture_seq`，再由阶段接口签发 [ActionContext](types.py)。上下文在规划前取得，预检与提交共用一次请求。结构合法的上下文没有独立授权效力。具体顺序见[运动接口](../docs/module-boundaries.md#运动接口)。

## 数据约定

- [类型与坐标](types.py)中，`Pose` 表示指垫中心在 `chassis_base_link` 下的位姿。关节角使用 rad，位置使用 m。瓶身倾角的度数换算留在倾倒模块。
- [轨迹](trajectory.py)使用元组固定点序列，支持关节和笛卡尔两种路径。设备能力、起点误差和全程约束需执行后端检查。
- [反馈与观测](feedback.py)使用不可变快照。设备状态中的 `sampled_at_s`、`is_moving`、`health` 需以具名参数传入。传感器帧保留源时钟和时间来源，`data` 为紧密排列的只读字节。RGB 使用 `rgb8` 和 `(H, W, 3)`，米制深度使用 `depth_f32le_m` 和 `(H, W)`。其他传感器的格式与校验由对应后端声明。
- [执行结果](results.py)区分成功、拒绝、中断和未知。失败携带 `Failure(code, reason)`。同步动作成功要求健康、已停稳的设备反馈。整机停止结果必须列出七个设备，缺失确认写为 `DeviceStop(requested=..., confirmed=None, error=...)`。底盘单独停止的 `scope` 为 `base`。
- [异常](errors.py)用于状态读取、观测采集和连接失败等情况。已提交的动作若无法核实结果，后端应保留请求编号并报告 `UNKNOWN`。旧会话停止接口通过 `StopUnconfirmed` 上报未确认的停止。

## 离线测试

```bash
python -m unittest discover -s robot/tests -v
python -m unittest discover -s controller/tests -v
```

更多设计与迁移细节见[架构规范](../docs/module-boundaries.md#兼容性审查)。

## 试验中的地图定位与底盘速度接口

[base_velocity.py](base_velocity.py) 提供两种适配器。`X1Runtime` 的 `base.follow_velocity` 在已有控制会话内绑定 `connection.velocity_base("sdk", check=check)`，用于 `move_base` 的标准地图路线。控制台驾驶保留给对比测试，失败时不会换通道重发。会话采样核对健康、充电、故障、避障、双臂状态和夹持反馈，每阶段发零速后复核停稳。速度更新中断 250 ms 时独立监测线程请求停止会话。

| kind | 地图位姿读取 | 速度控制 |
| --- | --- | --- |
| `sdk` | gRPC `get_pose_stream` 读取一帧 | 保存原模式，切换并核对 VELOCITY，以 `set_velocity` 发送 vel_x、vel_y=0 和 vel_yaw |
| `console` | HTTP `/api/rpc` 采样 `ChassisController/GetPoseStream` | `/api/drive/enable`、`/api/drive` 的 x 和 yaw、`/api/drive/disable` |

两版共用已有控制台租约和状态检查。控制台适配器自身只使用 HTTP，现有 X1 连接的初始化和申请租约仍使用 SDK。上层传入的 `check()` 必须在会话无效、超时、内置规划器仍在运行、载荷或安全反馈异常时抛错。上层还需核实地图身份与初始停稳状态，维护心跳并提供独立停止和丢指令保护。

`velocity_mode()` 作用域内，`get_map_pose()` 返回带设备时间戳的米、弧度位姿，`set_base_velocity(v, w)` 每条非零指令消耗一帧新定位。检查地图帧名、递增时间戳、四元数、控制台设备时间和本地耗时。200 ms 的有效期用于拒绝过期输入，不能自动撤销已发出的速度。定位异常或命令失败应立即退出作用域，不能忽略错误继续执行。`stop_base()` 请求零速，退出时也会请求零速。停车是否成功需独立实测确认。

现场待验证项包括控制台 RPC 流采样的响应结构、同时发送 x 和 yaw、SDK 位置规划器状态、最小有效速度、连续反馈频率、断链停车和模式恢复。离线测试使用注入的假连接，不接触硬件。
