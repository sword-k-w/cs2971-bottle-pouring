# 取瓶量液 · 系统架构与公共接口规范

**适用范围**　第一版完整任务采用单进程、单机器人会话、按阶段授权。本文定义模块之间的依赖、数据与行为约定，供各模块独立开发和联调。**当前可运行的总控仅支持模拟动作。** [默认总控](../controller/adapters/mock.py)与[单模块示例](../robot/README.md#单模块联调)均使用 `MockRobot` 与 `ControlManager`。[会话监督组件](../robot/supervision.py)已通过模拟 SDK 验证租约、反馈时效和停止流程。真机 SDK 后端、轨迹与负载监督尚待接入。

| 要做的事 | 阅读入口 |
| --- | --- |
| 了解运行方式和职责 | [运行架构](#运行架构) · [任务接口](#任务接口) · [两次物理交接](#两次物理交接) |
| 实现公共机器人模块 | [控制权与阶段](#控制权与阶段) · [状态与观测](#状态与观测) · [运动接口](#运动接口) · [安全监督与停止](#安全监督与停止) |
| 接入倾倒和故障处理 | [倾倒闭环](#倾倒闭环) · [结果与恢复](#结果与恢复) |
| 检查已有代码和安排联调 | [兼容性审查](#兼容性审查) · [代码拆分](#代码拆分) · [并行开发与验收](#并行开发与验收) · [待确认项](#待确认项) |

**现行**以 [Python 协议](../controller/interfaces.py)、[数据类型](../controller/types.py)、[状态机](../controller/state_machine.py)及其[测试](../controller/tests/)为准。实测字段的映射见[现行接口约定](interfaces.md)，运行命令见[离线总控](architecture.md#离线总控)。**目标**指新增接口或迁移后的行为。**待确认**的硬件能力、工作空间和阈值不能从模拟值推定。

审查基线为[总控 976166f](https://github.com/sword-k-w/cs2971-bottle-pouring/tree/976166f4e1c43525b7a632876f66278c3591f36d/controller)、[抓取转运 1c4744d](https://github.com/sword-k-w/cs2971-bottle-pouring/tree/1c4744d9a139e9d129174556a4d43cbe332d90af/exp)和[倾倒 0047436](https://github.com/sword-k-w/cs2971-bottle-pouring/tree/00474363e0fea7852a7968429443a5e5d4970384/pouring)。后两份代码来自独立分支，路径按各自版本解释。

## 运行架构

一个 Python 任务主进程运行总控、抓取转运、倾倒、归位和公共机器人执行模块。各模块通过 Python 接口协作。手机相机桥、模型服务和机器人端 SDK 服务独立运行。第一版无需部署额外的机器人执行服务。

```mermaid
flowchart TB
    subgraph TaskProcess[Python 任务主进程]
        T[总控与任务组装] --> G[抓取与转运]
        T --> P[定量倾倒]
        T --> R[归位]
        T -->|管理会话与阶段| X[公共机器人执行模块]
        G -->|观测与动作请求| X
        P -->|倾倒轨迹与反馈| X
        R -->|观测与动作请求| X
        P --> V[VolumeReader]
        G -.-> M[ModelProvider]
        P -.-> M
        R -.-> M
    end
    X --> S[机器人端 SDK 服务]
    V --> C[手机相机桥]
    M --> L[模型服务]
```

实线表示调用关系，虚线表示模块按需请求模型建议。总控创建依赖并传给模块。模型输出经任务模块核对后才能成为候选动作，公共执行模块独立审批。任务模块之间只交换公共数据，不导入彼此的具体实现。

### 模块职责

| 边界 | 提供的能力 | 责任归属 |
| --- | --- | --- |
| 总控与集成 | 任务入口、依赖组装、阶段切换、交接校验、异常分流、日志、公共协议和离线测试 | 王健豪 |
| 机器人执行 | 单一连接、控制租约、实时观测、通用运动学、轨迹校验与执行、停止、实测反馈 | 团队共同维护。首版基于现有实现提取，模块作者负责拆解自己代码中的依赖 |
| 抓取与转运 | 选瓶、抓取、试提、移动至量筒旁，提供可核实的持瓶状态和现场几何 | 李文桢 |
| 倾倒 | 从悬停姿态进入倾倒起始姿态、瓶口对准与补偿、轨迹设计、倾斜、保持、回到粗调参考位、分次决策及补读 | 张恩同 |
| 归位 | 从带预倾的持瓶交接接管，完成撤离、回正、返程和原位放瓶 | 李文桢 |
| 液面读数 | 手机采图、液量识别、状态及失败原因 | 吕佳恒维护读数服务，总控侧维护 HTTP 适配器 |
| 模型服务 | 连接、会话、超时、输出格式校验 | 总控侧维护公共调用框架，各任务模块维护提示词和决策逻辑 |

### 依赖和生命周期

1. **组装**。任务入口创建一个实现 `StagedRuntime` 的执行实例，离线后端为 `MockRobot`。总控持有管理接口，任务模块仅取得本阶段的受限接口。接入真机后由公共执行模块独占 SDK 连接、控制租约和设备驱动。
2. **执行**。主线程同步调用任务模块。执行模块独立维护租约、反馈监测和停止通道，模型等待、手机请求、交互输入均不得阻塞这些职责。执行路径不等待模型决策或人工确认。每个请求有独立时限。
3. **交接**。阶段变化只更换调用权限。保持同一物理连接、会话、持瓶记录和标定版本。关闭模型会话不影响机器人。任务模块不能直接切换阶段、释放租约或关闭连接。
4. **收尾**。归位反馈核实后注销交接，再由入口释放资源。异常时先撤权、请求停止并核实结果。持瓶状态不明时保留可用监测，交由现场人员处置，禁止在清理函数中默认松爪、回正或断开控制。新任务使用新总控和新会话。

[`robot/`](../robot/) 已提供设备类型、观测、接口协议、模拟后端与阶段控制，后续接入运动学、安全监督和 SDK 后端。`controller/` 保留任务协议、模型接口、状态机、工厂和适配器。依赖方向为任务模块 → 公共协议，组装入口 → 具体实现。执行模块不导入抓取、倾倒或总控类型，尤其不解析 `PourReady`、液量或规划器 JSON。总控侧适配器把交接转换为持瓶臂、工具几何和约束。共用的 `Arm`、`Mode`、`SessionPhase`、`Vector3` 在 [robot.types](../robot/types.py) 中定义一次，从 `controller.types` 继续导出，保持已有导入路径。

若 SDK 运行环境不兼容，或进程内无法满足故障隔离要求，再评估独立执行服务。任务侧仍使用相同协议。

## 任务接口

以下均为**现行**同步调用。保留业务调用签名和结果类型，新增能力从组装入口注入。业务模块按结构实现协议，无需继承。任务结果用不可变对象，失败带非空 `error`，异常向总控传播。

| 调用方 | 调用 | 返回与职责 |
| --- | --- | --- |
| 入口 | `TaskController.run(task, *, initial_volume_ml)` | `TaskResult`。每个实例仅运行一次。现行总控检查目标 5～50 mL 和传入的初始量为 0，初始空筒由调用方确认 |
| 总控 | `grasp_factory(devices)`、`grasp.run(task, stage)` | `GraspResult(success, ready, error)`。仅成功时携带 `PourReady` |
| 抓取适配器 | `backend.grasp_and_transfer(color, robot)` | `HoldReport` 或 `GraspFailure`。后端内部完成多轮决策、试提和转运 |
| 总控 | `executor_factory(devices, ready)` | 返回绑定本次交接的 `PourExecutor`。工厂与构造函数无运动副作用 |
| 总控 | `pour.run(task, ready, executor, reader)` | `PourResult`。倾倒模块执行完整闭环 |
| 总控 | `hold_factory(view, ready)` | 返回暂停时使用的只读 `HoldMonitor` |
| 总控 | `pour.resume_from_hold(task, ready, executor, reader, previous)` | 可选 `ResumablePour`。先补读，保留累计次数 |
| 倾倒模块 | `reader.read()` | 一次新的 `VolumeReading(status, volume_ml, reason)` |
| 总控 | `reset_factory(devices, ready)`、`reset.run(stage)` | `ResetResult(success, error)`。归位模块负责核实最终反馈 |

`Task(color, target_ml)` 指定瓶色和量筒最终目标体积。颜色为 `red / green / blue / yellow`。进度回调 `TaskLog.progress(message)` 仅供记录。状态迁移以结构化反馈为准。

### 模型调用

沿用 [ModelProvider](../controller/models/base.py) 的 `create_session()`、`resume_session(session_id)`、`request(session_id, prompt, images=(), output_schema=None, *, timeout_s=60.0)` 和 `close_session(session_id)`。可在构造业务模块时注入同一服务，在各自的推理循环内复用模型会话。详见[模型服务接入](model-provider.md)。

- 任务模块选择观测、提示词和输出格式。模型适配器负责通信和格式校验，业务模块核对请求编号、候选动作与现场条件，公共执行模块独立审批。
- 等待模型前固定来源观测、阶段授权和截止时间。迟到、格式错误或请求不匹配的回复直接丢弃。禁止把旧建议重新绑定到最新观测。模型无权生成控制凭据或直接操作 SDK。
- 抓取后端可保留 `action()`、`tag`、`request.json` 与 `previous` 协议。倾倒和归位只使用公共任务数据，无需解析这些文件。模型会话恢复不恢复机器人控制权。

## 两次物理交接

### 抓取交给倾倒

交接点在量筒旁。机器人底盘停稳，指定颜色的瓶子已通过试提，持瓶臂静止，夹持稳定。普通交接要求瓶身竖直。[X1 视觉往返](live-controller.md#现场往返装配)在双臂摆姿后由持瓶臂完成粗调，再交接实际倾角和 J6 预览，允许瓶身预倾。抓取模块提供可核实的现场几何。倾倒模块负责从这里精确对准、补偿瓶口移动并规划出液轨迹。若必须重新抓取或移动底盘，本次倾倒拒绝启动并上报总控。

1. 抓取后端在 `hold` 后等待下一次 `ready`，提交 `HoldReport(session_id, hold_request_id, hold_observation_id, request, measurements)` 对应的字典。新请求的 `previous` 必须关联原指令并确认动作已执行、反馈已核实、仍在持瓶。
2. [GraspAdapter](../controller/adapters/grasp.py) 核对会话、瓶色、机械臂、试提、底盘、测量与新帧，分配 `handoff_id`，返回不可变快照。字段与来源详见[交接字段](interfaces.md#交接字段)。
3. 总控调用 `RuntimeSession.start_pour(ready)` 检查快照与任务一致，观测是会话最新帧且区别于抓取前的帧。通过后执行层接受交接。总控绑定执行器并复查当前持瓶反馈，才能进入倾倒。构造执行器本身不得触发对准。

| `PourReady` 字段 | 含义 |
| --- | --- |
| `arm` | 实际持瓶侧 `left` 或 `right` |
| `bottle` | `color, height_m, radius_m, grasp_offset_m, mouth_xyz_m, axis_local`。偏移从瓶底沿瓶轴量到夹持中心，局部单位向量从瓶底指向瓶口 |
| `cylinder` | `rim_xyz_m, outer_radius_m`。量筒口中心与外半径 |
| `robot` | `RobotState(mode, session_id, handoff_id, observation_id, holding, base_stopped, grip_verified, upright)`。仅记录交接时刻 |
| `preparation` | 仅 X1 视觉往返使用。粗调结束时的瓶身倾角、持瓶臂关节与夹爪开度，以及同一份粗调结果 |

位置用 `chassis_base_link` 下的米，`axis_local` 在夹爪局部系。X1 视觉交接按当前拟合瓶轴和瓶身包络检查三维净空。直立交接的[几何校验](../controller/validation.py)要求瓶口高于量筒口、两竖直轴水平距离大于两外半径之和。已有示例的间隙和高度仅作规划参考。目标还要核对采集时间、夹持变换、可达性和路径净空。缺失几何或无法核实夹持时拒绝交接。

### 倾倒交给归位

倾倒模块结束时必须能核实同一持瓶臂已回到粗调参考位、夹持稳定、底盘停止且无在途动作。视觉往返允许在这个参考位带预倾暂停或切入 `reset`。若启用相机停流复核，进入 `reset` 前还须确认无流并再次核对最新反馈。普通直立交接仍要求实测直立。归位模块通过新阶段接口读取当前位姿和观测，确认处于可接管范围再动作，撤离与回正由归位流程完成。初始 `PourReady` 不能代替当前位置，倾角为零也不能证明空间位置可接管。

总控通过 `reset_factory(devices, ready)` 绑定归位阶段设备接口和原交接快照，再调用 `reset.run(stage)`。正常收尾、未达标收尾和暂停后提前收尾遵守同一接管条件。若需要先退出倾倒工作区，必须约定可验证的交接范围和负责移动的阶段，未满足条件时拒绝接管。

## 控制权与阶段

### 三层状态

| 层次 | 管理方 | 回答的问题 |
| --- | --- | --- |
| `TaskState`（现行） | 总控 | 当前业务进度及最终结果。成功路径为 `IDLE → INITIALIZING → GRASPING → VALIDATING → POURING → RETURNING → COMPLETED`，另有 `PAUSED / ABORTED / ERROR` |
| `SessionPhase`（现行） | 总控发起，执行模块校验 | 谁可以请求动作。沿用下表六个值 |
| `MotionState`（模拟后端） | 执行模块 | 是否存在待审、执行中或停止中的动作。取 `IDLE / VALIDATING / EXECUTING / STOPPING / FAULT` |

三层状态各有用途。模拟会话创建时已是 `grasp`，总控还在 `IDLE`。初次 `VALIDATING` 跨越 `grasp → pour`，恢复校验则从 `paused` 开始。总控在初始条件和会话检查通过后取得抓取接口。`IDLE` 只说明当前无动作，不能证明有控制权。

### 阶段权限

| 阶段 | 目标权限上限 | 正常迁移及条件 |
| --- | --- | --- |
| `grasp` | 抓取模块可按计划使用机械臂、夹爪、升降、底盘、云台。持瓶转运保持竖直并禁止无条件松爪。X1 摆姿后仅授权持瓶臂做视觉粗调 | 验收交接后 → `pour` |
| `pour` | 倾倒模块仅提交持瓶臂的对准、倾斜、保持和回正轨迹。其余设备只读，底盘保持停止 | 核实回到粗调参考、夹持和停稳后 → `paused`；核实上述条件及已启用的停流复核后可带预倾 → `reset` |
| `paused` | 仅查询状态、采集观测、请求停止。持续监督持瓶状态 | 复核通过后 → `pour` 补读，或 → `reset` 提前收尾 |
| `reset` | 归位模块按收尾计划使用所需设备。松爪前必须验证放置条件 | 收到已核验的归位成功反馈后 → `finished` |
| `finished` | 注销交接，拒绝新动作与新观测 | 终态 |
| `stopped` | 撤权并注销交接，保留停止确认和诊断记录 | 终态，不得直接恢复 |

任一活动阶段均可请求停止。终态仅能新建任务，禁止旧请求复活。各阶段对设备的权限是上限，仍受当前持瓶状态、现场约束与设备能力限制。

### 管理接口与阶段接口

[设备协议](../robot/interfaces.py)区分只读 `RobotView`、持瓶臂可动的 `ArmRobot` 和完整设备接口 `Robot`。`RobotRuntime` 提供管理侧的动作状态查询和整机停止，`StagedRuntime` 增加会话信息和阶段切换接口。

- **总控**。[RuntimeSession](../controller/adapters/runtime_session.py) 实现 `TaskSession`，独占阶段切换权限。总控通过各阶段方法取得设备接口，保留 `transfer(ready, phase)` 以兼容任务协议。
- **执行模块**。[MockRobot](../robot/mock.py) 按阶段分发设备接口。[ControlManager](../robot/control.py) 维护当前阶段、交接、授权代次 `epoch` 和在途请求。真机后端还需独立维护并核实 SDK 控制租约。
- **任务模块**。设备接口在构造时注入。抓取和归位的 `run` 方法接收 [StageSession](../controller/adapters/stage.py)，通过 `RobotSession` 读取会话标识、查询阶段和请求停止。`publish_observation` 仅核对本阶段已采集的最新帧，拒绝任意编号。独立示例中的 `MockSession` 仍使用手动发布。
- **切换** 只在无在途动作、反馈可信时原子撤销旧权限并递增 `epoch`，再签发新阶段接口。暂停和恢复均换代，即使回到同一个 `pour` 也要重建执行器。旧对象禁止自动读取新授权。停止、断连或租约丢失立即撤权，停止确认不依赖普通动作权限。
- **暂停恢复** 进入 `paused` 时工厂创建只读绑定，供 `check`、`resume` 或 `finish` 复核。恢复时重新绑定 `pour` 执行器并传入 `previous`，保留策略进度。提前归位从只读绑定直接转入 `reset`。失效对象的动作和迟到的观测发布均被拒绝。停止通道仅作用于对应会话，旧会话不能停止新任务。

### 身份与时效

| 标识 | 来源和有效期 |
| --- | --- |
| `session_id` | 机器人会话创建时分配。贯穿一次任务，断连重开时更换 |
| `handoff_id` | 抓取适配器为交接生成。接受前会话中为 `None`，接受后贯穿倾倒、暂停与归位，终态注销 |
| `observation_id` | 来源观测编号。快照记录交接帧，会话记录最新已发布帧。接受后允许两者不同 |
| `capture_seq`、`sample_seq` | 会话内分别单调递增，区分规划观测和反馈采样。内容哈希可能相同，不能用于排序或证明新鲜度 |
| `epoch` | 执行模块内部的授权代次，业务模块无权指定或续期 |
| `request_id` | 抓取规划轮次与执行请求各有独立编号，日志分别记录。执行模块为每次动作生成一次性编号，关联提交和反馈 |
| 模型会话编号 | 由 `ModelProvider` 维护，可跨多次推理，与上述权限无关 |

交接后允许保留最后的 `observation_id` 供 [validate_binding](../controller/validation.py) 核对来源。阶段切换、已发运动、场景变动或观测过期都会使旧帧失去规划资格。授权检查同时核对内部采集序号、时间、代次和实测起点。采集或模型调用开始时固定这些值，晚到的结果不能覆盖新帧。旧后端相同哈希若违反当前交接校验，按旧协议拒绝，不能伪造新编号绕过校验。

## 状态与观测

以下接口已定义[反馈和观测数据结构](../robot/feedback.py)，表中的运行行为由后端实现。状态用于判断设备此刻在做什么，观测用于建立一次可追溯的规划依据。

| 调用 | 返回 | 副作用 |
| --- | --- | --- |
| `robot.get_state(*, timeout_s)` | `RobotFeedback` | 有界读取设备反馈，不采图，不更换规划观测 |
| `robot.get_observation(*, required, optional=(), timeout_s)` | `Observation` | 所有必需项通过校验后一次性发布。仅需设备状态时允许 `required=()` |
| `robot.confirms_observation(observation_id)` | `bool` | 在有效授权下核对最新观测是否由本代采集。切换阶段后保留原编号用于追溯，原帧不能通过新授权的来源核对 |
| `robot.<设备>.get_state(...)` | 对应设备状态 | 与整机反馈使用相同单位、采样来源和时限规则，不发布观测 |
| `executor.get_state()`、`monitor.get_state()` | `PourState` | 根据当前设备反馈核实持瓶状态，不发布观测。真机还需结合实测持瓶几何 |

### 返回数据

| 类型 | 必备信息及约束 |
| --- | --- |
| `RobotFeedback` | `session_id, sample_seq, sampled_at_s, arms, grippers, lift, base, head, health`。双臂与夹爪按 `left / right` 索引。记录各设备反馈时间及有效性 |
| `ArmState` | 六关节 `positions_rad`、工具中心位姿 `tcp_pose`、运动状态。速度与其他可选量缺失时显式标为未知 |
| `GripperState` | 实测开度 `opening_rad`、运动状态与接触判断 `NONE / CANDIDATE / UNKNOWN`。接触信号本身不足以证明试提成功 |
| `LiftState / BaseState / HeadState` | 实测高度 `height_m`、底盘 `is_moving / is_navigating` 与可用里程反馈、云台 `yaw_rad / pitch_rad`，各设备报告运动和故障状态 |
| `Observation` | `session_id, observation_id, capture_seq, captured_at_s, state, frames, calibration_id, warnings`。状态为采集时的整机反馈，帧按来源索引 |
| `SensorFrame` | `source, frame_id, timestamp_s, time_source, encoding, data`。记录设备采集或主机接收时间及所属时钟，数据只读。标定可按版本查到内外参及坐标变换 |

- `required` 和 `optional` 为不重叠的来源集合，按需申请头部 RGB、深度、左腕或右腕图像和可选激光数据。RGB 约定 `uint8[H,W,3]`，通道顺序 RGB。深度为米制 `float32[H,W]`，无效值使用 `NaN`。对齐关系和激光格式需由对应标定与编码声明，未支持的必需项报错。
- 整次调用共用一个正数超时预算。位置计算须能核实帧间时差、相机与反馈同步、采集时云台和升降姿态。设备时钟未经换算不能直接与主机时间相减。可选项失败则省略并记录警告，必需项失败则整次不发布，禁止用缓存冒充新数据。
- 读取失败抛 `RobotError` 的具体子类 `StateReadError / ObservationError / RobotTimeout / ConnectionLost`。关键反馈失效同时触发执行监督。未知值不得补成零、静止或健康。
- 公共模块提供标定查询、坐标转换、正逆运动学和按需生成点云的工具。选瓶、定位、试提验证与出液判断由任务模块负责，结果保留来源帧。手机液量走 `VolumeReader`，不作为机器人相机帧发布。

## 运动接口

### 动作上下文

接口 `robot.create_action_context(*, observation_id, timeout_s, capture_seq=None) -> ActionContext` 由当前阶段接口创建。调用方在获得规划观测后立即创建，随同该次规划或模型请求保存。执行模块绑定 `session_id, phase, handoff_id, epoch, observation_id, capture_seq, request_id, deadline`，其中 `deadline` 由主机单调时钟计算。调用方不得自行拼装、续期或跨动作重复使用上下文。来源编号可能重复时必须传入观测自带的 `capture_seq`，并与当前有效帧核对。只有保证会话内编号唯一的来源才允许省略序号。

`timeout_s` 为有限正数，覆盖决策等待、校验、下发和完成确认。执行前检查剩余预算是否足够。预检不消耗上下文，正式提交一次即消耗。新动作重新取得有效观测和新上下文。运动调用同步返回，同一会话最多接收一个在途动作，并发提交立即拒绝，不排队。读取反馈、租约维护和停止独立运行。

以下伪代码展示一次动作的调用顺序。预检失败不提交运动，不能把预检通过当作动作完成。

```python
obs = robot.get_observation(required=(), timeout_s=read_budget)
context = robot.create_action_context(
    observation_id=obs.observation_id, capture_seq=obs.capture_seq, timeout_s=action_budget,
)
trajectory = plan_from(obs)
check = robot.arm.validate_trajectory(trajectory, context=context)
if check.valid:
    result = robot.arm.execute_trajectory(trajectory, context=context)
    handle_execution_result(result)
else:
    report_rejection(check.error)
```

### 机械臂轨迹

| 目标调用 | 约定 |
| --- | --- |
| `robot.arm.get_state(arm)` | 返回 `ArmState`，各设备查询使用配置的有限超时 |
| `robot.arm.validate_trajectory(trajectory, *, context)` | 返回 `ValidationResult(valid, error, point_index)`。无运动、无预约，不保证随后能执行 |
| `robot.arm.execute_trajectory(trajectory, *, context)` | 返回 `TrajectoryResult`，包含最后可信的机械臂反馈和最后确认到达的点索引。执行前重新校验 |

一次请求只控制一侧机械臂。二选一使用下列轨迹，禁止混合两种点或隐式切臂。

| 数据 | 定义 |
| --- | --- |
| `JointTrajectory(arm, points)` | 只读序列 `JointPoint(time_s, positions_rad)`，每点六个有限关节角，顺序由该臂设备描述固定 |
| `CartesianTrajectory(arm, points)` | 只读序列 `CartesianPoint(time_s, pose)`，目标为夹指指垫中心的工具位姿 |
| `Pose(position_m, quaternion_xyzw)` | `chassis_base_link` 下的三维位置和单位四元数，旋转将工具局部向量映射到基坐标系。工具轴定义和左右臂变换由标定给出 |

- 至少两点。首点时间为 0，与实测起点在容差内一致。后续时间为从轨迹开始算起的秒数，有限且严格递增。相邻两点姿态相同、时间增加表示保持，保持期间继续监督。
- 业务模块选择轨迹形状与时序。执行模块用当前升降高度、工具与负载几何处理逆解连续性，检查插值后的全程限位、速度、加速度、碰撞、净空和跟踪误差。不能只检查端点。
- 目标后端应明确支持的插值方式、最小时间间隔、点数和时长上限。不支持的轨迹或无法满足的时序须拒绝，不得静默改速、裁剪目标或把笛卡尔路径降级为仅终点可达。长动作按可验证的短段规划，段间复核反馈。
- `time_s` 规定预期时序。执行成功需要末端实测反馈，SDK 接受指令、等待结束或只得到目标关节值均不足以确认完成。

### 夹爪、升降、底盘和头部云台

| 目标调用 | 语义 | 结果中的设备反馈 |
| --- | --- | --- |
| `robot.gripper.open(arm, opening_rad, *, context)` | 目标绝对开度，按设备标定核对范围，持瓶时受释放条件限制 | `GripperState` |
| `robot.gripper.close(arm, *, context)` | 使用受限闭合配置，报告实际开度、接触判断和停止原因。抓取模块另行验证夹持和试提 | `GripperState` |
| `robot.lift.move_to(height_m, *, context)` | 升降绝对高度，检查整机与持瓶净空。到位后更新运动学参考 | `LiftState` |
| `robot.base.move(distance_m, *, context)` | 沿起始车体前向相对直行，正前负后 | `BaseState` |
| `robot.base.rotate(angle_rad, *, context)` | 相对原地旋转，绕基座 +Z 轴按右手定则取正 | `BaseState` |
| `robot.base.stop()` | 只请求底盘停止，独立确认底盘反馈，不代表整机停止或阶段切换 | `StopResult`，范围仅底盘 |
| `robot.head.move_to(*, yaw_rad, pitch_rad, context)` | 具名绝对目标角。到位后重采定位图像，保留采集时的云台姿态和升降高度 | `HeadState` |

夹爪读状态用 `robot.gripper.get_state(arm)`，其余三者用各自的 `get_state()`。各设备的零位、方向、行程、速度上限、到位与稳定条件来自已验证配置。底盘位移与旋转必须以可核实的反馈结束。第一版不开放连续速度流、任意 SDK 指令或跨设备并行动作。

### 执行结果

除独立停止调用外，运动返回 `ExecutionResult[T](request_id, status, state, elapsed_s, error, stop_confirmed)`，`T` 为对应设备状态。`TrajectoryResult` 增加可空的 `last_confirmed_index`，从 0 开始。`state` 仅保存实测值，缺失填 `None`。`elapsed_s` 记录本次提交到返回的时间。非成功必须给出错误码和原因。

| `status` | 证据 | 处理 |
| --- | --- | --- |
| `SUCCEEDED` | 终点和完成条件经反馈核实，`state` 必填且设备健康、已停稳 | 上层继续核实业务条件 |
| `REJECTED` | 可证明本次未下发，例如忙、越权、过期、超限 | 报告具体原因，禁止自动重发。与本次请求无关的在途动作仍受监督 |
| `INTERRUPTED` | 已下发，未完成，停止已确认 | 保留最后可信状态，终止当前动作流程 |
| `UNKNOWN` | 可能已下发或完成情况不明，无法确认结果 | 锁定后续动作，发起停止与现场核查，禁止重试和自动归位 |

`stop_confirmed` 为 `True / False / None`，分别表示已确认停止、明确仍在运动、未请求或无法判定。结合停止记录区分未请求与未确认。动作结果未知时，即使随后确认已停，也不能倒推原动作成功。下发后的异常必须保留请求编号和不确定性，禁止按普通拒绝返回。

## 安全监督与停止

[会话监督组件](../robot/README.md#连接控制租约与停止的离线验证)负责独立检查心跳、反馈和动作时限。完整的轨迹与负载约束由执行模块在任务模块之外持续检查。控制租约证明当前 SDK 控制来源，阶段授权限制可调用的设备和动作，两者缺一不可。

1. **接收与审批**。原子核对会话、阶段、代次、交接、请求去重、时限和忙闲状态，保留唯一在途位置。`IDLE → VALIDATING`。检查急停与设备健康、租约、观测时效、起点一致性和全路径约束。实际下发前再次确认授权与停止标志，停止与提交必须有明确先后次序。停止先发生则拒绝下发，提交先发生则将该动作纳入停止范围。
2. **执行与监测**。`VALIDATING → EXECUTING`。持续检查租约、反馈时间、轨迹偏差、负载与现场约束。普通持瓶转运要求竖直。只在 `pour` 对已审批的持瓶臂轨迹，按该段预期姿态和偏差范围检查倾斜。回正后恢复竖直约束。分段倾倒时，两段动作之间也要持续检查倾斜角度及最大允许保持时间，禁止在倾斜中等待模型或人工输入。业务模块不能传开关跳过监督。
3. **结束与故障**。确认完成或正常拒绝后释放在途位置并回到 `IDLE`。租约丢失、关键反馈中断、超时或异常触发撤权和停止。`STOPPING` 期间拒绝动作，结果不明或控制异常进入 `FAULT`，禁止自动恢复。迟到回调仅补充诊断，不能清除故障或完成新请求。
4. **独立停止**。`runtime.stop(reason=...) -> StopResult` 允许总控和监督器打断在途运动，重复请求幂等。先阻止新指令和轨迹余段，再通过可用的设备停止通道请求停止。租约丢失时禁止自动抢回控制权或切换模式，无法确认停止时立即通知现场监护人员。不能排在普通动作后面，也不能等待阻塞中的模型、输入循环或运动锁。

`StopResult` 记录会话、原因、在途请求编号、各设备的停止请求与实测确认、总体 `confirmed` 及失败信息。分别覆盖双臂、双夹爪、升降、底盘、云台。全部相关设备均确认停止才能报告整体成功。无法确认时保留未知并升级现场处置。停止不隐含回正、松爪或完成归位。

停止确认使用独立、有上限的时间预算。普通动作已超时也要记录停止过程。`RobotSession.stop()` 和 `PourExecutor.stop()` 返回 `None`。总控通过 `RuntimeSession.stop_result` 保存执行层返回的整机与逐设备确认结果。未确认时适配器抛出 `StopUnconfirmed`，总控写入 `TaskResult.stop_error` 并禁止直接重开。重复停止返回同一停止记录。已移交归位的旧倾倒执行器不能操作归位阶段，总控保留独立停止能力。

**上线前验证**　线程无法覆盖宿主进程退出、SDK 整体阻塞或通信失联。需单独验证机器人端失联处理、租约保活、各设备停止能力、硬件急停和现场监护。遵守[课程安全规范](../assignment.md#7-安全规范)，保持人员距离，安排专人负责急停，倒液异常立即停止。风险评估和防护验证可参考 [OSHA 机器人系统技术手册](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)。软件接口不提供硬件安全保证。

## 倾倒闭环

`PourController` 与 `PourExecutor` 均由张恩同实现。前者决定每轮是否继续、倾倒量与时序，后者把瓶身目标和现场几何转换为可监督的轨迹。公共执行模块只处理设备动作、通用约束和实测反馈。

下表采用通用竖直参考。[X1 视觉往返](live-controller.md#现场往返装配)的内层脉冲使用粗调位起算的 J6 相对转角，返回 0° 表示回到粗调位。外层仍按瓶身实际倾角复核交接。

| 现行 `PourExecutor` | 迁移约定 |
| --- | --- |
| `ready` | 绑定原始 `PourReady`，持瓶臂来自 `ready.arm`，最新位姿另读 |
| `get_state() -> PourState` | 返回 `angle_deg, upright, grip_verified, base_stopped`。按实测工具姿态、夹持几何和已验证状态计算，信息不足时失败 |
| `tilt_to(angle_deg, speed_deg_s) -> MotionResult` | 目标是瓶身相对竖直的绝对倾角，0° 竖直，正向朝量筒。角速度为正，单位 °/s。到达倾角后返回，不含自动回正 |
| `return_upright() -> MotionResult` | 回到核实过的竖直参考，验证最终角度、夹持和底盘。另行检查归位接管位置 |
| `stop() -> None` | 按绑定关系请求停止，保留停止失败原因 |

### 倾倒动作如何映射

- **现有分段方式**。倾倒模块先完成精确对准，再倾斜、保持、显式回正一次。分支中的 `pour_pulse(profile)` 只含倾斜与保持。可以在倾倒模块内部保留该方法。现有协议没有独立对准方法，具体实现可在首次倾倒前完成受监督的对准，禁止在构造或读状态时运动。
- **严格时序**。需要连续控制时，倾倒模块可将倾斜、保持和回正编为同一条带时间的轨迹，通过内部 `execute_cycle` 一次提交。此路径不得再追加一次 `return_upright()`。配套控制器通过模块内扩展协议显式选用，现有 `PourExecutor` 的调用方继续使用分段语义。公共设备接口无需添加 `pour_pulse`。
- **单位与反馈**。单个腕关节的偏移量（rad）和等待时间不能直接换算为瓶身倾角与角速度。需要用夹持几何、运动学和标定完成瓶口补偿。只有 `SUCCEEDED` 且业务反馈核实后才能返回 `MotionResult(True, state)`，其余情况返回带原因的失败或抛出异常，保留底层状态。禁止在失败清理中盲目回正。

### 读数和停止加液

确认回正后再静置、采图、判读。静置时间可配置，手机联调建议起点为 2 s。沿用 [HttpVolumeReader](../controller/adapters/volume.py) 的单次 GET 和五类状态，补读由倾倒模块控制。

| `VolumeReading.status` | 处理 |
| --- | --- |
| `ok` | 唯一携带 `volume_ml` 的状态。核对稳定性和一致性，可信后才能计算剩余量 |
| `below_range / above_range` | 不产生精确值。现行示例停止加液并报告 `goal_unreached`。不得用零或历史读数代替本轮值 |
| `unreadable / error` | 保留遮挡、超时、断连等原因，按故障类型有限补读或直接报告不可读。不能从未见液面推断空筒 |

重试同时限制尝试次数、连续无效读数次数和累计等待时间。X1 视觉往返按五步脚本处理已确认空筒的试流基线。正式脉冲后允许读数回退，按历史较高值估计剩余量。等待期间继续核实持瓶状态。未经独立确认的空筒不能开始任务。

## 结果与恢复

`PourResult(success, target_ml, measured_ml, attempts, error, issue, last_known_ml)` 中，`attempts` 统计已发起的倾倒次数，补读不增加次数。`measured_ml` 仅保存最后一轮可信读数。未知填 `None`，`last_known_ml` 仅供追溯。`issue` 只允许在失败且已尝试至少一次时填写。

| 结果 | 总控处理 |
| --- | --- |
| 达标，或 `goal_unreached`（超量、越界、次数耗尽等） | 停止加液，复核交接与当前持瓶反馈，通过后归位。未达标单独记录 |
| `reading_unavailable` | 先核验会话和回正持瓶状态。核验失败进入 `ERROR`。正式测试或无交互时进入 `ABORTED`，有交互的实验进入 `PAUSED` |
| 暂停中 `check / resume / finish / abort` | 检查、复核后先补读、复核后提前归位或中止。无恢复接口时禁止以重新调用 `run()` 代替恢复 |
| 失败且 `issue=None`、反馈不可信、动作异常、初次倾倒前无法对准或归位失败 | 进入 `ERROR` 并请求停止。不得标记为读数故障，不自动重试、回正或归位 |

**停止加液、液量达标和归位完成分别判断。** 现行总控要求成功标志与 `measured_ml == target_ml` 一致且至少尝试一次。分支中的 `stop_margin_ml` 只用于决定何时停止加液。例如目标 40 mL，读到 39.5 mL 时策略可以停止，按当前总控仍未达标。课程[体积准确度](../assignment.md)按相对误差分档。若采用容差，需要由总控与倾倒共用同一判据，并同步更新 `TaskResult.goal_reached`、结果一致性校验、示例和边界测试。

`TaskResult.completed` 表示归位完成，`goal_reached` 表示液量达标，两者都为真时任务才成功。正式测试中手机断连后，只有在 `ABORTED` 且停止未报错、现场人员恢复机器人与场地并确认量筒清空后，才允许用新会话重新开始。详见[离线总控](architecture.md#离线总控)。

现行总控初始化失败时进入 `ERROR`，由于尚未授权动作，不对被拒绝的会话发停止指令。初始化完成后再签发动作权限，避免这条异常路径留下在途动作。

[进度监控](../controller/monitor.py)默认在连续 30 s、60 s 无进展时提示，暂停等待人工选择时不计时。提示不强制中止，不能代替 SDK、模型、读数和动作各自的超时。目标日志在现有任务 JSONL 基础上关联阶段、代次、交接、观测、动作请求、反馈、停止确认和首个失败原因，区分执行故障与后续停止故障。

## 兼容性审查

下表记录离线总控的验证范围、各模块接入差异及真机后端待验证事项。

| 已有实现与差异 | 接口约定与接入要求 | 验证重点 |
| --- | --- | --- |
| [总控校验](../controller/validation.py)、[抓取适配器](../controller/adapters/grasp.py)和[入口](../controller/run.py)只允许模拟，类型中已有 `live` | 保持现有保护。真机路径独立验证现场数据、权限与反馈后再启用 | 模拟、回放、仅记录的反馈均不能授权真机 |
| [总控会话](../controller/adapters/runtime_session.py)按阶段发放接口，独立示例保留 [MockSession](../controller/adapters/session.py) | 管理接口与阶段接口分离，按代次撤权 | [阶段测试](../controller/tests/test_runtime_session.py)验证旧接口不能跨阶段使用 |
| [总控](../controller/state_machine.py)暂停时使用只读绑定，恢复时重建执行器 | 提前归位直接从暂停阶段切换，恢复时先补读 | [恢复测试](../controller/tests/test_staged_recovery.py)验证检查、继续、提前收尾、终止和累计次数 |
| [模拟执行器](../controller/examples/trajectory_executor.py)查询反馈时不发布新帧 | 反馈只推进 `sample_seq`，显式采集才换规划帧 | [会话测试](../controller/tests/test_session.py)验证反馈与观测独立更新 |
| 模拟后端采集时发布观测，抓取分支原始编号为内容哈希 | 保持单一发布者，抓取报告沿用采集编号 | `hold` 前后错帧、重复哈希、跨阶段迟到帧都不能绕过新鲜度检查 |
| `RobotState` 是交接快照，`PourState` 缺少空间位姿，`reset.run(robot)` 无几何参数 | 归位工厂已注入快照，接入时还需结合当前工具位姿校验接管区域。真机用标定容差替换模拟的严格 0° 判断 | 回正但位置不合格、错臂或滑移时拒绝归位 |
| 抓取分支 `hold` 后仅允许 `sense`，`Supervisor.read / approve_step` 对持瓶强制竖直 | 提取公共监督，增加按阶段和已审批轨迹检查的倾斜约束，保留普通转运的竖直检查 | 未授权倾斜、偏离轨迹、回正失败均终止推进 |
| 抓取分支 `Supervisor.stop()` 只停止和检查底盘，交互循环等待下一条输入。现行 `stop()` 无结果值 | 独立停止通道与逐设备反馈，适配器将未确认映射为异常 | 阻塞、断连和部分设备未确认时不能报告整机停止 |
| 倾倒分支的独立实验实现连接 SDK，使用关节偏移、等待和初始姿态回正 | 注入公共执行能力。倾倒模块负责对准、时序、反馈换算与回正，不直接拼接两套动作 API | 一个周期只回正一次，不能按等待时间确认成功 |
| 倾倒分支将停止余量用作成功条件，存在不可读当空筒、低于量程沿用历史值及重试预算重置风险 | 沿用公共读数和结果语义，统一达标判据，给无效读数设置总预算 | 过量、首帧不可读、低于量程、连续倒退、零次失败均可结束 |

## 代码拆分

以下为依赖分析，供各模块作者选择拆分方式。原有实验入口和测试可保留，用适配器渐进替换直接依赖。

| 来源 | 适合提取或复用 | 继续留在原模块 |
| --- | --- | --- |
| `exp/execution/console_lease.py`、`exp/execution/live.py` | 租约、互斥、预检、连接生命周期 | 实验启动参数与交互入口 |
| `exp/grasp/real_grasp_controller.py` | 健康检查、关节读取、相机采集、通用运动 | 抓取闭合策略、历史实验假设 |
| `exp/execution/supervisor.py` | 实时权限、场景有效性、路径和逐步反馈校验 | 试提确认、抓取顺序、转运策略。持瓶检查需明确转运和倾倒各自的约束 |
| `exp/grasp/x1_real_kinematics.py`、`exp/safety/`、`exp/navigation/station_motion.py` | 坐标变换、运动学、碰撞几何、路径检查 | 与具体任务绑定的目标姿态和策略 |
| `exp/tasks/live.py`、`exp/tasks/session.py` | 受监督的动作提交、观测和反馈关联 | 抓取规划器的指令解析、提示词和文件协议 |
| `exp/navigation/`、`exp/perception/`、`exp/planners/` | 通用底盘反馈、相机标定和坐标映射 | 选瓶、定位、离开托盘及导航决策 |
| `pouring/controller.py`、`pouring/robot.py` | 任务联调时从外部注入执行能力和读数服务 | 分档、对准、轨迹和回正由倾倒模块实现。独立 SDK 连接仅保留在单模块实验入口 |
| `pouring/volume_client.py`、`perception/volume/` | 联调复用现有 `VolumeReader` 与 HTTP 服务 | 液面识别细节由读数服务维护 |

目前 `exp/execution/supervisor.py` 依赖抓取运动学和导航，`exp/safety/official_enclosures.py` 也引用抓取目录。提取时优先消除公共模块对任务代码的反向依赖。避免直接合并两个同名的 `perception` 包。

## 并行开发与验收

1. **框架与接口契约测试**。使用公共类型、协议、模拟运行时和共享样例，验证默认总控入口、适配器和阶段授权。
2. **模块并行接入**。各模块作者拆解各自的实验代码。第一份共享样例从 `HoldReport` 生成 `PourReady`，第二份包含同一交接下的回正反馈和最新空间位姿，用于归位验收。附错误阶段、旧帧、错误手臂和未知反馈反例。
3. **集成验证**。先用模拟 SDK 验证权限、时序和停止，再做跨模块回放。真机能力和现场防护确认后，按固定工作位、完整转运的顺序联调。每一步保留相同接口和可追溯日志。

| 并行工作 | 可独立使用的输入 | 最小验收案例 |
| --- | --- | --- |
| 总控 | 模拟抓取、倾倒、归位及读数 | 完成全流程，旧交接、错误阶段和未知动作结果无法推进 |
| 机器人执行 | 模拟 SDK、预设观测和轨迹 | 无权限、过期请求及重复动作被拒绝，失去反馈后停止推进 |
| 抓取与转运 | 模拟执行模块、预设模型回复、回放观测 | 合法交接可被总控接收，错误瓶色和缺失几何被拒绝 |
| 倾倒 | 同一份 `PourReady`、模拟执行模块和读数序列 | 对准、回正、读数顺序正确，超量停止，倒退读数重试有上限，补读不重复倾倒 |
| 归位 | 回正后的最新观测、失效交接样例 | 只在归位阶段接管，未回正或交接失效时拒绝动作 |
| 液面读数 | 留存图像与固定 HTTP 响应 | 五类读数状态与超时可被公共适配器区分 |

使用 `python -m unittest discover -s controller/tests -v` 回归现行模拟任务和适配器，使用 `python -m unittest discover -s robot/tests -v` 验证设备协议、数据结构、模拟阶段授权、并发提交和停止结果。真机后端须另外验证执行时序、租约与反馈。

## 待确认项

| 待确认的边界 | 参与模块 | 需要交付的证据 |
| --- | --- | --- |
| 悬停接管范围、回正后接管区域、归位最终条件与允许松爪的位置 | 抓取、倾倒、归位 | 同一坐标系下的可接受范围、容差与边界样例，明确回正后是否还需退回指定位置 |
| 工具坐标轴、夹持变换、实际瓶筒尺寸、到位和夹持判据 | 公共执行、抓取、倾倒 | 左右臂和各设备标定、测量来源、误差及拒绝条件 |
| 传感器同步、轨迹时序、控制租约、阻塞和失联时的停止能力 | 公共执行、总控 | 确定首版真机整合人，提供 SDK 能力表、限值与故障测试记录 |
| 目标误差、停止余量、静置和补读预算 | 总控、倾倒、液面读数 | 共用判据及临界值测试。确认前保留现行模拟判据 |
