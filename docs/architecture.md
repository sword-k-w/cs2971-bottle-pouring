# 取瓶量液 · 系统架构与分工

取瓶量液任务分为抓取转运、定量倾倒和归位三个阶段。总控状态机负责阶段切换、交接校验和异常处理，公共机器人执行模块在各阶段之间保持同一控制会话。第一版采用单进程模块化，完整设计与迁移步骤见[系统架构与公共接口规范](module-boundaries.md)。

[controller](../controller/) 提供[总控状态机](../controller/state_machine.py)、[离线组装入口](../controller/adapters/mock.py)、[手机读数适配器](../controller/adapters/volume.py)和[公共接口](interfaces.md)。抓取、倾倒和归位均为模拟动作。液量默认使用预设值，也可从手机相机桥实时读取。

抓取与归位模块的[分阶段联调入口](../exp/staged/README.md)接入两次试提、转运和原位放瓶。原有 [X1 实验宿主](../exp/tasks/gpt.md)独立运行。

## 任务流程

正常流程中，总控依次调用各阶段一次。`PourController.run()` 在一次调用内完成多轮倾倒，根据液面读数决定是否继续，并控制每轮的倾角、速度、持续时间和回正后的静置时间。

各阶段可按需调用[模型服务](model-provider.md)辅助决策。模块负责选择观测、提示词和输出格式，核对决策是否仍适用。模型适配器负责通信、会话和输出校验。动作执行仍由执行层统一检查和调度。

```mermaid
sequenceDiagram
    participant S as 总控
    participant A as 抓取适配器
    participant G as 抓取后端
    participant X as 公共机器人执行模块
    participant P as 倾倒控制器
    participant V as 液面读数
    participant R as 归位控制器
    S->>A: run(task, robot)
    A->>G: grasp_and_transfer(color, robot)
    G->>X: 抓取、试提、转运、悬停
    X-->>G: hold 后的新观测
    G-->>A: HoldReport
    A->>A: 核对 hold 反馈、新观测与测量数据
    A-->>S: GraspResult 与 PourReady
    S->>S: 校验任务、会话、持瓶状态和几何
    S->>X: 接受交接，切换到 pour
    S->>P: Task、PourReady、PourExecutor、VolumeReader
    loop 未达标且允许继续
        P->>X: 经 PourExecutor 请求倾倒、回正
        X-->>P: 每一步的实测反馈
        P->>P: 确认回正并等待液面稳定
        P->>V: read()
        V-->>P: VolumeReading
    end
    P-->>S: PourResult
    S->>S: 核实回正、夹持和现场条件
    S->>X: 保留交接编号，切换到 reset
    S->>R: reset.run(robot)
    R->>X: 在原会话中执行归位
    X-->>R: 归位反馈
    R-->>S: ResetResult
    S->>X: 归位成功，注销交接
```

图中展示成功流程。初始化通过后遇到动作异常或执行状态不明，总控中止流程并请求停止，记录最后一次可信反馈，交由现场人员确认。禁止把超时当成动作未执行并重复发送。持瓶时不得因任务结束自动松爪或断开会话。

## 离线总控

在仓库根目录运行。目标体积为 5～50 mL，初始条件为已确认的空量筒。`--mode` 指定执行环境，默认使用 `mock`。真机模式的配置和接入要求见 [X1 真机总控入口](live-controller.md)。`--scenario` 指定异常处理方式，可选实验（默认）或正式测试。以下命令依次演示正常完成、实验中补读、正式测试中断连和超量收尾。

```bash
python -m controller.run --mode mock --color blue --target-ml 40
python -m controller.run --color blue --target-ml 40 --scenario experiment --interactive --readings 28.5 disconnected 40
python -m controller.run --color blue --target-ml 40 --scenario test --interactive --readings disconnected
python -m controller.run --color blue --target-ml 40 --scenario test --readings 43
```

`--readings` 按读取顺序接收体积值（4～51 mL）或 `below_range`、`above_range`、`unreadable`、`disconnected`、`error`。未指定读数来源时，目标大于 28.5 mL 的任务依次返回 28.5 mL、不可读、目标值，其他任务第一次就返回目标值。模拟读数仅用于验证流程。

总控使用 [AdaptivePourController](../pouring/integration.py) 按剩余液量选择倾倒档位，默认最多倾倒 20 次。每次回正后读量，遇到 `unreadable` 或液量倒退时原地补读一次，两种情况共用本轮补读次数。`disconnected` 对应相机断连，和其他 `error` 一样直接进入读数故障处理。

**读数故障与人工复位**

读数故障发生后，总控先检查会话、交接快照和持瓶状态。任一检查失败时进入 `ERROR`，请求停止，禁止归位和直接重开。日志的 `error` 记录校验失败原因。若倾倒模块在返回读数故障前发现持瓶状态异常，`pour.error` 记录持瓶故障。检查通过后再按场景处理。

- 实验场景（`experiment`）启用 `--interactive` 后，回正并核实持瓶状态才能进入暂停菜单。输入 `1` 检查会话与持瓶状态，`2` 确认现场后先补读再决定是否继续倾倒，`3` 核实状态后提前归位，`4` 终止本次任务。补读沿用已倾倒次数。
- 正式测试（`test`）遇到相机断连或补读后仍不可读时直接终止本次任务。两种场景省略 `--interactive` 时均直接终止并退出，不等待输入。
- 任务进入 `ABORTED` 且整机停止已确认且会话校验通过时，交互模式允许人工恢复机器人、场地和设备，确认量筒清空后输入 `RESTART`。总控保留原记录，以相同颜色和目标量新建会话。模拟读数恢复为默认序列，手机读数继续使用原相机桥。其他输入退出。收尾归位接口只负责结束当前任务，初始条件由现场人员恢复。

| 状态 | 总控行为 |
| --- | --- |
| `IDLE` | 等待一次任务调用 |
| `INITIALIZING` | 检查模拟会话、量程和空筒前提，核实设备健康、整机停稳、无在途动作且双爪均无接触，记录抓取前的观测编号 |
| `GRASPING` | 调用抓取转运模块，接收进度和最终交接结果 |
| `VALIDATING` | [核对交接](../controller/validation.py)，绑定执行器并检查当前持瓶状态 |
| `POURING` | 调用倾倒闭环，检查目标及读数。超量、超出量程或达到倾倒次数上限时停止加液 |
| `PAUSED` | 实验中等待读数故障处理决定，继续前重新核对交接和持瓶状态 |
| `RETURNING` | 核实原会话、执行器、回正和夹持后调用归位控制器，检查返回结果 |
| `COMPLETED` | 归位完成，单独记录液量是否达标 |
| `ABORTED` | 因读数故障或人工选择终止，保留已有记录 |
| `ERROR` | 初始化或校验失败、动作异常、执行状态不明等，保留失败阶段和原因，禁止自动重试或继续归位 |

初始化被拒绝时不发送指令。从抓取开始，进入 `ABORTED` 或 `ERROR` 时总控调用 `robot.stop()` 请求停止。异常文本无法获取时使用异常类型名作为停止原因。停止请求失败或任一设备未确认停止时单独记录 `stop_error`，保留原始故障和已有的倾倒结果，禁止直接重开。每个总控实例只运行一次。

**进度与日志**

执行期间，命令行在 30 秒未收到新的步骤报告时提醒，60 秒时提示人工检查，并显示本阶段最近上报的步骤。可用 `--warn-s` 和 `--check-s` 调整。切换阶段或上报不同的进度消息会重新计时，重复消息和设备采样不会重置计时。暂停阶段不提醒。模拟模式将提醒写入标准错误输出，共享真机模式另有 [`idle` 日志](live-controller.md#5-实验记录)。提醒只反映步骤上报间隔，无法判断机器人是否停滞，也不会中断任务。

每次任务结束时向 `logs/controller.jsonl` 追加一条记录，可用 `--log 路径` 改写输出位置。记录包含场景、任务、会话编号、带 UTC 时间的状态与模块进度、交接快照、倾倒前后反馈、倾倒和归位结果。`stop` 记录停止原因、会话、在途请求编号、停止范围、整机确认状态和各设备的反馈。未请求停止或未取得停止结果时该字段为 `null`。

`completed` 表示归位完成，`goal_reached` 表示确认液量达标，二者都为真时 `success` 才为真。读数达到目标的 95% 就停止加液，95%～105%（含边界）判为达标。例如目标 40 mL、读到 43 mL 时，核实状态后仍会归位，记录为 `completed=true`、`goal_reached=false`。最后一次任务成功返回退出码 0，未达标、任务失败或日志写入失败返回 1，命令行参数错误返回 2。

## 手机读数联调

按[手机 USB 取图与读数说明](../perception/volume/README.md)启动相机桥。总控电脑只需要 Python 标准库。以下地址适用于同机运行，跨电脑时将 `127.0.0.1` 换成桥接电脑的局域网地址。

```bash
# 仅拍摄并读取一次，默认使用 http://127.0.0.1:8444/read
python -m controller.adapters.volume

# 使用手机读数运行模拟任务
python -m controller.run --color blue --target-ml 40 --interactive \
  --volume-url http://127.0.0.1:8444/read --read-timeout-s 15
```

第一条命令适合检查连接和静置量筒的读数。它输出一条 JSON，例如 `{"status": "ok", "volume_ml": 18.3, "reason": null}`。只有取得有效体积时退出码为 0，其他读数状态返回 1。

第二条命令在每次模拟回正后等待 2 s，再请求手机读数。模拟动作不会改变实际液量，日志中的初始空筒和归位结果均为模拟值。`mode` 保持 `mock`，`volume_source` 标明 `http` 或 `mock`。`--volume-url` 与 `--readings` 互斥，省略两者时总控不联网。

两条命令都支持 `--volume-url` 和 `--read-timeout-s`。后者默认 15 s，限制单次套接字等待时间，不改变桥接服务的采图和补焦设置。异常映射见[液面读数接口](interfaces.md#4-液面读数接口-volumereader)。

## 模块分工与联调验收

各模块的替换位置、交付内容和验证命令见[按负责人划分的接入清单](execution-handoff.md#执行层接入清单)。

| 负责人 | 开发范围 | 联调验收方式 |
| --- | --- | --- |
| 王健豪 | 公共接口、总控调度、会话管理、适配器、日志与异常处理 | 用模拟交接数据和固定读数验证任务不匹配、交接失败及回正失败时的处理逻辑 |
| 李文桢 | `GraspBackend`，从选瓶到量筒旁保持夹持，提供实测交接信息 | 提供成功的 `HoldReport` 和失败的 `GraspFailure` 样例，说明量筒口与瓶口坐标的来源 |
| 张恩同 | `PourController` 和 `PourExecutor`，分次倾倒闭环、出水与余流标定、期望轨迹和瓶口补偿 | 使用离线执行器和读数序列，验证补倒、超量停止、读数失败和回正失败 |
| 吕佳恒 | 手机采图、液面识别与现有 HTTP 服务 | 沿用[读数协议](../perception/volume/README.md)，[已有联调测试](../controller/tests/test_http_volume.py)覆盖四类响应和通信异常。本轮无新增适配 |
| 团队共同维护 | 公共机器人执行模块，管理 SDK、观测、轨迹与设备动作 | 验证动作权限、路径检查、实测反馈和停止确认 |
| 李文桢 | `ResetController`，负责收尾归位动作与执行反馈核验 | 在抓取所用的原会话中执行归位，分别验证成功和失败时的 `ResetResult` |

## 机器人会话与控制权

[共享会话与执行层交接](execution-handoff.md)定义控制阶段、执行接口和验收步骤。[RuntimeSession](../controller/adapters/runtime_session.py) 持有一个 [MockRobot](../robot/mock.py)，通过 `session_id` 和 `handoff_id` 核实当前交接。查询状态只更新反馈，显式采集才发布新观测。`PourReady` 保留交接帧。

- 总控按阶段分发设备接口。抓取和归位分别取得各自的 `Robot`，倾倒只取得持瓶臂的 `ArmRobot`。暂停时总控通过只读 `RobotView` 检查持瓶反馈。恢复后沿用原交接和累计次数，用新授权创建执行器。各阶段的旧接口均失效。
- [抓取适配器](../controller/adapters/grasp.py)实现 `GraspController`，调用一次[抓取后端](interfaces.md#抓取后端接入)并核对反馈、观测和会话标识。后端负责规划器调用、执行层通信和测量数据采集。
- 倾倒控制器通过 `PourExecutor` 请求动作，通过独立的 `VolumeReader` 获取手机读数，无需另开 SDK 连接。倾倒模块负责对准、轨迹和回正，复用公共执行模块的逆运动学求解、路径检查、控制权检查和反馈验证。
- 在抓取执行层版本 `1c4744d` 中，`hold` 后的动作审批仅放行 `sense`。接入真机前需在公共执行模块中增加按阶段审批的轨迹监督及归位交接。

## 三条联调路径

1. **离线验证**。[总控入口](../controller/run.py)使用[模拟抓取](../controller/examples/robot_grasp.py)、[倾倒轨迹执行器](../pouring/arm_executor.py)、[预设液面读数](../controller/examples/volume_example.py)和[模拟归位](../controller/examples/robot_reset.py)验证调用顺序与异常处理。
2. **固定位置真机实验**。待执行层具备倾倒能力后，现场将单瓶和量筒摆在工作位，使用同一真机会话完成空爪预检、抓取、试提和悬停验证。用实测 `PourReady` 替换合成数据，省去跨托盘转运。
3. **完整任务**。接入真实抓取与转运，复用同一个倾倒控制器。核实回正和持瓶状态后交回归位流程。遵守[现场安全规范](../assignment.md)，保留监护、急停、碰撞和控制权检查。
