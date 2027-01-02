# 共享会话与执行层交接

[系统架构与公共接口规范](module-boundaries.md) · [现行接口](interfaces.md) · [总控状态机](../controller/state_machine.py) · [总控会话适配器](../controller/adapters/runtime_session.py)

当前总控仅接受 `mock`。[分阶段联调](../exp/staged/README.md)已覆盖抓取、转运、倾倒、暂停恢复和归位。真机通信和动作授权仍待接入。

## 三个编号

| 字段 | 来源 | 有效范围 |
| --- | --- | --- |
| `session_id` | 会话实现 | 一次任务共用一个机器人会话。断连、控制权丢失或重开任务时终止原会话 |
| `handoff_id` | 抓取适配器 | 一次核实过的持瓶交接。抓取时会话中的值为 `None`，接受交接后固定，结束或停止后清空 |
| `observation_id` | 机器人观测 | `ready.robot.observation_id` 固定为交接帧，`robot.observation_id` 随最新观测变化 |

抓取模块沿用执行层每轮的 `request_id`，模型调用沿用独立的模型会话。各编号用途独立。观测编号可能是内容哈希，不能据此判断时间先后。执行层须按请求关联反馈，检查采集时间、动作条件和控制权，丢弃超时或迟到的回复。

## 控制阶段

总控通过 `RuntimeSession` 管理同一台 `MockRobot`。初始化通过后调用 `start_grasp`，验收交接时调用 `start_pour`，随后按任务结果调用 `pause`、`resume`、`start_reset` 和 `finish`。每次切换都撤销原设备接口。只有总控持有阶段管理权限。真机控制租约和动作审批由执行层管理。

| `robot.phase` | 允许的操作 | 切换条件 |
| --- | --- | --- |
| `grasp` | 抓取后端选瓶、抓取、转运、悬停并发布观测 | 核对 `hold` 反馈、下一轮观测和测量值后接受交接，进入 `pour` |
| `pour` | 绑定本次交接的执行器读取状态、倾倒、回正 | 核实回正、夹持和底盘状态后，可暂停或转入归位 |
| `paused` | 仅查询状态和更新观测，禁止运动 | 实验中重新核验持瓶反馈，继续时先补读，提前收尾时转入 `reset` |
| `reset` | 归位控制器在原会话中接管，旧倾倒执行器失效 | 归位成功且执行层确认已释放瓶子后转入 `finished` |
| `finished` / `stopped` | 交接失效，拒绝动作和新观测 | 重新开始需要新会话 |

`get_state()` 只更新反馈。`get_observation()` 发布本阶段的新观测，保留原交接快照，详见[状态与观测](module-boundaries.md#状态与观测)。失去夹持、控制权或反馈未知时上报失败并请求停止，禁止沿用旧交接重新抓取。停止不自动回正、松爪或断开连接。

## 执行层接口

[PourExecutor](../controller/interfaces.py) 在构造时绑定原会话和 `PourReady`，目标机械臂由 `ready.arm` 确定。下表定义调用语义，底层消息格式由执行层适配。

下表采用通用竖直参考。[X1 视觉往返](live-controller.md#现场往返装配)的内层脉冲使用粗调位起算的 J6 相对转角，返回 0° 表示回到粗调位。外层仍按瓶身实际倾角复核交接。

| 调用 | 请求与反馈 |
| --- | --- |
| `get_state()` | 返回当前 `PourState(angle_deg, upright, grip_verified, base_stopped)`。暂停时通过新建的只读 `HoldMonitor` 查询，原执行器已撤权 |
| `tilt_to(angle_deg, speed_deg_s)` | 请求瓶身相对竖直参考的绝对倾角，单位为度，正向朝量筒。速度为正，单位为度每秒。倾倒模块将目标转换为末端轨迹，公共执行模块校验并监督执行 |
| `return_upright()` | 回到本次交接的竖直参考，核实角度、瓶姿、夹持与底盘反馈 |
| `stop()` | 请求停止，撤销后续动作权限。保留持瓶状态，报告停止失败 |
| `reset.run(robot)` | 在 `reset` 阶段复核当前交接及回正反馈后，执行受控归位，返回 `ResetResult` |

倾倒和回正成功时返回带实测状态的 `MotionResult(True, state)`。动作被拒绝时返回带具体原因的失败结果。超时、断连或执行结果不明时中止流程，不重发指令。上层负责分次倾倒、等待和液面读数，执行层独立核实夹持、路径、限位与反馈。实际速度范围、角度容差和等待时长需现场标定。

## 执行层接入清单

在各自模块中实现 [Python 协议](../controller/interfaces.py)，保留公共协议、模拟器和示例作为回归基准。下表命令在仓库根目录运行，验证的是示例流程。接入后用相同输入单独测试各自的实现。

| 负责人 | 起点 | 运行命令 |
| --- | --- | --- |
| [李文桢](#李文桢) | [抓取、转运与归位](../exp/staged/README.md) | `exp/.venv/bin/python -m exp.staged.demo` |
| [张恩同](#张恩同) | [倾倒](../controller/examples/robot_pour.py)和[倾倒轨迹执行器](../pouring/arm_executor.py) | `python -m controller.examples.robot_pour` |
| [王健豪](#王健豪) | [总控](../controller/state_machine.py)和[跨模块测试](../controller/tests/test_staged_controller.py) | `python -m controller.examples.robot_task`、`python -m unittest discover -s controller/tests -v` |

### 李文桢

- [x] **分阶段设备调用**。抓取和归位只使用本阶段注入的 `Robot`，从同一观测取得图像和反馈。现场独立宿主仍单独管理 SDK。
- [x] **抓取交接**。[GraspBackend](../exp/staged/cycle.py) 通过 `GraspAdapter` 对接总控。用 `hold` 后的新观测生成 `HoldReport`，已知失败返回 `GraspFailure`，详见[交接字段](interfaces.md#交接字段)。
- [x] **归位**。原 `PourReady` 和归位阶段的新设备接口传给 `ResetController`。同一任务共用 `Transfer` 保存原瓶位，核验放置、松爪、退让和最终瓶位。独立测试使用 `prepare_reset()`。
- [x] **离线验收**。[交接与归位](../exp/staged/test_cycle.py)、[模型接口](../exp/staged/test_astra.py)和[左右臂暂停恢复](../exp/staged/test_recovery.py)覆盖正常流程、旧回复、错帧、试提失败、夹持丢失和放置条件不合格。
- [ ] **真机联调**。与公共执行模块对齐指垫中心、相机标定、里程计和路点，按下方共同确认项完成现场验证。

### 张恩同

- [ ] **倾倒执行**。用 `prepare_pour()` 提供的 `ArmRobot` 和 `PourReady` 构造自己的 `PourExecutor`。负责精确对准、瓶口补偿、倾斜、保持、回正与状态查询，复用公共轨迹接口。保留原 `pour_pulse()` 时由外层回正一次，完整周期轨迹已回正时不得再调用 `return_upright()`。
- [ ] **倾倒策略**。[联调入口](../controller/adapters/mock.py) 已配套使用 `AdaptivePourController` 与 `ArmRobotPourExecutor`。使用 [sample_reader()](../controller/examples/module_fixtures.py) 验证 `PourController.run()`，静置后读取 `VolumeReader`，限制补读次数和等待时间，按[结果约定](module-boundaries.md#结果与恢复)返回 `PourResult`。如使用[模型建议](model-provider.md)，在策略构造时注入 `ModelProvider`，核对请求与当前观测。
- [ ] **实验恢复**。支持暂停恢复时实现 `resume_from_hold()`。使用新绑定的执行器先补读，沿用累计倾倒次数。补读成功前不得再次倾倒。
- [ ] **验收**。覆盖正常、超量、量程外、遮挡、持续倒退和回正失败。每轮只回正一次。读数未知时不沿用历史值加液，动作失败不能归类为读数不可用。

### 王健豪

- [x] **离线总控组装**。默认入口使用分阶段授权。总控向任务模块注入当前设备接口，抓取与归位通过 [StageSession](../controller/adapters/stage.py) 获取会话信息。归位工厂绑定原交接快照和新设备接口。
- [x] **暂停与异常**。暂停时用只读绑定复核持瓶状态。恢复后重建倾倒执行器，提前收尾时从暂停直接转入归位。停止未确认时记录 `stop_error` 并禁止直接重开。
- [x] **离线验收**。覆盖完整任务、旧指令拒绝、暂停补读、提前归位和正式测试断连。模拟任务按目标的 95%～105%（含边界）判断达标，分别记录液量达标和归位完成。

### 液面读数

吕佳恒维护的手机桥沿用 [`GET /read`](../perception/volume/README.md)，本轮无需修改服务或接入 `robot/`。[HttpVolumeReader](../controller/adapters/volume.py) 将通信故障转换为 `error`，倾倒模块决定是否补读或停止加液。[联调测试](../controller/tests/test_http_volume.py)已覆盖四类读数、超时、断连及非法响应。

### 共同确认

- [ ] 抓取、倾倒和归位模块用同一组现场样例确定[两次交接](module-boundaries.md#两次物理交接)的位置、容差及接管条件。
- [ ] 公共执行模块由团队共同维护。真机接入前明确整合人，验证运动学、轨迹监督、控制租约和各设备停止确认，详见[待确认项](module-boundaries.md#待确认项)。

## 离线验证

在仓库根目录运行以下命令。

```bash
python -m unittest controller.tests.test_session controller.tests.test_grasp_adapter -v
python -m controller.run --color blue --target-ml 40 --mode mock
```

测试覆盖交接时拒绝旧帧、同一次交接内连续换帧、暂停期间拒绝动作、归位后撤销倾倒权限和停止后拒绝旧交接。默认任务的 JSONL 日志在 `ready.robot` 中保留会话编号、交接编号和交接帧编号。
