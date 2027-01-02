# 第一版定量倾倒控制

### 串行调用 `pouring.live_cli ... pour`

| 退出码 | 含义 |
| --- | --- |
| 0 | 液量达标，交接复核通过。 |
| 3 | `success=false`、`issue=goal_unreached`，交接复核通过。保留未达标记录，串行总控须独立复核后再决定返程放瓶。 |
| 1、2 | 读数不可用、执行故障、交接未确认或参数等错误，必须中止。 |

0 和 3 均要求未请求异常停止，且退出前重新读取反馈，确认倾倒关节回到参考位、夹爪开度漂移在限值内、底盘停稳。参考位不等于世界竖直，开度稳定也不能单独证明未滑瓶或已停流。
结果 JSON 中的 `exit_code` 与进程退出码对应，复核异常另记 `handoff_error`。参数或写文件失败时可能没有新报告，以本次进程退出码为准。

### 持瓶检查失败时怎样读日志

- `hold_changed` 后的 `stage` 标明失败的检查点。`before_tilt` 和 `after_tilt` 表示倾倒前后，`before_return` 和 `after_return` 表示回位前后，`hold_check` 表示动作之外的持瓶复核。
- 独立脚本打印夹爪初始开度、当前开度、绝对偏差和允许偏差，以及底盘速度 vx、vy（m/s）、wz（rad/s）。`FAILED` 表示该项未通过。J6 为绝对关节角。回位前只复查夹爪和底盘，`last_J6` 为上次关节采样值。
- 总控显示已有的持物、开度、移动和导航反馈。`console_bind`、`console_before_motion`、`console_poll` 分别表示控制台绑定、动作前检查和任务轮询。后台监控拦截时，结果日志的 `rejected_hold` 保留触发拦截的反馈。未知信号不等于静止或持瓶已确认。
- 动作失败时，`last_known_ml` 保存最近有效读数（若有），`measured_ml` 仍为空。`hold_requested` 表示请求保持当前位置，不能据此确认回位或停流。


真机分阶段测试和验收流程见 [`docs/real-robot-pouring-test.md`](../docs/real-robot-pouring-test.md)。

需要按关节角控制持瓶腕部时，参见 [J6 旋转接口与控制台接入示例](../pouring_api/README.md)。默认执行器仍按瓶身倾角控制。

本模块采用混合闭环：VLA可用于回正状态下的小范围预倾倒姿态修正；机械臂随后执行受限短试流，由顶部相机验证液流是否进入量筒。正式定量倾倒仍由确定性的J6脉冲、回正、静置和量筒读数闭环完成。

VLA不能自行宣布对准成功，也不负责决定最终液量。每次VLA修正后必须更新经实测反馈确认的直立参考姿态，并由`ExecutorFlowAligner`重新短试流验证。VLA后端需要实现`VlaMotionBackend.adjust_pour_pose()`；Wall-X或Dream的网络协议和动作播放仍由机器人侧适配器负责。

接入方式：

```python
class WallxBackend:
    def adjust_pour_pose(self, *, request):
        # 采集当前三路图像和机器人状态，把request.instruction提交给Wall-X。
        # 本地执行器必须限制为request.max_translation_mm以内的一次动作。
        # 只有动作完成并保持后才返回True；超时或结果未知必须返回False。
        return run_one_bounded_wallx_adjustment(request)

aligner = ExecutorFlowAligner(
    flow_source,
    probe_profile,
    corrector=VlaAlignmentCorrector(WallxBackend()),
)
```

仓库提供了官方API适配器`WallOssApiClient`和`WallOssVlaBackend`。后端的`observe()`必须返回官方`observation.images`与`observation.state`结构，`execute()`负责把已经限幅的短动作交给机器人执行：

```python
import os

from pouring import WallOssApiClient, WallOssVlaBackend, VlaAlignmentCorrector

api = WallOssApiClient(os.environ["WALL_OSS_API_KEY"])
backend = WallOssVlaBackend(
    api,
    observe=capture_wall_oss_observation,
    execute=execute_wall_oss_action_chunk,
    execute_steps=6,
)
aligner = ExecutorFlowAligner(
    flow_source,
    probe_profile,
    corrector=VlaAlignmentCorrector(backend),
)
```

适配器会覆盖请求中的`instruction`，设置`normalization=provided`和`return_body`，从而禁止服务端返回底盘、头部和升降动作。模型返回后，本地只保留前`execute_steps`帧；非持瓶臂保持不动，两侧夹爪和姿态保持当前反馈值，持瓶臂位置限制在`max_translation_mm`球形范围内。具体机器人动作下发仍必须由`execute_wall_oss_action_chunk()`接入官方client或本地安全执行器。

云端请求与 X1 观测采集复用 [WALL-OSS 公共工具](../docs/wall-oss.md)。在仓库根目录安装依赖。

```bash
python -m pip install -r controller/models/requirements-wall-oss.txt
```

只测试云端连接和报文时，应让`execute()`只保存/打印动作而不下发。空瓶真机测试通过后，才允许把`execute()`替换为机器人动作执行函数。

### X2Robot真机适配

`X2WallOssRuntime`已经补齐三路相机、双臂末端状态采集和受限动作执行：

```python
from pouring import X2WallOssRuntime
from pouring.robot import connect_x2robot

robot = connect_x2robot("192.168.31.124:50051", enable_control=False)
runtime = X2WallOssRuntime(robot, ready.arm, action_hz=10)

backend = WallOssVlaBackend(
    api,
    observe=runtime.observe,
    execute=runtime.execute,
    execute_steps=1,  # 第一次空瓶测试只执行1帧
)
```

只读推理时把`execute`替换为`lambda chunk: print(chunk) or False`，不要调用`runtime.execute`。真机执行会临时切换到末端位姿模式，只控制`ready.arm`对应的持瓶臂，结束后恢复关节位置模式，并检查目标到位、夹爪未改变和另一臂未移动。

### 统一真机CLI

所有命令都从仓库根目录运行。先设置API key：

```bash
export WALL_OSS_API_KEY='...'
export WALL_OSS_MODEL='wall-oss-1.0'  # 可省略，当前默认值即为wall-oss-1.0
export WALL_OSS_EMBODIMENT='quanta_x1_pro/gripper-g'  # 仅限确认匹配 X1 Pro G 型夹爪的设备
```

只采集真实观测，不调用模型、不运动：

```bash
exp/.venv/bin/python -m pouring.live_cli --arm right observe
```

真实观测加云端推理，只保存受限action、不运动：

```bash
exp/.venv/bin/python -m pouring.live_cli --arm right infer
```

空瓶单帧微调，需要在终端输入`MOVE`：

```bash
exp/.venv/bin/python -m pouring.live_cli --arm right adjust \
  --error-x-mm 2 --error-y-mm -1 --execute-steps 1
```

从量筒上方附近开始执行统一闭环：

```bash
exp/.venv/bin/python -m pouring.live_cli --arm right pour \
  --color blue --target-ml 20 \
  --flow-url http://127.0.0.1:8445/read \
  --volume-url http://127.0.0.1:8444/read \
  --start-angle 20 --angle-step 1 --max-angle 35
```

也可以仅按手机相机识别到的量筒示数变化搜索起流角，不启动液流视觉服务或
WALL-OSS。每次短倾倒后回到实测参考姿态，等待读数；相对首次读数增加至少
`--volume-delta-ml` 才判定液体已进入量筒。有效读数没有增加时才按
`--angle-step` 增角；不可读或超量程会有限重读并停止搜索，不会盲目增加角度。
轻微读数下降按读数波动处理并保留历史最大值。检测到增量后，CLI会继续进入常规定量倾倒控制，目标由
`--target-ml` 决定。

```bash
exp/.venv/bin/python -m pouring.live_cli --arm left pour \
  --color blue --target-ml 20 \
  --onset-mode volume \
  --volume-url http://127.0.0.1:8080/read \
  --start-angle 20 --angle-step 2 --max-angle 35 \
  --probe-hold 0.5 --probe-settle 2.0 --volume-delta-ml 0.5 \
  --empty-baseline-zero
```

`--volume-url`必须是手机读数服务在本机可访问的 `/read` 地址。这个方法只能
确认量筒示数增加，不能判断液体是否洒在量筒外；若读数更新滞后，应先调大
`--probe-settle`，不要用更大的角度掩盖延迟。首次真机试验仍须空瓶/封盖、
人工守急停，并根据现场验证设置安全的最大角度。

空量筒没有可读液面时，若读数服务返回`status=below_range`，或明确返回
`status=unreadable, reason=meniscus_not_visible`，可加`--empty-baseline-zero`，
只在起流搜索阶段将其视为0 mL并开始试倾。其他不可读原因不会当作0；一旦
读数高于0，后续低于量程或液面不可见仍会按读数故障停止。此选项无法区分
空量筒和少量液体低于量程，因此只在确认量筒为空时启用。

正式定量阶段也会看每次脉冲后的读数增量：若增量不超过
`--no-change-delta-ml`，下一次脉冲角度增加`--no-change-angle-step`；只有有效
读数没有可检测变化时才加角。有增长时清除连续无变化的角度偏移。角度不会
超过`--max-angle`；到上限仍无变化就回正并以`goal_unreached`结束，不会在上限
重复倾倒。读数不可用会有限重读/暂停，不触发加角。仅独立 CLI 的 `volume` 模式在正式脉冲后将读数下降按波动处理并保留
历史最大有效值；统一总控默认有限补读，持续倒退返回 `reading_unavailable`。

试流默认最多 100 次，可用 `--max-attempts` 调整。试流、角度补偿和正式倾倒合计默认最多 100 次，可用 `--max-pour-attempts` 调整。相邻读数不变或
下降时，下一次正式脉冲默认增加`0.1°`，可用`--no-change-angle-step`调整。

`pour`默认使用视觉模式：从20度短试流，每次增加1度；检测到液流落在量筒外时调用WALL-OSS做不超过3毫米的单帧微调，然后重新试流验证。`volume`模式完全跳过这段视觉/VLA对准流程。运动命令只适用于已经人工抓稳并大致移动到量筒上方的空瓶/封盖首测。

J6每次目标之间按时间线性采样，并带有起步/收尾减速段；默认目标更新频率为
20 Hz、相邻目标变化不超过2度。`--motion-time`（默认3秒）同时控制试流、正式
倾倒和回正的轨迹时长。SDK只提供关节位置目标，没有速度/加速度控制接口，
因此这是近似匀速的目标轨迹，不代表实测关节速度严格恒定；网络/RPC耗时和
机器人控制器内部规划仍会影响实际运动。先用空瓶、低角度和急停监护验证。

## 持瓶臂 J6 现场入口

需要包含 `controller.x1_site` 和 `controller.adapters.vision` 的总控版本。
在 `controller/live.local.json` 设置 `"site_module": "controller.examples.site_pour"`
（与 `pouring.site_pour` 等效），
按照总控文档核实标定、相机、模型和读数服务后，先只检查装配：

```bash
exp/.venv/bin/python -m controller.run --mode live --config controller/live.local.json \
  --color blue --target-ml 40 --check-bindings
```

装配检查不执行粗调或 J6 动作。不要同时启动独立的 `pouring.live_cli`。
总控调用 `build_pulses(task)`，粗调后由 `bind_pulses` 绑定当前持瓶臂的交接数据和共享 wrist。
五步脚本和共享会话使用同一份 [round_trip.args](round_trip.args) 和 [VolumePlan](volume_policy.py)，每轮新建试流规划器，起流后由同一个规划器更新正式档位。单独调用 CLI 的默认参数和液流对准模式保持原有用法。

- 现场先确认空筒。试流阶段在基线未知或仍为零时，低于量程或未见弯月面的读数可按 0 mL 处理。[往返参数](round_trip.args)中的 `--start-angle 20` 指首次试流时 J6 从粗调结束位置相对转动 20°，步长 1°，最多 100 次，检测到 0.5 mL 增量后按剩余量分档。参数与读数规则见[现场往返装配](../docs/live-controller.md#现场往返装配)。
- 共享会话通过 `bind_pulses` 选择 J6 相对角模式。左臂正转、右臂负转，每次从粗调位出发并回到同一位置。内层脉冲执行器在参考位报告 0°，外层 `J6Hold` 仍报告瓶身实际倾角。直接构造 `J6PourExecutor` 时默认保留原绝对瓶身倾角接口。
- 共享总控和独立脚本的 J6 液量模式（`--onset-mode volume`）都对试流和正式倾倒启用[回位后峰值补偿](#回位后峰值补偿)。人工读数模式同样生效。
- 共享执行器按相对角和目标时长计算往返速度，保留 5～20°/s 限速、回执和实测反馈核验。瓶身倾角 70° 用于预测瓶口。J6 相对转角上限由策略给出，当前为 55°。粗调后沿相同方向继续检查关节限位和路径净空，实际可用范围止于首个障碍之前或策略上限。越界时报告请求值、可用值和受限原因。实际轨迹与独立 SDK 路径的差异尚待真机验证。

离线对照测试使用五步脚本预览中的倾倒命令、模拟设备和相同的读数序列。

```bash
exp/.venv/bin/python -B -m unittest pouring.tests.test_round_trip_policy pouring.tests.test_j6_executor
```

## 与统一 controller 的接口

`pouring.integration` 是供任务级控制器使用的正式接口：

- `AdaptivePourController` 实现 `controller.interfaces.PourController` 和
  `ResumablePour`，返回统一的 `controller.types.PourResult`；
- `X2PourExecutor` 将现有 X2Robot J6 原型绑定到一个 `PourReady`、同一
  `RobotSession` 和交接编号，并返回实测 `MotionResult/PourState`；
- 量筒读数统一使用 `controller.adapters.volume.HttpVolumeReader`，旧的
  `pouring.volume_client` 仅为原型 CLI 保留；
- `controller/examples/robot_pour.py` 已改用 `AdaptivePourController`，用于
  无真机的统一接口联调。

需要液流落点闭环时，构造 `ExecutorFlowAligner` 并通过 `aligner=` 注入
`AdaptivePourController`。统一流程会在正式定量倾倒前执行短试流、回正、
读取落点和有限修正。只有液流落入量筒安全区域才继续；对准完成后会先读取
一次量筒体积，把短试流产生的液量纳入控制。恢复暂停任务时不会重复试流。

将 `SourceLevelAnglePlanner` 通过 `angle_planner=` 注入 `ExecutorFlowAligner`
后，试流角不再固定：程序先根据源容器 `fill_ratio` 估算起流角，从估计值
下方开始，每次无液流增加 `search_step_deg`；首次可靠检测到液流后记录并
固定该起流角，后续落点修正复验使用同一角度。达到 `max_angle_deg` 仍未
检测到液流时停止。观测不可用或置信度不足时，仅补读同一轮试流结果，
不增加角度或重复试流。补读次数耗尽后停止任务。

任务级调用必须注入已有会话和 `PourReady`，不能在倾倒模块中建立第二套
控制会话。`X2PourExecutor` 还要求传入实时 `hold_probe`，每次动作前后重新
确认夹持和底盘停止状态；不能用交接时的旧快照代替实时反馈。

## 1. 控制流程

```text
瓶子已抓稳且瓶口已对准量筒
  -> 读取当前体积
  -> 执行一次倾倒脉冲
  -> 回正瓶子
  -> 静置约 2 秒
  -> 再次读取体积
  -> 根据剩余量选择下一档动作或结束
```

该流程刻意不在液体持续流动时读数，因为手机拍照、CV计算和液面稳定均存在延迟。任何读数异常、HTTP超时或量筒超范围都会触发回正与保持。

## 2. 文件说明

| 文件 | 用途 |
| --- | --- |
| `controller.py` | 粗/中/细倾倒状态机和安全处理 |
| `volume_client.py` | `perception.volume` 的 `/read` HTTP客户端 |
| `robot.py` | 模拟适配器和X2Robot关节位置原型 |
| `__main__.py` | 命令行入口 |
| `tests/test_controller.py` | 不连接相机和机器人的单元测试 |

## 3. 安装与液位服务

从仓库根目录安装感知依赖：

```bash
python -m pip install -r perception/volume/requirements.txt
```

手机打开 `CylinderCam`，通过USB连接后启动读数服务：

```bash
python -m perception.volume.hdc_camera --hdc "path/to/hdc.exe"
```

确认接口可用：

```bash
curl http://127.0.0.1:8444/read
```

## 4. 默认模拟运行

默认不连接机器人、不发送任何真机动作，但会调用真实液位接口并打印计划动作：

```bash
python -m pouring --target 40
```

使用辅助电脑提供液位读数时：

```bash
python -m pouring \
  --target 40 \
  --volume-url http://<辅助电脑IP>:8444/read
```

建议先通过人工分次加水运行模拟模式，确认状态机能够从 `below_range`、`unreadable` 和 `ok` 状态正确推进。

## 5. 真机模式

真机模式必须显式传入 `--execute`，并在终端输入 `POUR` 二次确认：

```bash
python -m pouring \
  --target 40 \
  --execute \
  --server 192.168.31.124:50051 \
  --arm left \
  --joint-index 5 \
  --direction 1
```

参数含义：

- `--joint-index`：零起始的倾倒关节编号，默认 `5` 即第六关节；
- `--direction`：倾倒方向。与 `pouring.live_cli` 一致，右臂 J6 默认 −1，其他情况默认 +1。显式指定时以传入的 1 或 −1 为准。
- `--stop-margin` 可为独立入口 `python -m pouring` 指定固定提前停止余量（mL）。省略时按目标的 95% 停止；
- `--settle`：回正后的静置时间，默认 `2 s`；
- `--max-pulses`：最大倾倒次数，默认20次。

当前已验证的远程连接使用SDK 1.1.2和Python 3.12。建议从仓库根目录直接使用同一个环境：

```bash
exp/.venv/bin/python -m pouring.hardware_test status \
  --server 192.168.31.124:50051 \
  --arm both
```

`status`只读取机型、静态信息、电量和关节角，不切换SDK控制模式。关节值同时显示SDK原始弧度和换算后的角度；`--arm both`可用于排除左右臂选择错误。只有带`--execute`的运动命令才进入SDK关节位置控制模式，运动命令必须明确选择`--arm left`或`--arm right`。

粗、中、细三档可直接在命令行微调，无需修改代码：

```bash
exp/.venv/bin/python -m pouring \
  --target 40 \
  --execute \
  --server 192.168.31.124:50051 \
  --fine-angle 2.5 --fine-hold 0.10 \
  --medium-angle 6.0 --medium-hold 0.30 \
  --coarse-angle 10.0 --coarse-hold 0.60 \
  --motion-time 1.5
```

这里的“微调”是调整倾倒动作参数，不是训练或微调神经网络模型。

### 根据源容器液面自适应起流角

如果已经能够得到源容器液面比例，可启用“液面估计初值 + 无出液时递增试探”：

```bash
exp/.venv/bin/python -m pouring \
  --target 40 \
  --execute \
  --server 192.168.31.124:50051 \
  --arm right --joint-index 5 --direction 1 \
  --source-fill-ratio 0.60 \
  --angle-safety-margin 3 \
  --angle-search-step 1 \
  --max-pour-angle 35 \
  --detectable-delta 0.5
```

`--source-fill-ratio`范围为`0..1`。也可以通过HTTP服务提供液面结果：

```json
{"status": "ok", "fill_ratio": 0.60, "confidence": 0.92}
```

```bash
--source-level-url http://127.0.0.1:8445/read
```

程序先用确定性的分段线性规则估算起流角，并从估计值下方开始。每次脉冲后根据量筒体积增量判断是否已经出液；增量低于`--detectable-delta`时，下次自动增加`--angle-search-step`度。达到`--max-pour-angle`仍没有可靠增量会回正并停止。

起流角规划本身不调用模型。HTTP源液面服务只需输出比例；它可以来自传统视觉、人工输入或以后接入的模型。VLA只参与落点偏离后的受限姿态修正，不直接决定起流角或目标体积。

### 试流落点闭环对准

可选的`--flow-url`在正式定量倾倒前执行“短试流、回正、读取落点、微调、重新试流”。视觉服务必须缓存试流期间的结果，并返回已经通过标定转换到机器人对准平面的毫米误差：

```json
{
  "status": "ok",
  "flow_detected": true,
  "inside_cylinder": false,
  "error_x_mm": -6.2,
  "error_y_mm": 3.1,
  "confidence": 0.91
}
```

控制器不会在持续出液时移动机械臂。每次试流后先回参考姿态，再将单次修正限制在默认`3 mm`，累计修正限制在默认`15 mm`。没有检测到液流时安全停止，并要求起流角搜索流程单独提高角度。

模拟执行示例：

```bash
exp/.venv/bin/python -m pouring \
  --target 40 \
  --source-fill-ratio 0.25 \
  --flow-url http://127.0.0.1:8446/read
```

真机没有可靠笛卡尔平移接口时，需要先标定“图像X/Y毫米修正到两个候选关节角”的局部增益，随后显式提供参数：

```bash
--align-x-joint <0到5> --align-x-deg-per-mm <标定值> \
--align-y-joint <0到5> --align-y-deg-per-mm <标定值>
```

未提供完整标定参数时，真机程序会在第一次需要微调时拒绝继续。该近似只适用于当前预倾倒姿态附近的小范围修正；更换持瓶姿态后必须重新标定。视觉服务、手眼标定和实际关节增益目前仍需外部提供。

仓库已提供基于顶部相机的第一版有色液流服务，见`perception/flow/README.md`。它使用`HeadCamera/GetRGBVideoStream`读取头部相机，并将最近一次液流落点通过`http://127.0.0.1:8446/read`提供给本控制器。控制器会在每次试流前调用`POST /reset`清除上一轮缓存。

### 回位后峰值补偿

每次从参考位转出，按原时长保持，再回到同一个参考位。转出角度的偏差不会单独打断回位。确认回位后，用沿倾倒方向的最大实测转角与原目标比较。共享总控使用控制台可用的关节轮询和动作前后反馈，独立 SDK 使用轨迹首尾及换向时的反馈。采样间隔内的峰值可能漏掉。

- **回位验收**使用动作结束后的首次有效反馈。J6 回位允许相对原参考角偏差 ±2°，超差时直接报告失败。下一轮仍按原参考角计算 J6 目标。共享总控仍检查控制台任务成功、停稳及独立的设备反馈。
- **J1–J5 偏差**在独立脚本和共享总控的自动 J6 液量脉冲中，超过 0.5° 时打印 `[WARNING] joint_drift`，包含检查阶段、关节、目标角、实测角和带符号偏差。此项告警不会中止动作或更新参考位。累计偏移可能改变瓶口位置，告警不代表已重新验证净空。
- **峰值验收**要求绝对误差小于 0.5°。少转至少 0.5° 时，每次增加 0.5° 执行角度，最多补偿三次。例如原目标 20°，依次执行 20°、20.5°、21°、21.5°，四次都与 20° 比较。下一个脉冲重新计数。
- 每轮补偿前先回位、静置、读液量。人工读数仍输入量筒当前总量。已达到或超过目标时不再补偿。补偿占用试流或正式倾倒的剩余次数，不能突破总次数、角度和已核验的路径限制。
- 多转至少 0.5°、无法确认转动或三次补偿后仍不合格时，停止并报告原因。控制权丢失、持瓶异常、任务结果不明、关节反馈无效、超出关节限位或 J6 回位失败仍会中止动作。
- 日志 `pour returned` 中的 `target_deg` 是原目标，`command_deg` 是本次执行目标，`peak_deg` 是本轮采样峰值，`error_deg` 是峰值减去原目标，`correction` 是本轮补偿序号。

### 重要安全限制

当前SDK示例只确认了关节位置控制，因此真机适配器采用以下保守方式：

1. 启动时读取当前六轴关节角，记录为“回正姿态”；
2. 每个脉冲只将指定关节移动到相对回正姿态的绝对偏移；
3. 保持短时间后恢复回正姿态；
4. 拒绝超过关节限位的目标。单步运动和初始参考位检查的六轴容差为 0.5°。J6 液量模式按上述规则分别验收回位与转出峰值，J1–J5 的角度偏差按上述规则告警。

`X2PourExecutor` 使用指定关节相对初始姿态的角度估计倾角。该估计依赖人工确认的初始直立姿态，无法独立验证瓶身方向或夹持稳定性。任务级 `ArmRobotPourExecutor` 使用末端姿态和瓶身轴向验证直立状态。两种执行器的离线测试均不能替代真机验证。

独立运行时，关节到位检查的耗时计入脉冲的保持时间。通过 `X2PourExecutor` 运行时，
执行器复用已校验的六轴反馈，并根据上一次检查耗时安排回正前的夹持和底盘检查。
反馈耗时超出预留时间时，回正指令可能延后，需在真机上测量实际延迟。

独立倾倒、试流和硬件测试入口在动作失败后尝试清空动作队列并保持当前姿态，
停止后续动作并报告故障。动作结果无法确认时不自动回正。清空队列失败后仍会尝试保持。
液量或液流观测失败时，异常信息同时保留原始原因及后续回正、保持或清空队列的失败原因。

`pouring.live_cli pour` 中的关节读写、夹爪位置和底盘里程计查询均设置 5 秒的单次 RPC 超时。
倾倒期间遇到通信异常或人工中断时，执行器请求保持并终止会话。结果文件的 `error`
记录原始故障，`stop_error` 记录停止异常。`stop_status=hold_requested` 仅表示已请求保持，
不能据此确认机械臂已经静止。`stop_status=unconfirmed` 表示停止流程出现异常。

首次真机测试必须：

1. 使用空瓶；
2. 由助教确认倾倒关节和正负方向；
3. 专人守急停；
4. 从更小角度开始；
5. 确认瓶口不会撞量筒，机械臂不会进入奇异姿态；
6. 空瓶验证完成后才加入少量水。

`robot.py`中的默认角度只是初始保守参数，不代表已经适配真机：

```python
coarse = 12 degrees, hold 0.8 s
medium = 8 degrees, hold 0.4 s
fine = 4 degrees, hold 0.2 s
```

实际出液通常存在一个起流临界角。现场应根据瓶口、剩余液量和初始持瓶姿态调整这些参数。

统一真机CLI默认会从`--start-angle`开始短试流，并按`--angle-step`递增直到视觉确认起流；
`--onset-mode volume`则以手机量筒示数增量作为起流证据。
检测到的实际起流角会立即刷新正式档位：细档使用起流角，中档为起流角加1度，
粗档为起流角加2度，三者均受`--max-angle`限制；各档保持时间沿用
`DEFAULT_PROFILES`，运动时长使用`--motion-time`。因此正式倾倒不会继续使用
试流前的固定绝对角度。

## 6. 感知状态处理

| 状态 | 控制行为 |
| --- | --- |
| `ok` | 使用 `volume_ml` 计算剩余量 |
| `below_range` | 回正、保持并以 `goal_unreached` 结束，不沿用历史读数继续倾倒 |
| `above_range` | 回正、保持并以 `goal_unreached` 结束 |
| `unreadable` | 回正、静置并有限补读；仍不可读时以 `reading_unavailable` 暂停 |

试流、正式倾倒和补读时，量筒读数达到目标的 95% 就停止加液。目标的 95%～105%（含边界）为达标范围，超过 105% 记为超量。

读数回退与不可读共用同一轮补读次数。补读达标时立即停止加液，超量或超出量程时按未达标处理。首次读数不可用时不会被解释为空筒，也不会触发新的倾倒动作。恢复任务必须先补读成功，并沿用已经累计的倾倒次数。

## 7. 参数标定

建议现场记录每次实验：

```text
动作档位、倾角、保持时间、动作前体积、动作后体积、瓶内剩余量
```

标定顺序：

1. 找到刚开始稳定出液的临界倾角；
2. 标定粗档，使单次增量不会跨过中档区间；
3. 标定中档，使单次增量不会跨过细档区间；
4. 标定细档，使单次增量明显小于允许体积误差；
5. 根据最终误差调整 `stop_margin_ml`。

## 8. 测试

运行倾倒控制单元测试：

```bash
python -m unittest discover -s pouring/tests -v
```

运行感知模块回归测试：

```bash
python -m unittest discover -s perception/volume/tests -v
```

### 8.1 分阶段真机测试

所有真机测试命令和参数：

```bash
python -m pouring.hardware_test --help
```

第一步只连接SDK并读取关节角，不发送机械臂运动命令：

```bash
python -m pouring.hardware_test status \
  --server 192.168.31.124:50051 \
  --arm both
```

第二步测试候选倾倒关节的正负方向。首次只移动2度，并自动回正：

```bash
python -m pouring.hardware_test joint \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --delta-deg 2
```

观察方向错误时，保持关节编号不变，将`--direction`改为`-1`。如果运动轴不是倾倒轴，应停止并更换`--joint-index`，不要扩大角度试探。

第三步抓持空瓶，执行一次最小档脉冲：

```bash
python -m pouring.hardware_test empty \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --level fine
```

第四步加入少量水，测量单次脉冲前后的体积变化：

```bash
python -m pouring.hardware_test pulse \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --level fine \
  --volume-url http://127.0.0.1:8444/read
```

结果默认追加到`pouring/data/pulse_tests.jsonl`，包含动作档位、倾角、保持时间、动作前后体积和体积增量。

空瓶和单次脉冲均验证安全后，重复标定三档动作：

```bash
python -m pouring.hardware_test calibrate \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --levels fine,medium,coarse \
  --repeats 5
```

标定结果默认追加到`pouring/data/profile_calibration.jsonl`，结束时会打印各档体积增量的均值、最小值、最大值和范围。

所有运动子命令都必须同时满足：

- 显式传入`--execute`；
- 在终端输入`MOVE`；
- 工作空间清空；
- 已确认急停负责人；
- `joint`之后确认关节和方向正确；
- `empty`成功后才运行带水测试。

## 9. 当前边界

- 前置条件是瓶子已经抓稳且瓶口完成对准；
- 第一版不负责抓取、搬运和放回；
- Wall-X或Dream仅通过`VlaMotionBackend`执行受限对准修正，仓库尚未绑定某个具体云端协议；
- 没有配置VLA后端时，仍可使用经过现场标定的`JointGainCorrector`；
- 真机倾倒轴、方向、角度和动作完成时间必须现场验证；
- 当前`clear_action_queue()`没有底层队列可清，只保留接口供后续执行器扩展；
- 后续可加入关节到位检测、视觉瓶口对准、流速估计和自适应脉冲参数。
