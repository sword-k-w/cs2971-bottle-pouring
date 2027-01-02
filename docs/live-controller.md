# X1 真机总控入口

`python -m controller.run` 默认使用模拟设备。真机联调可选 `--mode serial` 按组员的五条命令接力，或 `--mode live` 使用公共 `X1Runtime` 统一管理控制权。每次调用只执行一项任务。

## 手机倒偏检测与微调

**默认关闭。** 共享视觉模式和五步串行模式继续通过 `/read` 读取液量。总控不会为倒偏检测请求 `/capture`、发送手机对比图或根据水迹调整持瓶臂和倾角。原有视觉粗调和基于液量的补倒策略保持不变。

以下流程仅在显式添加 `--detect-spill` 时生效。共享视觉模式（`pouring.site_pour` 或 `controller.examples.site_pour`）和五步串行模式均沿用 `--volume-url`、`OPENAI_MODEL` 和 `OPENAI_API_KEY`。该选项不能与人工读数、手动试倒或模拟任务一起使用。

固定读数手机，让刻度、筒外壁、底座和周围托盘同时入镜。先确认同一台相机桥的 `/read` 能读数、`/capture` 能返回完整 JPEG。可用下列命令单独检查取景，替换为现场地址。

```bash
curl --fail http://127.0.0.1:8444/capture -o /tmp/cylinder-view.jpg
```

1. 首次倾倒前拍一张基准图。每次试流、角度补偿和正式倾倒经确认回位、静置后，再拍一张。GPT 对比两图中的新增挂水、水滴或积水，结果记为 `spill_clear`、`spill_detected` 或 `spill_uncertain`。本次后图用作下次基准。单纯补读液量不会重复检测。
2. 出现倒偏时，先读筒内总量。已到停止线或次数用尽就不再调整。若仍需补倒，取消旧起点的角度补偿，不因本次液量未增加而加大角度。GPT 结合手机前后图、机器人四图和 J6 预测规划一次水平平移。手机画面的左右不能直接换算成机械臂方向。
3. 每次微调只执行一步，水平位移上限为 **2 cm**，按合成距离计算。每瓶最多微调两次。执行前检查运动路径，执行后重新采图，复核持瓶、筒口、关节和 J6 净空。通过后更新倾倒起点并重拍基准图。截图、模型或复核失败，方向不可靠，或两次微调后仍倒偏且还需补倒，都会中止自动倾倒。
4. 若 GPT 明确返回 `uncertain`，读数确认仍需补倒时，把上次瓶身相对竖直方向的目标倾角增加 **2°**，按当前持瓶位姿换算 J6 转角。此次不做水平微调，也不叠加欠转补偿或无流增角。日志 `spill_uncertain_retry=1/5` 同时显示瓶身目标和 J6 转角。试流和正式倾倒每瓶合计最多额外重试 **5 次**。若第 5 次重试后仍无法判断且还需补倒，报 `spill_uncertain_retry_limit` 并停止。达到液量停止线、用尽总次数或无法在 J6 限幅及已检查的净空范围内完整增加 2° 时，均不再重试。

每次比图会把两张手机照片发给模型，每次微调还会发起规划和复核请求，增加耗时和费用。倒偏检测只覆盖可见的新增水迹，无法据此确认停流。量筒读数仍由原 `/read` 接口提供。

串行模式由脚本在临时目录中传递本轮粗调记录，第三步用根目录 `.venv` 读取记录并核对持瓶侧和关节。只有微调时才在第三步申请控制台控制权，结束后复核 SDK 关节参考位。不要跨轮复用交接文件。共享模式复用当前会话。

## 人工读数与自动倾倒

在共享模式或串行模式中添加 `--manual-volume`，操作者负责读量筒，机器人继续按原策略试流、补倒、判断是否达标和返程。全程无需网页接管或手机液量服务。仍需配置抓瓶和粗调用的模型凭据。该选项与 `--manual-pour`、`--volume-url` 和 `--read-timeout-s` 互斥，无需加 `--interactive`。

以下两条命令只检查装配或预览，不要求输入读数，也不启动机器人。请按现场修改颜色、原瓶位和目标量。

```bash
.venv/bin/python -B -m controller.run --mode live --manual-volume --scenario test \
  --config controller/live.local.json --color red --position left_near --target-ml 40 --check-bindings

.venv/bin/python -B -m controller.run --mode serial --manual-volume \
  --color red --position left_near --target-ml 40
```

核实机器人地址、托盘起点、空爪、空筒、路径净空及急停值守后，选一个入口执行。共享模式去掉 `--check-bindings`，串行模式加 `--execute`。串行自动倾倒默认使用 `exp/.venv` 运行第三步，开启倒偏检测后使用根目录 `.venv`，保留原有的 `MOVE` 确认和空瓶或封盖测试条件。也可在 `scripts/live-round-trip` 中使用同名选项。

1. 粗调完成后，试流前先读空筒基线，确认量筒为空时输入 `0` 并回车。
2. 每次提示时，观察液面并输入**当前总量**，单位为 mL。若上次为 5 mL、这次为 12.5 mL，输入 `12.5`。试流后可能连续两次要求读数，请每次按实际读数填写。输入无效时会重新提示，期间不会发起下一次倾倒。
3. 输入 `ABORT`、关闭输入或按 Ctrl+C 会中止本轮，不自动返程或松爪。请现场核实停稳及持瓶状态。正常结束无需输入 `DONE`。

共享模式等待输入时仍保留心跳、监督和日志。共享日志和串行倾倒结果用 `volume_source=operator` 标记人工读数。若另行配置了 `flow_url`，共享模式仍按原配置复核停流。

## 手动试倒

共享总控和五步串行模式都支持 `--manual-pour`。该选项只替换自动倾倒，抓瓶、视觉粗调、持瓶返程和原位放瓶仍由原有模块执行。无需手机液量服务，仍需导出 `OPENAI_API_KEY` 和 `OPENAI_MODEL`。视觉步骤会发送相机图像并产生模型费用。`--target-ml` 仍为必填任务参数，手动试倒不会按这个值控制动作或判定达标。

### 先离线检查

下例使用红瓶、左近位，运行前按实际情况修改。共享模式读取本机 `controller/live.local.json` 中的 `server` 和 `console_port`，使用 `pouring.site_pour` 视觉装配。串行模式读取 `ROBOT_IP`，只需根目录 `.venv` 即可运行手动试倒。

```bash
COLOR=red
POSITION=left_near
.venv/bin/python -B -m controller.run --mode live --manual-pour --scenario test \
  --config controller/live.local.json --color "$COLOR" --position "$POSITION" --target-ml 40 --check-bindings

.venv/bin/python -B -m controller.run --mode serial --manual-pour \
  --color "$COLOR" --position "$POSITION" --target-ml 40
```

这两条命令均不连接设备、不调用模型。现场先核实实际瓶位、托盘 1 起点、地图、空爪、关节位置模式、路径净空和急停值守，释放网页控制权。首轮建议用封盖空瓶。两种模式选一种执行，避免同时启动。

- **共享模式**去掉第一条命令末尾的 `--check-bindings` 即执行真机任务。示例的 `--scenario test` 与串行模式一样跳过抓放确认。实验时可换成 `--scenario experiment` 使用模型复核。
- **串行模式**在第二条命令末尾加 `--execute` 才执行真机任务。也可以给 `scripts/live-round-trip` 同时传 `--manual-pour --execute`。不要再单独启动自动倾倒程序。

### 交接与返程

1. 等待粗调成功退出或共享总控打印 `manual_pour_released`。在网页核实控制权已释放后再接管，记下持瓶侧和粗调起点，保持夹持，手动试倒。共享模式显示本次粗调的 J6 起始角。
2. 确认已停流，把持瓶臂恢复到本次粗调的关节起点，保持其余设备位置。等动作结束、整机停稳，在网页释放控制权，再回启动终端输入大写 `DONE` 并回车。随后会自动开始持瓶返程和放瓶。
3. 要结束任务可输入 `ABORT`。任何非 `DONE` 输入、输入流关闭或中断都不会启动返程。终止任务不能代替现场停车。总控没有网页控制权时无法代操作者停车，不会抢回控制权或自动松爪。中断后先在现场处理持瓶状态，重新启动会从头抓瓶。

共享模式在等待期间保留任务和原瓶位记录，停止控制台心跳，继续读取设备反馈。网页释放后重新接管并核实持瓶、停稳和最近粗调的六关节参考位（各关节容差 0.5°）。显式配置 `flow_url` 时仍会复核停流。日志中 `manual_pour=true`、`pour=null`、`goal_reached=false`，成功只表示本次手动流程已完成归位。串行模式依靠独立程序各自重新接管，手动期间没有跨进程监测，返程入口不会比对粗调时的六关节参考位。手动试倒不会更新旧的 `pour-result.json`。

## 五步串行模式

在仓库根目录预览。将瓶位换成抓取前的实际原瓶位。预览无需 SDK、模型凭据或现场配置。

```bash
python -m controller.run --mode serial --color red --target-ml 40 --position left_near
```

入口把任务参数交给 [live-round-trip](../scripts/live-round-trip)，由 Bash 依次运行下表中的原始程序。命令行的 `--robot-ip`（不带端口）和 `--volume-url` 优先于环境变量和[脚本默认地址](../README.md#五步串行总控)。本模式不读取 `live.local.json`。预览时请逐项核对地址、持瓶臂、颜色、瓶位和目标量。右侧镜像参考尚未真机验证。

| 步骤 | 入口 | 交接行为 |
| --- | --- | --- |
| 抓瓶去程 | `grab_and_move.test.live_trip outbound` | 在首次开爪前核对指定瓶位，抓取并完成转运和摆姿 |
| 视觉粗调 | `grab_and_move.test.live_pivot --approach-only` | 按原瓶位同侧臂粗调，总控不额外调用模型拟合瓶轴 |
| 定量倾倒 | `pouring.live_cli pour` | 沿用脚本的相对 J6 转角、空筒基线和量筒增量试流策略，保留 `MOVE` 确认 |
| 持瓶返程 | `grab_and_move.test.live_trip return` | 返程入口独立复核持瓶侧、姿态、底盘停稳、控制权释放和地图起点，通过后执行返程 |
| 原位放瓶 | `grab_and_move.test.live_place` | 用原颜色和瓶位执行放瓶 |

执行前核实所选模式的 Python 环境、模型凭据、空筒、路径净空和急停值守。倾倒入口要求空瓶或封盖测试。满足现场条件后才可在预览命令末尾加 `--execute`。请勿与其他入口同时操作设备。

自动倾倒（含 `--manual-volume`）按本次[倾倒程序的退出码](../pouring/README.md)决定是否进入返程检查。

| 第三步退出码 | 交接结果 | 返程和放瓶均成功后的串行退出码 |
| --- | --- | --- |
| `0` | 液量达标，倾倒交接复核通过 | `0` |
| `3` | 液量未达标，倾倒交接复核通过，保留未达标记录 | `3` |
| 其他 | 立即中止，不启动返程 | 不适用，保留第三步退出码 |

仅第三步自动倾倒允许以 `3` 进入返程检查。其他步骤遇到任何非零退出码均立即中止并返回该步骤的退出码。返程检查或返程执行失败时不会启动放瓶。手动试倒仍按 `DONE` 确认交接。

串行模式保留各程序的设备检查、确认提示和原始输出。抓放和粗调沿用脚本的免确认策略。总控不另开共享租约，不做跨进程持瓶监测或 8446 停流复核。中断后请现场核实停稳、持瓶状态和控制权，禁止盲目重跑。重新启动会从第一步开始。

记录沿用各程序的原生输出，倾倒结果写入 `pouring/data/pour-result.json`，再次写入会覆盖。串行模式不提供共享会话的 JSONL 日志、暂停恢复、场景切换或 `--check-bindings`。下文第 1 至 6 节介绍共享会话和模拟联调。

## 1. 离线检查

运行 `./scripts/x1 demo` 预览完整终端输出。只读观测、租约和单设备调试无需现场抓取模块，见 [X1 设备调试](x1-device.md)。

在仓库根目录使用 Python 3.10 或更高版本。以下命令只解析任务参数与 JSON 配置，不加载现场模块，不创建 SDK 连接，不请求相机桥，也不写实验日志。

```bash
python -m controller.run --mode live --config controller/live.example.json \
  --color blue --target-ml 40 --check-config
```

示例中 `site_module` 为 `null`，因此会显示“尚未配置”。配置格式通过只说明数值与字段可以解析。若直接用该示例启动任务，程序会在连接前退出。

以下回归使用假设备、内存控制台和脚本提供的液量读数，日志写入临时目录。测试覆盖正常任务、暂停恢复、提前归位、控制权丢失，以及计算倾倒目标期间收到停止的情况。

```bash
python -m unittest -v controller.tests.test_live_runner controller.tests.test_live_recovery controller.tests.test_trip_recovery
```

### 往返联调

在仓库根目录运行。默认模拟原瓶位为 `left_near`，也可指定 `left_far`、`right_near` 或 `right_far`。默认使用预设读数，第二条命令显式提供空筒基线、试流读数、静置复读和两次正式倾倒后的读数。

```bash
python -m controller.run --round-trip --color blue --target-ml 40
python -m controller.run --round-trip right_far --color green --target-ml 40 \
  --readings below_range 5 5 25 40
python -m unittest controller.tests.test_round_trip
```

[往返示例](../controller/examples/round_trip.py) 在同一台 `MockRobot` 上执行夹爪动作，按两条地图路线的阶段终点移动，使用合成交接观测、零预倾起点和模拟机械臂。试流和补倒使用 `pouring` 的液量策略。日志中的 `picked position` 与 `place position` 应相同。示例不验证视觉抓放、实车跟踪、碰撞净空、预倾撤离或真实出液。

`--round-trip` 仅用于模拟，不能同时使用 `--gpt` 或 `--mode live`。可用 `--volume-url http://<读数主机>:8444/read` 替换 `--readings`，此时读取真实相机桥，机器人动作仍为模拟，液面变化需由外部提供。模拟示例使用 `empty_baseline_zero=True`，现场空筒判据由业务模块配置。

## 2. 准备本机配置

复制 [live.example.json](../controller/live.example.json) 到 `controller/live.local.json`。本机配置和默认输出路径均已加入 Git 忽略列表。示例中的主机名、端口、标定编号、闭爪开度、关节限位和时间参数需要按现场条件核对。

| 配置 | 用途 |
| --- | --- |
| `server`、`console_port` | X1 SDK 的 `主机:端口` 和控制台 HTTP 端口。控制台默认使用 8088 |
| `site_module` | 可信的本地 Python 模块名，例如 `local_x1`。实际运行时会执行模块代码 |
| `verified_warnings` | 视觉往返任务的本机常驻误报名单，默认空数组。仅在现场逐项核实后填写，须属于 `adapter.benign_component_faults`，且只允许机身和左右夹爪。与现场模块已核实的名单合并使用。换机或故障情况变化时须清空并重新核实 |
| `volume_url`、`read_timeout_s` | 相机桥的 HTTP `/read` 地址与超时。命令行 `--volume-url`、`--read-timeout-s` 可分别覆盖 |
| `flow_url` | 可选的头部相机液流服务。省略或填 `null` 时不检查停流。填 `http://127.0.0.1:8446/read` 等地址后启用返程前复核。手机液量服务仍使用 `volume_url` |
| `status_interval_s` | 终端与日志的状态采样间隔，示例为 1 秒。读取后台缓存，不增加 SDK 请求 |
| `settle_s`、`max_attempts` | 正式脉冲返回后等待读数的秒数和总次数预算（含试流）。示例为 2 秒、100 次。已有本地配置中的较低预算仍生效 |
| `runtime` | 标定编号、关节到达容差、闭爪目标、底盘位置和朝向容差，见 [X1RuntimeConfig](../robot/x1_runtime.py) |
| `supervision` | 心跳、租约、后台采样和通信时限，见 [SupervisionLimits](../robot/supervision.py) |
| `adapter` | 关节和夹爪范围、测量容差与已知良性告警，见 [AdapterLimits](../robot/x1_offline.py) |

共享视觉往返（`build_pulses`，含手动试倒）按每条 SDK 读数的主机接收时间检查时效，沿用抓瓶模块的 2 秒上限。若 `adapter.max_age_s` 更短则沿用更短值。SDK 顺序读取多个设备，整组接收时间跨度超过 `adapter.sync_tolerance_s` 时只记录告警。反馈过期、急停、设备故障和持瓶丢失仍会中止任务。自定义 `build_bindings` 和独立设备工具默认保留原有同步检查。

## 3. 现场模块接口

往返任务可直接提供下节的 `build_pulses(task)`。自定义整套流程时，现场模块导出 `build_bindings(task, progress)`，每轮创建一次。以下是调用约定，函数名应替换为现场实现。该函数只负责装配，设备连接及控制权由总控管理。业务模块在任务执行阶段才调用 `progress("...")` 上报进度。

```python
from controller.live_runner import LiveBindings

def build_bindings(task, progress):
    return LiveBindings(
        pinch_pose=pinch_pose,
        ik=solve_ik,
        grasp_factory=make_grasp,
        hold_factory=make_hold_monitor,
        reset_factory=make_reset,
    )
```

| 接口 | 输入与输出 |
| --- | --- |
| `pinch_pose(side, q, lift_m)` | 返回夹持中心位置和 xyzw 四元数，坐标系为 `chassis_base_link` |
| `ik(side, pose, seed)` | 返回六个关节目标角，单位为弧度 |
| `grasp_factory(devices)` | 返回本阶段的 `GraspController`，可直接使用 `GraspAdapter` |
| `hold_factory(view, ready)` | 返回暂停期间的 `HoldMonitor` |
| `reset_factory(devices, ready)` | 返回归位阶段的 `ResetController` |

各工厂签名见 [live 装配](../controller/adapters/live.py)。现场模块缺失或返回的对象不符合约定时，入口会在连接前退出，不会回退到示例工厂。

### 现场往返装配

[总控装配](../controller/x1_site.py) 复用 [视觉适配器](../controller/adapters/vision.py)、[RoundTrip](../controller/adapters/round_trip.py) 和 [J6Setup](../controller/adapters/approach.py)。抓放确认策略由 `--scenario` 选择，启动和 `--check-bindings` 时都会显示。真机视觉规划会产生模型费用。四路相机、双臂、夹爪、底盘和 J6 共用一个 X1 连接和租约。倾倒阶段只允许持瓶臂做视觉调整，不能开闭爪或回零。暂停时通过只读接口复核持瓶、停稳和参考位。

- 正式测试 `--scenario test` 使用 `ConfirmationFree`（`free`）。抓瓶和放瓶跳过逐步 GPT 确认和人工确认，包括移动、开闭爪、桌面支撑和松爪。现场需事先核实路径净空并值守急停。瓶位识别、动作规划、抓取质量判断、异常重观测和倒液对准仍使用视觉模型。组件告警、运动限制、持瓶反馈和显式启用的停流检查仍然生效。
- 实验 `--scenario experiment`（默认）使用 `AutomaticConfirmation`（`automatic`），由 GPT 复核抓放检查点。`--interactive` 只控制任务暂停后的交互。

**共享会话与独立入口**　两者共用 `run_pick`、`live_round_trip.run` 的去程和返程、`live_pivot.align_prepared` 和 `run_place`。总控提供当前阶段的设备接口和持瓶记录。使用 `build_pulses` 时可选填 `--position`，由抓瓶模块在开爪前核对首帧识别的瓶位。不填时自动识别。正式测试的抓放确认策略与五步脚本一致。默认视觉装配还与脚本共用液量试流和补倒策略。

**准备位与交接**　总控沿用 `grab_and_move` 的双臂目标和 `verify_prepared` 到位检查。参考标定下摆姿后的瓶身倾角约为 22.56°。随后在 `grasp` 阶段运行一次粗调，只允许持瓶臂调整。粗调可按组员算法多轮采图、移动和复核。收到 `j6_ready` 后，交接使用最后一次拟合的瓶轴、瓶口、筒口和实测关节，并与 SDK 反馈比对。`ready.preparation.tilt_deg` 和 `before_pour.angle_deg` 记录粗调后的实测倾角。进入 `pour` 时用同一份结果和预览绑定 J6，无需再次请求模型。

**倾倒与回正**　粗调参考位的瓶身倾角须低于 `J6_POUR_TILT_DEG`（当前为 70°）。该值用于预测瓶口位置，表示瓶轴与竖直向上的夹角。实际起流可能晚于预测。共享倾倒按下述 J6 运动范围执行。脉冲结束后回到粗调参考位，`J6Hold` 复查六关节与夹爪开度。总控确认持瓶和停稳后可带预倾交给 `reset`，撤离、回正、返程和原位放瓶全部由归位流程完成。初次交接的六关节容差为 0.5°。自动液量脉冲期间及回位交接时，J1–J5 偏差超过 0.5° 只记录 `[WARNING] joint_drift`。J6 回位容差仍为 ±2°，持瓶、停稳和瓶身倾角一致性检查保持不变。暂停、恢复和提前收尾沿用最近一次粗调参考位。只有倾倒策略把这个位置视作相对零点。总控记录实测瓶身倾角，普通直立交接仍要求直立。

使用带抓放和粗调依赖的 Python 环境运行以下离线检查。第一条加载仓库标定和运动学，检查参考姿态。第二条使用假设备、合成图像与模型回复。整轮测试使用仓库中的准备位关节目标和瓶身标定，模拟转运、倾倒和交接动作，并覆盖默认不请求液流服务、启用复核后检测到液流时禁止返程等情况。视觉测试需要 Python 3.11+、Pillow、NumPy、SciPy 和 OpenCV。

```bash
python -m controller.x1_site
python -m unittest -v controller.tests.test_vision pouring.tests.test_round_trip_policy pouring.tests.test_j6_executor
```

**液量策略**　现场配置中的 `site_module` 可填写 `controller.examples.site_pour` 或 `pouring.site_pour`。默认视觉装配和五步脚本第三步共用 [倾倒参数](../pouring/round_trip.args) 与 [策略构造函数](../pouring/volume_policy.py)。参数文件只写以空白分隔的选项和值。单独调用 `pouring.live_cli` 时仍可自行指定参数。

- 现场先确认量筒已清空。试流基线未知或仍为零时，`below_range` 和 `unreadable` 且原因为 `meniscus_not_visible` 的读数按 0 mL 处理。断连、超时和其他不可读原因不会转成零。
- 持瓶臂从粗调后的 J6 角出发，左臂正转、右臂负转。试流从相对 20° 开始，每次加 1°，最多 100 次，角度补偿也计入试流次数。每次保持 0.5 秒，返回后静置 2 秒。相对初始读数增加至少 0.5 mL 即判定起流。
- 正式倾倒按剩余液量选择档位。脉冲后允许读数回退，按历史较高值估算剩余量。增量不超过 0.1 mL 时下一次增加 1°。试流、正式倾倒和 J6 角度补偿共用总次数预算，默认 100 次，补读不计次数。`--check-bindings` 输出生效的策略参数，现场配置可缩短总次数或调整正式倾倒后的静置时间。
- 量筒读数达到目标的 95% 后停止加液，包括试流和补读。目标 35 mL 时，33.25～36.75 mL（含边界）记为达标，超过 36.75 mL 记为超量。初始读数已达到停止线时不发起倾倒，报告 `baseline_at_stop_threshold`。次数用尽仍未达标时报告 `attempt_limit`，不再加液。

**对准点与运动范围**　`preview.pour_tilt_deg` 是对准瓶口时使用的瓶身绝对倾角 70°。`preview.end_j6_deg` 表示该预测点对应的关节角。默认共享倾倒还会单独计算 `sweep.end_j6_deg`，即从本次实测粗调位沿倾倒方向可连续到达的最远关节角。策略上限为 J6 相对转角 55°。

- 粗调已经检查过到预测点的路径。若策略需要更大转角，使用同一次拟合的瓶身、筒口和机械臂模型，按至多 0.5° 的间隔继续检查直到策略上限。保持 J1～J5 固定，沿用组员的关节限位、机身和量筒净空检查。整个过程不再请求视觉模型，也不会发出运动指令。
- 若后段有障碍，保留首个障碍之前连续通过检查的范围。`j6_sweep` 记录预计出液相对转角 `onset_delta_deg`、可用相对转角 `available_delta_deg` 和受限原因。仅在请求越界时报告 `tilt_outside_j6_sweep`，不截断或下发这次动作。暂停后重新粗调时重新计算范围。
- 离线示例中，若粗调后仍保持准备姿态和参考夹持关系，左手持瓶从约 48.73° 倾至 70° 需要 J6 增加约 21.27°，右手从约 48.84° 倾至 70° 需要 J6 减少约 21.17°。模拟筒口在预计出液点正下方 90 mm 时，左右臂的可用相对转角均为 47.5°，再转 0.5° 将超出关节参考限位。间距改为 40 mm 时，左右臂均在相对转角 37° 处出现净空不足。实际可用转角依赖本次抓取和筒口位置。通过几何检查不能证明液流落在量筒内。

共享会话按目标转角除以 3 秒设置去程、回程速度。独立入口通过 SDK 分步发送轨迹，两者实际运动时间和速度曲线可能不同。归位阶段负责撤离和回正。

**可选停流复核**　实验与正式测试沿用五步脚本的默认做法，倾倒结束后不单独确认停流。未配置 `flow_url` 时不会请求 8446，也不增加人工确认。日志记录 `reset_handoff no_flow=unchecked`。回到参考位或达到目标液量都不能证明已经停流。

若沿用了填有 `flow_url` 的旧配置，复核仍然启用。要关闭这项复核，可将该字段改为 `null` 或删除。启动和 `--check-bindings` 会显示是否启用复核。启用后，[液流服务](../perception/flow/README.md)在最后一次回到参考位后新开观测窗口。只有确认无流并重新核对当前持瓶反馈后才记录 `no_flow=true` 并归位。检测到出液（`flow_detected`）、观测不可靠（`flow_reading_unreliable`）或服务不可用（`flow_service_unavailable`）均停止返程。补读不会重复倾倒。

自定义模块只需导出 `build_pulses(task)`，不要同时导出 `build_bindings`。以下为接口示意。

```python
from controller.x1_site import Pulses

def build_pulses(task):
    return Pulses(
        bind=bind_pulses,
        planner=new_angle_planner(task),
        probe=probe_profile,
        search=search_config,
    )
```

`planner`、`probe`、`search` 分别使用 `FixedStartAnglePlanner`、`PourProfile`、`VolumeAngleSearchConfig`。可选的 `policy` 提供倾倒模块的 `AdaptivePourConfig`，省略时沿用原总控配置。按 J6 相对转角工作的现场模块设置 `relative_j6=True`，装配会按规划器的最大转角计算运动范围。可选的 `verified_warnings` 默认为空，只能明确列出现场已核实且在配置中登记的常驻误报。需设置 `OPENAI_MODEL` 和 `OPENAI_API_KEY`，核对 `runtime.calibration_id` 与公共标定编号一致。视觉位姿动作走控制台逆解，J6 走关节接口，此装配禁用额外的笛卡尔轨迹执行。

配置完成后可用以下命令加载工厂。它会执行可信本地模块的 Python 代码，工厂必须只负责装配。总控不会开始机器人会话、请求模型或读取液量。

```bash
python -m controller.run --mode live --config controller/live.local.json \
  --color blue --target-ml 40 --scenario test --position left_near --check-bindings
```

| 现场接口 | 总控调用时机与约定 |
| --- | --- |
| `pick(devices, color)` | 抓取阶段调用 `run_pick`，返回带当前会话和首帧瓶位的同侧 `HeldBottle`。总控校验后执行移动准备、去程、移动结束和倒液摆姿，等待双臂任务分别成功。 |
| `observe_hold(devices, held)` | 摆姿后调用 `Vision.align_and_observe` 完成粗调，返回包含 `chassis_base_link` 下瓶口、筒口及粗调结果的 `HoldReport`。 |
| `approach(devices, ready)` | 视觉往返仅在暂停恢复后仍需加液时，用新的持瓶臂授权重新粗调。 |
| `bind_pulses(devices, ready, approach, wrist)` | 初次绑定直接使用交接中的 `ready.preparation.approach`。总控用粗调结果和 `RuntimeJ6Adapter` 构造使用本次运动范围的 `J6Controller`。现场直接返回绑定同一个 `ready` 的 `PourExecutor`，负责把策略角度和速度转换为可执行动作、等待 Future 和复核反馈。 |
| `confirm_no_flow()` | 可选。视觉交接启用复核时，在正常结束或暂停收尾后调用。只有返回 `True` 才交给 `reset`。 |
| `place(devices, held)` | 归位流程用归位阶段的新授权完成撤离、回正、回程和移动结束，总控再把同一份抓取记录传给 `run_place`。放置、撤离和释放核验均完成后返回。 |

所有动作回调同步完成，失败须抛出异常。禁止在总控租约内启动自行接管的 `live_trip`、`live_pivot`、`live_place` 或独立倾倒 CLI。底盘健康、导航、避障与路线定位检查仍须通过。

### 视觉往返的定位恢复

使用 `build_pulses` 的视觉总控自动启用[受监督的往返流程](../controller/adapters/live_trip.py)。实验和正式测试共用 [live_trip 的定位恢复流程](../grab_and_move/test/live_compare.py)，无需增加参数。

- 每个 SDK 路线通道通过后台线程持续读取 `GetPoseStream`，只保留最新一帧，每帧最多取用一次。接管后和速度指令应答后丢弃此前缓存的帧。定位重启、底盘通道重建和退出路线时关闭旧订阅。持瓶行驶时等待新帧的上限仍为 100 ms，仍按机器人时钟检查帧龄和时间戳，断流时沿用原有停车流程。
- 共享路线检查复用 SDK 后台监督已验收的 `RobotStatus`，按该状态自身的接收时间检查，最多允许 500 ms，现场配置更严格时取较小值。速度监测未启用时，静止检查遇到过期状态会通过原监督会话补采一次，再核对任务授权、时效和安全状态。补采后仍过期、时间戳缺失或在未来时，报 `stale_route_status`。行驶及速度监测期间不等待补采。控制台仍独立检查夹持、控制权和里程计停稳。
- 去程先核对四路相机、双爪空载、停稳和托盘 1 起点。去程终点和回程起点使用[持瓶侧对应的托盘 2 停靠点](../grab_and_move/README.md#五阶段跟踪与离线仿真)，续跑也按原持瓶侧核对。回程在升降前核对原瓶位同侧爪持瓶、停稳和托盘 2 起点。两段均在升至 50 cm、双臂回零后复核关节任务与地图，移动结束后核对 40 cm 高度。去程另做倾倒准备位和 `live_pivot` 预检。
- 每轮定位检查要求连续 3 帧有效地图位姿。连续两轮没有新位姿时，确认停稳、地图可用和控制权空闲，按原流程启动一次 `tray_map_01` 定位。行驶中断流时先停车、退出速度模式并核实停稳和释放，再复核原阶段。中途续跑按最新地图位姿计算剩余转角或重新投影到当前行驶段，不限制相对旧断点的位移和航向差。短暂的只读反馈异常可以在零速后原地复核。
- 行驶中普通反馈中断且零速已应答后，原控制权下只读复核最多 20 次，总时限 6 秒，先到者为准。首轮等待 0.1 秒，之后每轮等待 0.2 秒。等待读数和停稳采样也计入时限。看门狗复核、定位复核和重新接管仍各受原有 3 次上限约束。收到新的行驶指令应答或完成阶段验收后，下一次中断重新计数，独立断流不设频率上限。非零速度指令应答不明、定位启动应答缺失、持瓶异常、偏离当前阶段的参考路线或转向区域、未确认停车或意外丢失控制权都会中止。不会重发运动或重做抓瓶、倾倒。进程退出后，普通启动命令会开始新任务。符合下节条件的持瓶行驶断点可显式续跑。
- 零速已应答后，路线停车复核遇到心跳超时时，先只读确认原控制权和速度模式，再重试心跳。成功后重新检查地图、里程计、持瓶和停稳。沿用原有恢复次数和时限，期间不重新接管。此规则不改变总控后台的会话监督。
- **停车复核已通过、准备恢复行驶时**，若首帧又报告移动，或相对原停稳点偏差超过 2.5 cm 或 3°，保持零速继续等待。此处不受普通只读重连的 20 次或 6 秒上限限制。持续报告移动、位姿未回到原停稳范围或读取短暂中断时重新累计稳定帧。原控制权、速度模式、持瓶和安全检查仍须有效。地图和里程计须连续至少 4 帧、至少 0.35 秒内各自稳定在 5 mm 和 0.5° 以内，再以新帧核对发车条件。程序可能自动恢复运动，值守期间保持净空，按 Ctrl+C 中止。等待记录见 `resume_waits`。
- 停车复核时若相邻地图帧间隔超过 250 ms，程序在原控制权下丢弃本轮采样，使用剩余次数重新复核。行驶中若仅地图帧间隔超过 250 ms，立即发零速，丢弃超时帧，复核停稳、持瓶、定位、控制权和当前路线后再继续。位移和转角检查最多按 250 ms 计算，超限仍中止。速度看门狗仍为 250 ms。
- 检查和行驶期间保留总控的底盘独占授权，单次授权最长 900 秒。计划内释放控制台时会短暂显示 `控制权=False` 和未知心跳，后台仍检查设备反馈、持瓶和动作期限。重新接管后须通过心跳和令牌归属检查。中断、定位重启与续跑阶段见 `logs/live.jsonl` 的进度事件。
- 正式测试使用免确认抓放和 `align(..., approach_only=True)` 粗调。交接复用粗调结果并核对 SDK 反馈。

### 共享总控行驶或视觉粗调中断后续跑至放瓶

适用于 `--mode live` 的视觉往返任务（现场模块提供 `build_pulses`）。同一条命令根据日志识别方向。两种方向均在原瓶位放瓶、撤离、释放核验通过后才报告 `completed=True`。中途遇到新故障仍会按原流程停止。

| 原中断位置 | 续跑内容 |
| --- | --- |
| 持瓶去程 `to_tray_2` | 跳过抓瓶和移动准备，完成余程，降至 40 cm，摆好倒液准备姿态，重新视觉粗调，按原模式倒液，回程并放瓶 |
| 视觉粗调 `approach` 等待 GPT 超时或连接失败 | 保持 40 cm 倒液准备位，跳过抓瓶、去程和摆姿，重新采图、拟合持瓶姿态、粗调、倒液、回程并放瓶 |
| 持瓶回程 `return_home` | 保留原倒液结果，直接完成余程，降至 40 cm 并放瓶。不会再次抓瓶、粗调、读液量或倾倒，未达标的结果不会改为达标 |

使用本次任务的原始 JSONL 日志。下面以正式测试、人工读数为例，沿用原任务的颜色、目标量、原瓶位、场景和读数模式。原先自动识别瓶位时，续跑须显式填写已识别的 `--position`。原先用手机读数时去掉 `--manual-volume` 并保留原液量服务参数。原先手动试倒时改用 `--manual-pour`。

```bash
resume_args=(
  --mode live --config controller/live.local.json
  --scenario test --manual-volume
  --color "$COLOR" --position "$POSITION" --target-ml "$TARGET_ML"
  --resume-drive logs/live.jsonl
)
# 第一步，离线检查最后一次任务和断点链
.venv/bin/python -B -m controller.run "${resume_args[@]}"
# 第二步，现场只读核对，不接管、不请求模型
.venv/bin/python -B -m controller.run "${resume_args[@]}" --check
```

`--check` 始终只读。如果检查通过，或唯一失败项是整轮都未收到有效地图位姿，可继续做现场核实。确认整机已停稳、未移车、原爪仍夹稳原瓶、另一爪空载、原瓶位空闲，其他故障已排除。持瓶行驶断点要求瓶身直立，视觉粗调断点要求仍在倒液准备位且尚未倒液。去程和粗调续跑还需确认量筒为空。核对地图、独立停车通道和全程净空，关闭内置导航并安排实体急停值守。单独执行下方命令，确认提示无误后输入 `RESUME`。确认覆盖剩余流程，原有的人工读数、手动试倒和抓放确认策略仍生效。

```bash
.venv/bin/python -B -m controller.run "${resume_args[@]}" --execute
```

- `--execute` 在输入 `RESUME` 前只读。确认后锁定日志，重新核对断点和持瓶姿态，再从头采样。若连续两轮（每轮 3 次）均无有效地图位姿，程序会核实停稳和地图列表，临时接管启动 `tray_map_01` 定位，释放控制权后检查定位流，再重新核对三帧断点位置和持瓶姿态。启动应答丢失时不重发。新会话开始前复核失败不会消耗断点。已验收终点的独立停车复核后也支持按需恢复定位。
- 只接受原始日志内最后一次任务，校验同机、同标定、同任务、原侧持瓶和路线阶段。支持行驶中定位或控制台读取恢复耗尽，以及控制权已释放的交接期间后台反馈失败（`feedback_failed`、`action_interrupted`、`no_lease`）。要求路线已停稳、控制权已释放，且读取中断能对应最后已应答的速度指令，或已有完整终点验收记录。
- 如果持瓶行驶中断后已经确认停稳和释放，三帧地图复核通过，但重新申请控制权返回 `console_control_acquire_failed`，仍使用原日志和上述命令。程序在重新接管前会重置停稳和释放标志。仅当本轮没有取得新控制权的确认、最后一条非零行驶指令在 250 ms 内得到应答、中断记录和三帧复核均吻合时，才允许进入现场检查。原日志仍保留最终停稳和释放未确认的状态。先现场确认整机已停稳、原爪仍夹稳原瓶、另一爪空载、没有移车且控制权空闲，再运行 `--check`。输入 `RESUME` 前后都须读到三帧新地图位姿，每帧与接管失败前复核位置的偏差不能超过 2.5 cm 和 3°。这两次检查不会自动启动定位。检查失败时停止，勿从头抓瓶或编辑日志。
- 旧版总控报 `恢复前底盘未停稳` 时可用同一命令复核。必须有已应答的非零指令、与其匹配的成功停车复核、尚未发指令且报告移动的最后一帧，以及最终停稳和释放记录。末帧及重新采集的三帧均须在原停稳点 2.5 cm、3° 范围内。请先现场确认整机停稳、夹持可靠且没有移车。
- 旧日志报 `地图位姿跳变或断帧` 时，使用同一个 `--resume-drive` 命令。程序核对路线摘要与停车释放记录，检查同阶段最后两帧。只有前一帧的非零指令在 250 ms 内已应答、末帧尚未发指令、地图时间戳间隔超过 250 ms 且位置和角度都未跳变，才允许从前一帧的阶段进入现场复核。按新位姿计算余程。返程保留已有倾倒结果，回到原瓶位放瓶。
- 旧版持瓶去程或回程因 `阶段超时` 退出时，仍用上面的命令和原日志。路线摘要与行驶记录都须显示 `RobotError 阶段超时`，最后一条非零速度指令须在 250 ms 内明确应答，且已确认底盘停稳、控制权释放。按最新三帧地图位姿计算中断阶段余程，跳过已验收阶段，后续流程继续至放瓶。其他超时不按此规则处理。
- 视觉粗调断点须有成功的去程、原瓶位、持瓶记录和等待模型期间的反馈。旧版只记终点复核成功时，可从同一条续跑链的上一轮恢复原瓶信息。只接受未进入倒液、仍在准备位的模型请求超时或连接失败。双臂采样须在准备角度 ±3° 内，各关节相对首帧变化不超过 0.5°。现场重新核对最后的关节任务、双臂停稳、40 cm 高度、双爪、地图终点和独立停车通道。若已执行粗调位姿动作、持瓶异常或已开始倾倒，禁止从这里续跑。再次在原准备位等待模型超时时，使用同一命令复核最新断点。
- 去程或回程终点已验收、尚未执行移动结束摆姿时，可以用同一命令续跑。若最近一次只做了停稳验收，没有新的行驶采样，总控会追溯上一轮的终点零速应答。确认后重新验证独立停车、三帧终点位姿、双臂、升降和夹持，跳过该段行驶，不切换速度模式。去程到站后从降至 40 cm 和倒液准备继续，回程到站后降至 40 cm 并原位放瓶。
- 行驶断点检查 50 cm 升降高度（±5 mm）和双臂回零（±3°）。所有断点均要求原夹爪开度偏差不超过 0.04 rad 和连续三帧地图位姿。确认后重新检查并新建会话。实际发车前验证独立停车通道，从当前地图位姿计算剩余运动，不重播旧指令。路线底盘停稳记录不能代替整机停稳确认。
- 续跑核对 50 cm 持瓶姿态时，若等待 5 秒后仅机械臂 `mode` 仍缺失或过期，程序通过同一台机器的 SDK 只读查询一次 `GetManipulatorControlMode`，不发送切换模式命令。必须读到关节位置模式 1，并在 2 秒内重新取得其余必要反馈。如控制台恢复更新，两边必须一致。读数冲突、超时或其他必要反馈缺失均中止。输入 `RESUME` 前检查失败不会消耗断点。
- 续跑追加到同一文件，通过 `resume_run_id` 关联前一次任务。再次发生可恢复的行驶中断时继续使用同一文件，保留完整记录。不要截断日志、换用旧副本或用普通启动命令从中途重跑。上述跨进程流程只经过离线模拟测试。

### 持瓶监测

视觉总控按 [live_trip](../grab_and_move/test/live_trip.py) 的持物规则，从抓瓶完成开始，去程、倒液准备、视觉对准、J6、暂停和返程共用本轮信号记录。放瓶接手后按实际夹持臂检查，允许计划内的松爪和换手。

- 整机 `is_holding_object` 一直缺失时保留 `UNKNOWN`，首次提醒后依靠持瓶爪的实时开度。开度必须 ≥ 0.10 rad，且与全开限位相差 > 0.10 rad。控制台有实测限位时使用该值，默认全开 1.526 rad。
- 明确未持物、曾确认持物后信号消失、开度越界或未能取得有效的开度反馈都会中止。持瓶记录本身不会把未知信号变成已确认。仅凭开度不能识别开度不变的滑脱，现场须持续监护。
- 普通转运和 J6 脉冲按实际开度范围监测。粗调按 `live_pivot` 另检查开度与该次进入视觉监测时的偏差不超过 0.04 rad。同一交接时刻的 SDK 与控制台读数仍须一致。该设置不改变独立断点恢复和关节到位检查。

每轮新建 `FixedStartAnglePlanner`，与 `VolumeAngleSearcher` 共用探测及正式档位。试流计入总次数，正式脉冲与试流采用同一动作时长。默认从手机 HTTP 服务读数，选择 `--manual-volume` 时从终端读数。读数不可用时不自动发撤离动作，核实持瓶臂仍在粗调参考位后可按交互实验规则暂停。恢复后先补读，仍需加液才重新粗调并更新参考位。正式测试或未启用交互时保留原始读数错误并终止本轮。

### 在同一任务中保留原瓶位

使用 `pick_bottle` 的现场模块可在每次 `build_bindings` 中创建一个 [BottleTransfer](../controller/adapters/bottle_transfer.py)，将它的两个工厂配对使用。以下两个现场类分别负责抓取转运和返程放回，仍由现场模块提供。

```python
from controller.adapters.bottle_transfer import BottleTransfer
from controller.live_runner import LiveBindings

def build_bindings(task, progress):
    transfer = BottleTransfer(SiteGraspBackend, SiteReset)
    return LiveBindings(
        pinch_pose=pinch_pose, ik=solve_ik,
        grasp_factory=transfer.grasp_factory,
        hold_factory=make_hold_monitor,
        reset_factory=transfer.reset_factory,
    )
```

1. `SiteGraspBackend(devices)` 在 `grasp_and_transfer` 中将本次 `pick_bottle` 返回的 `HeldBottle` 保存到 `self.held`，照常返回 `HoldReport`。总控先通过 `GraspAdapter` 验证持瓶交接，再核对会话、持瓶臂、颜色和首帧瓶位。左右瓶均在同侧桌面暂放并重抓，由原瓶位同侧爪持瓶交接。原位缺失或信息冲突会在倾倒前终止任务。
2. 暂停后恢复倾倒或提前归位都保留同一记录。归位工厂核对当前设备授权和原始 `PourReady`，只向 `SiteReset(devices, ready, held)` 交付一次记录。`held.initial_detection.position` 指向抓取前的托盘位置。返程和放回时使用归位阶段的新观测核验持瓶和支撑条件。

记录只保存在本次任务的内存中，进程重启后失效。离线运行 `python3 -m unittest controller.tests.test_bottle_transfer` 可验证四个瓶位及异常路径，测试使用模拟抓放动作。

### 在同一会话中调整移动和倒液姿态

现场抓取模块在确认持瓶后，可通过[控制台适配器](../controller/adapters/console.py)调用移动前后及倒液姿态程序。下例展示自定义模块直接使用 `move_base` 的调用顺序，不含上面的自动定位与续跑流程，`devices` 来自当前阶段的工厂参数，`held` 是该会话的 `HeldBottle`。调用会驱动升降、双臂和底盘。姿态适配器仅通过假设备验证，持瓶全程尚未实测。路线的现场条件见[移动模块说明](../grab_and_move/README.md)。

```python
from controller.adapters.console import RuntimeConsoleAdapter
from grab_and_move import finish_move, move_base, prepare_move, prepare_pour_pose

console = RuntimeConsoleAdapter(devices)
prepare_move(console, held)
move_base(devices, "to_tray_2", held=held)
finish_move(console, held)
prepare_pour_pose(console, held)
```

适配器只接受当前 X1 抓取或归位阶段的设备视图。归位时用新阶段的 `devices` 重新创建适配器。传入主机地址会启动独立控制台会话，与总控的租约冲突。总控统一申请控制权、维持心跳、停止和释放。每次姿态调用各占用一次动作授权，期间其他动作和阶段切换均被拒绝。适配器的 `timeout_s` 默认 180 秒，分别监督每次 `control()` 内的序列。倒液姿态调整后应重新采集交接观测。

`prepare_move` 先升至 50 cm，再依次让右臂、左臂回零。`finish_move` 只降至 40 cm。两者都等待每项任务进入 `succeeded`。升降期间交替查询升降和双臂页面，核对完成后的新读数，允许高度误差 5 mm。回零冲突或升降应答丢失会中止序列，不自动重发。传入 `HeldBottle` 时按[持瓶监测](#持瓶监测)处理整机信号和开度。

`prepare_pour_pose` 默认沿用进度判定。检查通过且进度达到 100% 时，即使任务仍为 `running`，也会从持瓶臂切换至观察臂，观察臂进度达标后返回。传入 `wait_for_success=True` 可额外等待每臂成功。关节误差仅用于诊断。若观察臂提交明确收到 HTTP 409 且持瓶臂任务仍在运行，模块等同一任务成功后重试一次。发送结果不明时停止且不重发。单臂超时由原模块计算。

离线回归使用 `python3 -m unittest controller.tests.test_console`，也已纳入 `./scripts/check-x1`。

## 4. 现场执行

仅在获得真机授权、操作员在场且量筒已确认清空后使用。初始液量按 0 mL 记录。下方命令会尝试获取控制权并执行动作。

```bash
python -m controller.run --mode live --config controller/live.local.json \
  --color blue --target-ml 40 --scenario experiment --interactive
```

支持红、绿、蓝、黄四种颜色，参数分别为 `red`、`green`、`blue`、`yellow`，目标为 5～50 mL。实验场景可启用交互暂停。正式测试把上例的 `--scenario experiment --interactive` 换成 `--scenario test`，启动时应显示 `scenario=test 抓放确认模式=free`。读数中断后结束本次任务。真机入口不接受模拟读数 `--readings` 或模拟抓取规划 `--gpt`，仅在上述计划内交接和受监督的路线恢复中重新接管，任务异常退出后不会自动重启。

交互实验中，读数中断且持瓶状态核验通过后，终端会提示选择下一步。暂停期间后台仍维持租约并监督反馈。

| 选择 | 行为 |
| --- | --- |
| 1 检查 | 复核会话与持瓶状态，保持暂停 |
| 2 继续 | 复核后先补读，沿用已倾倒次数和上次有效读数，再决定是否继续加液 |
| 3 收尾 | 复核后直接归位，最终液量保留为未知。归位成功时记录 `completed=true`、`goal_reached=false` |
| 4 终止 | 请求停止，不执行归位或松爪动作 |

若已停止、丢失控制权或明确失去夹持，继续和收尾均会被拒绝。停止会撤销后续动作授权，已经发出的指令是否停稳仍需单独确认。

入口使用实测优先策略，运动、接触或健康未知时原样显示。终端的连接和控制权表示本地会话及心跳状态，心跳距今按上次正常返回计算。末次反馈可能早于断连或关闭，不能用旧采样确认停稳。

## 5. 实验记录

默认追加到 `logs/live.jsonl`，可用 `--log` 指定独立文件。每行含 UTC 时间、`run_id`、`mode` 和 `kind`。首行记录参数与标定编号，设备会话建立后可按 `session_id` 关联采样和结果。

- `start` 记录任务、场景和生效参数。日志无法打开时不会连接设备。
- `event` 记录阶段、动作进度、倾倒次数与目标角度。`idle` 记录未收到新步骤报告的提醒，附本阶段最近步骤、设备、执行状态和最近一次反馈。提醒复用已有采样，不触发停车。长时间抓瓶或摆姿期间也可能收到提醒，可对照相邻 `sample` 检查关节变化。
- `sample` 记录连接、控制权、心跳、当前设备、请求编号、双臂、夹爪、底盘、头部、升降及告警。终端用 `?` 表示缺测，JSON 保留 `null` 或 `UNKNOWN`。
- `lift_check` 记录升降两路高度不一致时的原始读数、主机接收时间和时间差 `skew_ms`。仅当控制台升降任务仍在执行、唯一拒绝原因是两路高度不一致且本轮还有时间时，连续重读关节和升降各一次。重读通过记为 `resampled`，只表示这一帧反馈可用。不会重发动作，静止时的一致性检查和动作结束后的目标高度检查照旧。
- `route_feedback` 在持瓶去程或返程退出后写入，包括失败退出。`console_errors` 记录控制台请求异常和夹持遥测失效，`feedback_errors` 记录行驶阶段和采样耗时，`recoveries` 记录逐次复核结果。`map_interruptions` 和 `read_interruptions` 记录退出速度模式后处理的中断。缺少某类记录表示本段未记录该类事件。
- `reading` 每次实际读取一行，包含目标、读数、状态与原因。补读不增加倾倒次数。
- `result` 分别记录归位完成、液量达标、失败阶段、失败步骤、停止证据与运行时错误。即使退出时抛出 `StopUnconfirmed`，原始任务错误仍会保留。

**排查路线中断**　按 `run_id` 和路线查看 `route_feedback.console_errors`。失败请求记录接口 `endpoint`、主机单调时钟起点 `started_s`、耗时 `elapsed_ms` 和实际传入的超时值 `timeout_ms`。行驶时超时值可能因预留停车时间而缩短。收到响应后发现夹持读数过期的记录没有请求超时值。

只读请求返回 HTTP 502、503 或 504 时，记录 `http_status` 和 `category`。从当时可读的响应正文中最多取 2048 字节匹配已知错误，如 `read_pending`（上次读取仍在等待）和 `deadline_exceeded`。未匹配或正文尚未到达时记 `unknown`。不等待正文，不记录响应原文、请求体或令牌。最近一次 SDK 状态读取的起止时间为 `sdk_status_started_s` 和 `sdk_status_finished_s`，与 `started_s` 使用同一主机时钟。结束时间为 `null` 表示记录时仍在读取。时间重叠不能单独证明请求冲突。

**核对停止结果**　路线失败时，`route_stopped` 和 `route_released` 仅表示该段路线的底盘停稳与控制权释放复核。整机停止请求见 `stop.request_status`，整机停稳确认仍以 `stop.confirmed` 为准。`no_lease` 表示交接期间未确认控制权，公共执行层没有发出整机停止请求。`sent` 表示请求已发出，仍需检查停稳证据。`partial`、`unavailable`、`unknown` 分别表示部分设备确认已发送、无法取得请求证据、发送情况未知。整机停稳未确认时须现场核实。

退出码 0 表示离线配置检查通过，或实际任务成功且日志写入正常。1 表示任务、运行时或记录失败，2 表示参数或配置有误。

## 6. 实验日志汇总

在仓库根目录运行。汇总只读取本地文件，无需现场配置、机器人或相机服务。第一条命令使用默认任务日志 `logs/live.jsonl`。第二条读取多个日志，按运行模式和场景分组，并将每轮结果写入新文件。

```bash
python3 -m controller.summary
python3 -m controller.summary logs/*.jsonl --csv logs/runs.csv
```

每个 `run_id` 占一行，普通模拟总控的单行结果使用 `session_id`。相同记录只计一次，编号相同但内容冲突时中止。设备调试中的 `demo` 计入模拟任务，单设备动作、只读观测和租约验证不参与统计。损坏的 JSON 行会提示文件和行号。仅有任务开始记录时标为“缺结果”，不参与程序成功比例或均值计算。

- `elapsed_s` 为起止时间差，包含暂停等待。没有起止时间时留空。单行模拟日志采用首尾事件时间。
- `attempts` 统计倾倒，补读不增加次数。`pauses` 只统计进入暂停状态的次数。
- `measured_ml` 取最终程序读数，读数未知时留空，保留此前读数的任务也遵守这条规则。`relative_error_pct` 为液量差绝对值除以目标液量再乘 100。组均值只使用有最终读数的轮次。
- `success`、`completed`、`goal_reached` 分别表示程序成功、归位完成、程序判定液量达标。失败阶段、任务原因、停止证据和运行时错误分列保留。
- `failed_at` 保留状态机阶段，`failed_step` 取该阶段本次进入后最后可识别的步骤，恢复提示和告警不会覆盖步骤。例如 `GRASPING` 下的 `pick`、`prepare_move` 和 `to_tray_2` 分别表示抓瓶、移动准备和持瓶去程。无法判断时留空。旧日志可从结果内的事件和同轮、同方向的路线记录补齐。CSV 另列 `route_stopped`、`route_released`、`stop_request` 和 `stop_confirmed`，缺失证据留空。

如有裁判实测值，可在导出的表中填写真机任务的 `judge_ml` 列，保留完整 `run_id`，另存为 UTF-8 CSV。也可以单独准备仅含 `run_id,judge_ml` 两列的文件。空读数跳过，模拟任务、找不到对应任务或同一轮有多条读数时拒绝关联。

```bash
python3 -m controller.summary logs/*.jsonl --judge-csv logs/judges.csv --csv logs/review.csv
```

`judge_error_pct` 单独计算裁判读数的相对误差。裁判读数不会覆盖程序结果，工具不自动判分。导出不会覆盖已有文件。`logs/` 下的 CSV 仅用于本地记录。
