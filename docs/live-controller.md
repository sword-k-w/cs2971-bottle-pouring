# X1 真机总控入口

`python -m controller.run` 默认使用模拟设备。显式选择 `--mode live` 后，入口使用公共 `X1Runtime`、现场业务模块和 HTTP 液量读数。每次调用只执行一项任务。视觉抓放、持瓶观测和粗调已在假设备上联调。总控接受现有双臂倾倒准备位。倾倒的角度转换仍待真机接入。倾倒结束后回到粗调参考位，总控检查停流、持瓶和停稳后带预倾交给归位流程，由归位流程接手撤离、回正、返程和原位放瓶，倾倒模块不提供单独的 restore。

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
python -m unittest -v controller.tests.test_live_runner controller.tests.test_live_recovery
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
| `volume_url`、`read_timeout_s` | 相机桥的 HTTP `/read` 地址与超时。命令行 `--volume-url`、`--read-timeout-s` 可分别覆盖 |
| `flow_url` | 停流检查服务的 HTTP `/read` 地址，默认 `http://127.0.0.1:8446/read`，与手机液量 8444 不同。总控在带预倾交接前用它新开一次观测窗口确认 no_flow |
| `status_interval_s` | 终端与日志的状态采样间隔，示例为 1 秒。读取后台缓存，不增加 SDK 请求 |
| `settle_s`、`max_attempts` | 回正后等待读数的秒数和最多倾倒次数 |
| `runtime` | 标定编号、关节到达容差、闭爪目标、底盘位置和朝向容差，见 [X1RuntimeConfig](../robot/x1_runtime.py) |
| `supervision` | 心跳、租约、后台采样和通信时限，见 [SupervisionLimits](../robot/supervision.py) |
| `adapter` | 关节和夹爪范围、测量容差与已知良性告警，见 [AdapterLimits](../robot/x1_offline.py) |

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

[总控装配](../controller/x1_site.py) 复用 [视觉适配器](../controller/adapters/vision.py)、[RoundTrip](../controller/adapters/round_trip.py) 和 [J6Setup](../controller/adapters/approach.py)。抓放沿用原程序的 GPT 检查点，拒绝、超时或反馈异常会停止，真机模式会产生模型费用。四路相机、双臂、夹爪、底盘和 J6 共用一个 X1 连接和租约。倾倒阶段只允许持瓶左臂做视觉调整，不能开闭爪或回零。暂停时仅从反馈复核持瓶与直立。

**准备位与回正**　总控沿用 `grab_and_move` 的双臂目标和 `verify_prepared` 到位检查。按参考标定计算，准备位瓶身约倾斜 22.56°。交接时用新图像拟合当前瓶轴，按瓶身三维包络检查量筒净空，再与 SDK 反馈比对。粗调起点须低于组员程序的预计出液角 `J6_POUR_TILT_DEG`（当前 42.5°）。初始倾角写入 `ready.preparation.tilt_deg` 和 `before_pour.angle_deg`。脉冲结束后回到粗调起点，`J6Hold` 复查六关节与夹爪开度。总控确认停流、持瓶和停稳后带预倾从 `pour` 交给 `reset`，撤离、回正、返程和原位放瓶全部由归位流程完成。暂停仍按实测瓶轴复核直立，容差 0.5°。

使用带抓放和粗调依赖的 Python 环境运行以下离线检查。第一条加载仓库标定和运动学，检查参考姿态。第二条使用假设备、合成图像与模型回复。整轮测试使用仓库中的准备位关节目标和瓶身标定，模拟转运、倾倒和交接动作，并覆盖停流未确认时禁止交接返程。视觉测试需要 Python 3.11+、Pillow、NumPy、SciPy 和 OpenCV。

```bash
python -m controller.x1_site
python -m unittest -v controller.tests.test_vision
```

现场配置中的 `site_module` 可填写 `controller.examples.site_pour`，该入口已接入[左臂 J6 策略](../pouring/site_pour.py)。默认要求有效液量基线，按绝对瓶身倾角 28° 至 35° 试流，步长 1°；此范围不保证起流。每个脉冲只回粗调参考位，停流确认和撤离由总控负责。自定义模块只需导出 `build_pulses(task)`，不要同时导出 `build_bindings`。以下为接口示意。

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

`planner`、`probe`、`search` 分别使用 `FixedStartAnglePlanner`、`PourProfile`、`VolumeAngleSearchConfig`。可选的 `verified_warnings` 默认为空，只能明确列出现场已核实且在配置中登记的常驻误报。需设置 `OPENAI_MODEL` 和 `OPENAI_API_KEY`，核对 `runtime.calibration_id` 与公共标定编号一致。视觉位姿动作走控制台逆解，J6 走关节接口，此装配禁用额外的笛卡尔轨迹执行。

配置完成后可用以下命令加载工厂。它会执行可信本地模块的 Python 代码，工厂必须只负责装配。总控不会开始机器人会话、请求模型或读取液量。

```bash
python -m controller.run --mode live --config controller/live.local.json \
  --color blue --target-ml 40 --check-bindings
```

| 现场接口 | 总控调用时机与约定 |
| --- | --- |
| `pick(devices, color)` | 抓取阶段调用 `pick_bottle`，返回带当前会话和首帧瓶位的左爪 `HeldBottle`。总控校验后执行移动准备、去程、移动结束和倒液摆姿，等待双臂任务分别成功。 |
| `observe_hold(devices, held)` | 摆姿后采集新观测，返回 `HoldReport` 或抓取失败原因。使用 `chassis_base_link` 下的瓶口、筒口和本次持瓶的准备位反馈。 |
| `approach(devices, ready)` | 对 J6 准备位，在试流基线读数前用当前持瓶臂授权调用 `align(..., approach_only=True)`，返回本次 `ApproachResult`。 |
| `bind_pulses(devices, ready, approach, wrist)` | 总控用粗调结果和 `RuntimeJ6Adapter` 构造带预览限位的 `J6Controller`。现场直接返回绑定同一个 `ready` 的 `PourExecutor`，负责把策略角度和速度转换为可执行动作、等待 Future 和复核反馈。 |
| `confirm_no_flow()` | 仅初始交接带预倾时调用。总控在倾倒模块返回后新开一次停流观测窗口，只有返回 `True`（no_flow）才从 `pour` 交给 `reset`；未知或仍有流一律停止，不可用达到目标、回到粗调角或历史缓存代替。 |
| `place(devices, held)` | 归位流程用归位阶段的新授权完成撤离、回正、回程和移动结束，总控再把同一份抓取记录传给 `place_bottle`。放置、撤离和释放核验均完成后返回。 |

所有动作回调同步完成，失败须抛出异常。禁止在总控租约内启动自行接管的 `live_trip`、`live_pivot`、`live_place` 或独立倾倒 CLI。底盘沿用 `move_base` 对地图定位和反馈的要求。若健康状态、运动状态或持物信号未知，不能仅由视觉判断或夹爪开度推断可以行驶。

每轮新建 `FixedStartAnglePlanner`，与 `VolumeAngleSearcher` 共用探测及正式档位。试流计入总次数，正式脉冲与试流采用同一动作时长。读数来自总控的同一个 HTTP 客户端。读数不可用时不自动发撤离动作，只有实测仍直立才可按实验规则暂停。恢复后先补读，如需再倒，须重新通过准备位校验和粗调。未通过则停止。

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

1. `SiteGraspBackend(devices)` 在 `grasp_and_transfer` 中将本次 `pick_bottle` 返回的 `HeldBottle` 保存到 `self.held`，照常返回 `HoldReport`。总控先通过 `GraspAdapter` 验证持瓶交接，再核对会话、持瓶臂、颜色和首帧瓶位。左右两侧的瓶子都由左爪持瓶交接。原位缺失或信息冲突会在倾倒前终止任务。
2. 暂停后恢复倾倒或提前归位都保留同一记录。归位工厂核对当前设备授权和原始 `PourReady`，只向 `SiteReset(devices, ready, held)` 交付一次记录。`held.initial_detection.position` 指向抓取前的托盘位置。返程和放回时使用归位阶段的新观测核验持瓶和支撑条件。

记录只保存在本次任务的内存中，进程重启后失效。离线运行 `python3 -m unittest controller.tests.test_bottle_transfer` 可验证四个瓶位及异常路径，测试使用模拟抓放动作。

### 在同一会话中调整移动和倒液姿态

现场抓取模块在确认持瓶后，可通过[控制台适配器](../controller/adapters/console.py)调用移动前后及倒液姿态程序。下例展示去程的调用顺序，`devices` 来自当前阶段的工厂参数，`held` 是该会话的 `HeldBottle`。调用会驱动升降、双臂和底盘。姿态适配器仅通过假设备验证，持瓶全程尚未实测。路线的现场条件见[移动模块说明](../grab_and_move/README.md)。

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

`prepare_move` 先升至 50 cm，再依次让右臂、左臂回零。`finish_move` 只降至 40 cm。两者都等待每项任务进入 `succeeded`。升降期间交替查询升降和双臂页面，核对完成后的新读数，允许高度误差 5 mm。回零冲突或升降应答丢失会中止序列，不自动重发。传入 `HeldBottle` 时沿用原模块的持物检查，反馈缺失会阻止继续执行。

`prepare_pour_pose` 默认沿用进度判定。检查通过且进度达到 100% 时，即使任务仍为 `running`，左臂也立即切换至右臂，右臂立即返回。传入 `wait_for_success=True` 可额外等待每臂成功。关节误差仅用于诊断。若右臂提交明确收到 HTTP 409 且原左臂任务仍在运行，模块等同一任务成功后重试一次。发送结果不明时停止且不重发。单臂超时由原模块计算。

离线回归使用 `python3 -m unittest controller.tests.test_console`，也已纳入 `./scripts/check-x1`。

## 4. 现场执行

仅在获得真机授权、操作员在场且量筒已确认清空后使用。初始液量按 0 mL 记录。下方命令会尝试获取控制权并执行动作。

```bash
python -m controller.run --mode live --config controller/live.local.json \
  --color blue --target-ml 40 --scenario experiment --interactive
```

支持红、绿、蓝、黄四种颜色，参数分别为 `red`、`green`、`blue`、`yellow`，目标为 5～50 mL。实验场景可启用交互暂停。正式测试用 `--scenario test`，读数中断后结束本次任务。真机入口不接受模拟读数 `--readings` 或模拟抓取规划 `--gpt`，异常后不会自动重新获取控制权或重试整项任务。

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
- `event` 记录阶段、动作进度、倾倒次数与目标角度。`idle` 记录原有的进展超时提醒。
- `sample` 记录连接、控制权、心跳、当前设备、请求编号、双臂、夹爪、底盘、头部、升降及告警。终端用 `?` 表示缺测，JSON 保留 `null` 或 `UNKNOWN`。
- `reading` 每次实际读取一行，包含目标、读数、状态与原因。补读不增加倾倒次数。
- `result` 分别记录归位完成、液量达标、失败阶段、停止证据与运行时错误。即使退出时抛出 `StopUnconfirmed`，原始任务错误仍会保留。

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

如有裁判实测值，可在导出的表中填写真机任务的 `judge_ml` 列，保留完整 `run_id`，另存为 UTF-8 CSV。也可以单独准备仅含 `run_id,judge_ml` 两列的文件。空读数跳过，模拟任务、找不到对应任务或同一轮有多条读数时拒绝关联。

```bash
python3 -m controller.summary logs/*.jsonl --judge-csv logs/judges.csv --csv logs/review.csv
```

`judge_error_pct` 单独计算裁判读数的相对误差。裁判读数不会覆盖程序结果，工具不自动判分。导出不会覆盖已有文件。`logs/` 下的 CSV 仅用于本地记录。
