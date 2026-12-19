# X1 真机会话

使用 [Python 总控与 GPT API](../tasks/gpt.md) 时，通过 `--gpt` 启动，无需 Codex。下文介绍共用的现场准备和手动模式。

手动模式在仓库根目录打开 Codex。新对话可以直接使用下面这段话。

> 请阅读 CLAUDE.md 和 exp/docs/bottle-transfer-prompt.md，按 exp/configs/experiment.yaml 执行本轮任务。使用 exp/execution/README.md 的统一入口，先只读预检。仅在现场条件已核实且有本轮真机授权时进入执行。由你逐轮读取新观测、生成动作并核实反馈。到量筒旁后使用 hold，保持会话等待指令。

换颜色修改 [experiment.yaml](../configs/experiment.yaml) 的 `target.color`，或给两次启动传同一 `--target`。换任务编辑 `task.prompt_file` 指向的文件。现有指令集支持抓放、移动和持瓶等待，新增动作能力需要扩展程序。手动模式由当前 Codex 提出动作，执行程序不调用模型 API。

## 首次部署与每次开场

在 `exp/` 下运行。使用[接入手册](../docs/README.md)准备 SDK、标定以及机器人端支持租约的控制台。将 `X1_SERVER` 设为本轮 SDK 的主机和端口，将 `X1_CALIB` 设为该机的标定目录。控制台默认用同主机的 8088 端口，可以用 `--console-port` 指定。仅在可信设备网络使用。

```bash
.venv/bin/python -m tasks.run --live "${X1_SERVER:?}" --calibration "${X1_CALIB:?}"
```

默认只读。查看输出目录里的 `preflight.json` 和 `preflight/` 图像，核实控制者、停稳状态、故障和现场接触。控制台忙、设备状态不明确或存在其他控制进程时先排查来源。进程名检查只能发现部分本地程序。人工急停后须得到明确恢复许可，程序不解急停。

首次将 [site.example.yaml](../configs/site.example.yaml) 复制到本地 `data/site.yaml`。每轮按当前观测更新，逐项确认，不能沿用上次的确认结果。不要把历史物体坐标或路线填入配置。

- `server` 和本次地址相同。桌面、首次支撑面高度用机身坐标系的米值。底盘里程计坐标系下的 `verified_bounds_m` 限制整机活动范围，填写现场已经核查的空间。范围内的盲区、透明障碍和线缆也需要核实。仅凭点云缺少回波无法确认净空。
- `views_rad` 是现场检查过的扫描视角，顺序为 yaw、pitch。`max_age_s` 是本轮场景可视为静止的有效秒数，从最早观测算起。变化后重新观测。
- `margin_m` 和 `margin_basis` 记录标定、定位、跟踪、路径采样与制动的合计误差预算及依据。底盘沿用历史程序的 4 cm 最低规划余量，取两者较大值。默认自身点云遮罩公差为 8 mm。可用实测线缆球组替代默认腕部粗略包络。出现候选冲突先补观测、核对几何或重规划，不能为了通过而扩大遮罩或缩小余量。
- 确认空爪启动、现场有人监护，已验证独立停车和断联时的持物处置。软件互斥和零速不提供机械锁定。SDK 通信中断、进程被杀或断电时，Python 无法保证停车或保夹。未验证保护前仅做只读检查。

## 授权后运行

在可持续交互的终端中启动并保持标准输入打开。该命令会申请控制权、启用 SDK 控制模式并发送底盘零速。

```bash
.venv/bin/python -m tasks.run --live "${X1_SERVER:?}" --calibration "${X1_CALIB:?}" \
  --execute --site data/site.yaml
```

按[每轮交互协议](../tasks/README.md)读取最新 request 和图像，逐行发送带本轮标识的 JSON。每段动作后核实下一轮图像。以下描述指令的使用时机，具体位置与顺序由本轮任务和现场决定。

1. 先核实底盘对齐及停车。用 `lift` 调整高度后读回实际值，再规划手臂。抓取前确认选瓶及邻近障碍，透明量筒等通过每条 `pose.obstacles` 补充。manual 模式定位不可靠时可用 `observe` 携带像素框重新定位，核对下一帧。
2. `close` 返回阻力候选后，保持姿态沿竖直方向小幅试提。结合图像和反馈确认提升 1–6 cm、无明显滑移后发送 `confirm_grip`。放置时先移至桌面空位上方，最后竖直下降的 `pose` 带 `set_down: true`。只有确认支撑后才可发送带 `supported: true` 的 `open`。重新观测后再重抓。
3. 停车调整双臂到运输姿态，检查升降路径，升到 50 cm 并验证，再发送 `transport` 和 `survey`。用本轮观测和里程计生成目标。`plan_exit` 只搜索候选路线。每次 `drive` 仅走一段，停车、重新扫描，再根据反馈决定下一段。两托盘的对齐、瓶身竖直及最终间距由 Codex 从实测数据核实。
4. 最终发送 `hold`，从下一轮图像和状态验证。会话保持开放，仅允许观测、读传感器和停止。持瓶时拒绝 `finish`。`stop` 会结束会话并尝试停车，不发送松爪指令。它在程序读取下一行时处理，无法中断正在执行的 SDK 调用，紧急情况使用现场急停。

每次启动单独记录到 `data/experiments/YYYYMMDD-HHMMSS-颜色/`。执行目录包含自己的预检、`site.json`、`hardware.jsonl`、任务副本、逐轮图像、指令与反馈。扫描轮另存 `view-*/` 和 `world-cloud.npy`。按事件采样，不录制连续视频。

## 验证范围

`execution/` 管理控制权和动作监督，`navigation/` 处理点云、分段移动和退让搜索，`safety/x1-bounds.json` 只保留机器人局部几何。新程序不加载历史任务脚本或动作目标。模拟 SDK 和回放能验证接口及部分拒绝路径，不能证明实机控制台兼容、制动距离、夹持稳定、几何覆盖或整段导航成功。

## 腕部点云复核

在 `exp/` 下可离线复算历史帧。命令只读取本地标定、图像和关节记录，结果输出到终端。缺少历史预览时可省略 `--preview`。

```bash
.venv/bin/python -m diagnostics.replay_clearance data/experiments \
  --preview data/experiments/20261214-140529-green/environment-recheck.json
.venv/bin/python -m unittest discover -s tests
```

回放按深度文件去重，在每帧记录的姿态下计算静态间隙，再模拟右夹爪张至 1 rad。机械臂比较余量默认 15 mm，可用 `--margin` 指定米值。整机另统计 40 mm 内的点，未要求历史帧处于运输姿态。可选预览按保存的目标、角度和步数重建接近轨迹，只统计腕部线缆冲突。回放没有负载、实时补帧或现场边界验证，不能据此下发动作。

### 运行时如何复核可疑点

- 夹指检查用 EX001 网格的斜面细化原包围盒，保持原余量。自身过滤和工作空间边界继续使用原包围盒。存在本地网格时，测试会逐顶点验证四个夹指。
- 静止动作预检中，冲突点周围 12 mm 内至多有 4 个点时，保持姿态补采两帧并重算整段路径。扫描也使用同一融合逻辑。只有其他帧没有近邻、至少两张不同的后续深度图在投影处 3×3 邻域都有有效且足够远的回波时，才剔除旧点。遮挡、视野外、空洞都不算净空证据。日志事件为 `depth_recheck` 和 `depth_outliers`。激光雷达、显式圆柱障碍和行驶期间的联锁不使用这项过滤。
- 试提与放瓶只对瓶子使用局部支撑面容差。瓶底周围 1.6 倍半径内至少 3 个点、平面跨度至少一个半径，高度误差不超过 5 mm 和现场定位容差二者的较小值。瓶底穿透、夹爪和机械臂仍单独检查。
- 静止复检相对首帧累计检查平移与航向，最多 7 次、1.5 秒。平移上限 1 mm，航向变化上限 0.00001 rad。线速度死区 0.0005 m/s，角速度死区 0.000005 rad/s。仍需两个时间戳更新且运动标志已解除的样本。这些数值是软件复检阈值，尚需现场核实。

### 单次观测的几何诊断

在 exp 目录中运行以下只读命令。RUN 指向本轮预检目录，SITE 指向与该观测匹配的现场配置。诊断使用本机默认标定和绿色瓶子的 12 条接近路径。

```bash
.venv/bin/python -m diagnostics.preview_environment "$RUN" "$SITE" --output "$RUN/environment-recheck.json"
```

对照 environment-witnesses.jpg 的编号和报告中的 witnesses，核实最近点落在何处。initial_box_gap_m 是点到初始姿态刚性包围盒的距离。路径的 gap_m 是采样姿态下的距离。单视角投影重合不足以确认归属。报告没有执行权限。

- 对于夹爪上额外安装的固定部件，依据实测或 CAD，在 fixed_wrist_parts 中填写对应连杆坐标系下的球心、确定被实体占据的内半径和碰撞检查用外半径，另填 fixed_part_measurement。可用多个球覆盖。内球不叠加点云容差。不可把柔性线缆、单帧残点或未核实区域当成固定实体。
- 可用 cable_routes 替代 cables。以对应侧夹爪基座连杆为坐标系，按顺序填写各段实测中心线，覆盖两侧全长。excursion_m 须包含整个工作范围内的最大偏移、弯曲、拟合和测量误差。记录 cable_measurement。没有完整数据时保留默认包络。线缆活动范围只参与避障，不用于删除环境点。
- 复核时比较同一观测下的报告。进入执行前重新预检，继续检查自碰撞、现场余量、观测时效和停车条件。

### 离线重建腕部可见表面

在 exp 目录中用 `diagnostics.wrist_cloud` 读取已保存的 RGB-D 和同帧关节反馈。程序不连接 SDK，不改真机点云过滤。以下命令使用本地蓝瓶实验的标注，输出目录须为新目录。

```bash
RUN=data/experiments/20261214-150918-blue
.venv/bin/python -m diagnostics.wrist_cloud "$RUN/wrist-regions.json" "$RUN/wrist-check"
```

标注文件的 `build` 按顺序列出至少三帧不同的观测目录，路径相对标注文件。每帧需有 `body_state.json`、`head_rgb.jpg` 和 `head_depth.png`。同一组用 `regions.left` 和 `regions.right` 两个 RGB 像素多边形圈出可见轮廓，每个多边形为一组 `[u,v]` 顶点。更换视角需重新检查标注。可另给 `validation.folder` 和 `validation.regions` 作为同一夹爪开度下的独立验证帧。

在每侧夹爪基座坐标系中，程序用刚体包围盒附近 50 mm 作为候选搜索范围，保留在超过半数帧中有 5 mm 内邻点的观测，再按 3 mm 体素选取代表点。参数仅用于重建。左右 PLY 单位为米，`votes` 是支持帧数，`residual` 为 1 表示该代表点落在默认刚体遮罩外。两个 PLY 分别使用各自基座坐标系。

`report.json` 的 `last_frame_held_out` 用前面的帧建模并验证末帧，最终 PLY 才使用全部建模帧。`independent_frame` 用独立帧比较更新关节位姿与固定原位两种预测。`overlap` 统计默认自身过滤后仍在腕部线缆球内的点。样本数为零时没有验证结论。匹配仅衡量重复性，同一视角的静态障碍也可能重复出现。不要直接用候选点删去环境回波，或把当前姿态的可见表面当作线缆全程扫掠范围。

### 验证候选点是否随腕部移动

在 exp 目录运行。第一条命令比较独立的 RGB-D 和同帧关节记录。第二条命令在只读真机预检中采一帧并生成 `wrist-audit.json`，不能与 `--execute` 同用。使用与建模帧匹配的相机标定。历史帧只用于检查机器人局部几何，不提供动作目标。

```bash
MODEL=data/experiments/20261214-150918-blue/wrist-regions.json
.venv/bin/python -m diagnostics.wrist_motion "$MODEL" "$RUN/preflight" "$RUN/final/preflight" --output "$RUN/motion-check.json"
.venv/bin/python -m tasks.run --live "${X1_SERVER:?}" --calibration "${X1_CALIB:?}" --wrist-audit "$MODEL"
```

程序用距离最近的腕部或手指包围盒提出归属假设，对比逐连杆运动、仅随夹爪基座运动和固定在底盘坐标系的结果。建模帧不能重复用作验证帧。`residual` 统计建模时处于默认遮罩外的候选点，`observed_overlap` 反向统计新观测中线缆包络内的残点。三维匹配距离为 5 mm，可能匹配到周围物体。`separated_fingers` 只比较归属距离差超过 5 mm、手指和基座预测位置相差超过 10 mm 的点。

`residual_depth` 对每个残点投影到深度相机，按最近像素统计视场外、无有效深度、深度更近、相符和更远的数量。更近的回波可能来自遮挡，更远的回波提示核对线缆形变、标定和部件归属。计数不能证明整条线缆的运动范围。此诊断仅保存比对结果，不改变实时点云或运动许可。

### 升降总成的 T 形包络

在 `lift_link` 局部坐标系中，升降总成下宽上窄。单个凸包会填平两侧凹处。现在 `safety/official_enclosures.py` 的 `LIFT_BOXES` 定义两个相交的长方体，随升降柱一起移动。机械臂自碰撞、环境点云、整机扫掠和离线相交诊断分别检查两个部件。旧归档中的 25 号凸包不参与判定。其他连杆的几何、20 mm 自碰撞要求和原厂保护保持不变。

| 部件 | 局部 X 范围 | 局部 Y 范围 | 局部 Z 范围 |
| --- | --- | --- | --- |
| `lift_link_column` 立柱 | 原范围 | ±160 mm | 原范围 |
| `lift_link_beam` 横梁 | 80 mm 至原上限 | 原范围 | 原下限至 80 mm |

原范围取自 `safety/x1-bounds.json`。本机 EX001 导出中，横向距中心超过 160 mm 的顶点均满足 X ≥ 128 mm、Z ≤ 75 mm。两个长方体合计覆盖全部 52,546 个升降总成顶点。用本机带面索引的 `data/ex001-model/geometry.json` 复核时，101,663 个面均各自完整落在至少一个长方体内。这只验证导出模型的几何覆盖。真机仍需核对实物差异、腕部点云、线缆和运动误差预算。

在 exp 目录运行 `.venv/bin/python -m unittest discover -s tests -p test_self_collision.py -v`，验证双侧凹处、横梁与立柱的拦截，以及整机模型和自碰撞模型的一致性。缺少对应本地导出时，顶点或网格面覆盖测试会跳过。

### 对比两次起始姿态

`diagnostics.compare_start` 仅离线复算 12 月 8 日的躯干矩形与肘、前臂、腕部三个球的水平间距，同时报告当前三维检查结果。旧公式依据本地保留的 12 月 8 日 `check_arm_safety` 字节码还原。运行不依赖字节码。传入的 refinement.json 必须与关节反馈来自同一次观测。程序只对比静止状态和首个插值点，不调用 SDK，也不批准动作。

```bash
RUN=data/experiments/20261214-142535-green
.venv/bin/python -m diagnostics.compare_start data/green-real-20261208/00_enabled/body_state.json
.venv/bin/python -m diagnostics.compare_start "$RUN/preflight/body_state.json" --refinement "$RUN/refinement.json" --step .006
```

表中数值均为模型估计，单位为 mm。当前检查在证实足够间距后提前返回，因此列出的是下界。

| 记录 | 旧公式左臂 | 旧公式右臂 | T 形左臂下界 | T 形右臂下界 |
| --- | ---: | ---: | ---: | ---: |
| 12 月 8 日 00_enabled | 31.27 | 23.52 | 28.66 | 27.44 |
| 12 月 14 日 14:25 预检 | 0.23 | 17.94 | 24.81 | 25.64 |

12 月 14 日 14:25 的 12 条路径在 T 形模型下均通过首步自碰撞检查，后续仍需逐点检查。不要把历史姿态用作复位目标。

### 离线复现 12 月 8 日单臂路径检查

在 exp 目录运行 `.venv/bin/python -m diagnostics.replay_legacy_arm`，输出两组路径逐条对照的 JSON。需要本机保留的两次实验数据。程序不打开 SDK，不提供真机切换选项。

- `diagnostics/legacy_arm_20261208.py` 恢复了当时的关节限位、躯干、桌面、夹爪与障碍物检查，以及关节插值和首次拒绝时的返回逻辑。两个函数的 CPython 3.11 指令、常量、变量名、引用名和参数数量已与 12 月 8 日缓存核对。路径步长按历史程序取 0.006 rad。
- 12 月 8 日取每个 path_check 之前最近保存的实测姿态，重新求解 IK。旧公式和 T 形模型均通过 15/15，原单凸包版本通过 13/15。
- 12 月 14 日使用 14:25 预检的实测姿态、邻瓶与 12 个已保存的 IK 解。旧公式和原单凸包版本均通过 0/12，T 形模型通过 6/12。其余 6 条在后段无法确认右臂第三连杆与立柱的 20 mm 间距。以上结果仅覆盖单臂路径检查。
