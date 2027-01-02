# CS2971 Bottle Pouring

CS2971（2026-2027 Fall）具身智能课程大作业 · **轮式双臂赛道**（量子一号 Pro / Quantum X1 Pro）。

任务：**取瓶量液** —— 根据指令选取指定颜色的瓶子，向量筒中倒入指定体积的液体。
评分、测试流程与提交要求见 [assignment.md](assignment.md)。

## 模块联调

[按负责人查看接入清单](docs/execution-handoff.md#执行层接入清单)，可定位业务模块的实现入口、可复用样例和验收用例。

[系统架构与公共接口规范](docs/module-boundaries.md)定义模块职责、交接条件、公共机器人接口和[现有代码迁移清单](docs/module-boundaries.md#兼容性审查)。当前可运行的示例见[离线总控](docs/architecture.md#离线总控)，已实现的任务接口与数据字段见[公共接口约定](docs/interfaces.md)。

[公共机器人接口与模拟器](robot/README.md)提供设备协议、分阶段控制权和共享样例。使用 Python 3.10+ 在仓库根目录运行，三个模块可分别验证，无需启动其他模块或连接外部服务。

```bash
python -m controller.examples.robot_grasp
python -m controller.examples.robot_pour
python -m controller.examples.robot_reset
python -m unittest discover -s robot/tests -v
```

离线总控通过同一台 `MockRobot` 分阶段授权，使用合成数据串联抓取转运、交接校验、分次倾倒和归位。使用 Python 3.10 及以上版本，在仓库根目录运行以下命令，无需连接机器人、手机或安装第三方依赖。

```bash
python -m controller.run --color blue --target-ml 40 --mode mock
python -m unittest discover -s controller/tests -v
```

第一条命令预设空筒，模拟两次倾倒和一次补读。日志 `logs/controller.jsonl` 分别记录归位是否完成和液量是否达标。默认使用实验场景，加上 `--scenario test --interactive --readings disconnected` 可演练正式测试中相机断连、人工复位后重新开始的流程。更多示例见[离线总控](docs/architecture.md#离线总控)。

运行 `python -m controller.run --round-trip --color blue --target-ml 40` 可在一次模拟任务中验证原瓶位交接、两条标准路线的阶段终点、试流读数、定量倾倒和归位。可选瓶位、HTTP 读数和现场接入条件见[往返联调](docs/live-controller.md#往返联调)。

运行 `./scripts/x1 demo` 可直接观看带心跳、动作和液量输出的假设备演示。运行 `./scripts/x1 --help` 查看单设备调试命令，`./scripts/check-x1` 执行离线回归。各命令默认不连接真机，具体示例见 [X1 设备调试](docs/x1-device.md)。

[X1 真机总控入口](docs/live-controller.md)支持独立配置、现场模块装配、终端状态和 JSONL 实验记录。可先用 `python -m controller.run --mode live --config controller/live.example.json --color blue --target-ml 40 --check-config` 离线检查。示例默认不启用现场模块。视觉抓放、粗调的离线测试与当前准备位限制见[现场往返装配](docs/live-controller.md#现场往返装配)。

运行 `python -m controller.summary logs/*.jsonl` 可离线查看每轮任务的耗时、倾倒次数、液量误差和失败原因。模拟与真机、实验与正式测试分别统计。导出 CSV 和关联裁判读数见 [实验日志汇总](docs/live-controller.md#6-实验日志汇总)。

启动[手机相机桥](perception/volume/README.md)后，运行 `python -m controller.adapters.volume` 可单独读取一次液量。要将手机读数接入模拟动作流程，参见[手机读数联调](docs/architecture.md#手机读数联调)。

运行 `python -m controller.examples.grasp_handoff_example` 可查看抓取后端返回的模拟观测和[抓取适配器](controller/adapters/grasp.py)生成的交接快照。加上 `--fault stale` 可验证测量数据来自旧观测时如何拒绝交接。后端接入方式见[公共接口约定](docs/interfaces.md#抓取后端接入)，控制阶段和联调清单见[共享会话与执行层交接](docs/execution-handoff.md)。

运行 `python -m controller.examples.model_example` 可用预设回复验证模型调用。接入抓取模块时，先按[模型服务接入](docs/model-provider.md)安装可选依赖，再运行[两轮抓取观测示例](docs/model-provider.md#抓取模块的多轮调用)，检查观测、请求编号和反馈如何传递。

[WALL-OSS 公共工具](docs/wall-oss.md)支持只读采集、从本地观测请求云端预测和离线预览。运行 `python -m controller.wall_oss --help` 查看用法。左爪持瓶联调可参考[单步微调与试倒交接](docs/wall-oss-pour-handoff.md)。

## 五步串行总控

在仓库根目录运行。以下两条命令调用同一份 [live-round-trip](scripts/live-round-trip)，任选一条即可。默认只打印五步命令，不连接设备、请求模型或导入 SDK。

```bash
python -m controller.run --mode serial --color red --position left_near --target-ml 40
COLOR=red POSITION=left_near TARGET_ML=40 ./scripts/live-round-trip
```

脚本依次执行抓瓶去程、视觉粗调、持瓶臂定量倾倒、持瓶返程和原位放瓶。每个阶段独立接管设备，任一步失败就退出并报告步骤与退出码。请勿同时运行多个入口。中断后先检查现场和持瓶状态，重新运行会从抓瓶开始。共享会话模式仍用 `--mode live`，两种模式的检查和日志差异见[真机总控说明](docs/live-controller.md#五步串行模式)。

没有手机时，共享和串行总控均可选择一种方式。

- [`--manual-volume`](docs/live-controller.md#人工读数与自动倾倒) 保留自动倾倒。按终端提示输入量筒当前总量（mL），空筒填 `0`，支持小数。
- [`--manual-pour`](docs/live-controller.md#手动试倒) 在粗调后交给操作者手动试倒。回到粗调起点、停稳并释放网页控制权后输入 `DONE` 才会返程。

串行总控必填 `--color`、`--position` 和 `--target-ml`。可选 `--robot-ip` 和 `--volume-url` 分别覆盖脚本环境变量 `ROBOT_IP` 和 `VOLUME_URL`。直接运行 Bash 脚本时使用下表中的环境变量。

| 环境变量 | 用途与默认值 |
| --- | --- |
| `POSITION` | 必填，按抓取前的实际瓶位填写 `left_near`、`left_far`、`right_near` 或 `right_far`，用于核对首帧瓶位、选择持瓶臂和放回原位。右侧全程由右手操作，暂用左侧镜像参考，尚未真机验证 |
| `COLOR` | 默认 `red`，也可用 `green`、`blue`、`yellow`，抓、倒、放使用相同颜色 |
| `TARGET_ML` | 默认 40，接受 5～50 mL，可带小数 |
| `ROBOT_IP` | 默认 `192.168.31.126`，脚本分别追加 SDK 端口 50051 和控制台端口 8088 |
| `VOLUME_URL` | 默认 `http://192.168.31.166:8444/read`，用于量筒读数 |

串行和共享视觉总控默认只通过手机读取液量。[手机倒偏检测与微调](docs/live-controller.md#手机倒偏检测与微调)默认关闭，只有显式传入 `--detect-spill` 才会启用。

执行前检查[抓放环境](grab_and_move/README.md#python-环境) `.venv`，串行自动倾倒默认还需要 `exp/.venv`。导出 `OPENAI_MODEL` 和 `OPENAI_API_KEY`。核对机器人、读数地址、瓶位与量筒空筒状态，确认路径净空、现场有人值守急停后，才可在预览命令末尾添加 `--execute`。抓放与粗调使用免确认模式。倾倒入口仍要求空瓶或封盖测试条件及 `MOVE` 确认。

粗调按瓶身相对竖直方向的 **70°** 预测瓶口位置。五步脚本和共享会话的 `pouring.site_pour` 复用[同一份倾倒参数](pouring/round_trip.args)，从粗调结束时的 J6 关节角出发，试流相对转角从 20° 开始，每次加 1°，试流上限为 100 次。试流、J6 角度补偿和正式倾倒合计最多 100 次。每次保持 0.5 秒、返回后静置 2 秒，量筒读数比初始值增加至少 0.5 mL 才判定起流。共享会话按本次持瓶几何核对 J6 路径，允许在净空和关节限位内继续转到策略上限 55°，默认与五步脚本一样不单独检查停流。仅凭量筒读数无法确认停流或区分未出液与液体落在筒外。共享会话可通过 [`flow_url`](docs/live-controller.md) 启用返程前的相机停流复核。倾倒结果写入 `pouring/data/pour-result.json`，下一次写入会覆盖该文件。

## 目录结构

```
.
├── assignment.md                  # 赛道大作业要求（原《轮式双臂大作业：取瓶量液》）
├── arena/
│   └── arena.jpg                  # 任务场地照片
├── controller/                    # 总控状态机、模块接口、离线示例与测试
│   └── models/                   # 模型服务接口、Mock、Codex 和 WALL-OSS
├── robot/                         # 公共机器人协议、模拟执行、阶段控制与测试
├── perception/volume/             # 量筒读数与手机相机桥
├── docs/
│   ├── module-boundaries.md       # 系统架构与公共接口规范
│   ├── architecture.md            # 系统架构与分工
│   ├── interfaces.md              # 模块交接约定
│   ├── model-provider.md          # 模型服务接入与异常处理
│   ├── course-overview.md         # 课程总 README（赛道总览、时间线、评分说明）
│   └── quantum-x1-pro-manual.pdf  # 量子一号 Pro 产品说明手册
├── exp/                           # 真机实验、示范采集与仿真
└── wall-x/                        # wall-x 开源全链路框架（git submodule）
```

实验环境、脚本入口和数据位置见 [实验指南](exp/README.md)。

## 协作约定

- 每人只在个人分支上工作（命名 `<名字缩写>/<主题>`），**禁止直接提交到 `main`**。
- `main` 由 [sword-k-w](https://github.com/sword-k-w) 统一管理：从个人分支提 Pull Request，统一 **Squash and merge** 合入（提交信息即 PR 标题）。
- AI 编码助手（Claude Code 等）在本仓库工作时，请遵循 [CLAUDE.md](CLAUDE.md)（[AGENTS.md](AGENTS.md) 同样指向它）。
- 模型权重、视频、数据集等大文件不入库，放网盘并在仓库内注明下载位置。

## wall-x 子模块

wall-x（Apache-2.0）是量子一号配套的开源软件栈，覆盖数据采集、遥操作、VLA 后训练与微调、真机部署、SDK、建图导航与仿真评测：

```bash
git submodule update --init wall-x
```

官方开发者文档：https://x2robot.com/docs/quantax1pro/v1/model-development/wall-oss/model-introduction

## 时间线

| 时间 | 事项 |
| --- | --- |
| W10 周四 23:59:59 前 | 中期报告（≤4 页） |
| W16 周二 23:59:59 前 | 最终真机测试 + Canvas 提交全部材料 |
| W16 | 答辩展示（视频 Demo 20% + presentation 10%） |

机器人实验室：学生中心 D313。
