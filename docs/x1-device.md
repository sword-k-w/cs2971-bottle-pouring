# X1 设备调试

在仓库根目录执行。脚本使用 Python 3.10 以上版本，默认解释器为 `python3`。从其他目录启动时，配置和日志的相对路径仍以仓库根目录为准。

## 直接运行

```bash
./scripts/x1 demo
./scripts/x1 demo --fast
./scripts/x1 --help
./scripts/check-x1
```

`demo` 只支持模拟。它复用仓库里的假设备和交接样例，运行总控、监督、倾倒和终端显示。任务为蓝瓶 40 mL，第一次倾倒读到 28.5 mL，第二次读数失败，原地补读到 40 mL 后归位。默认给模拟指令加入延迟，便于观察心跳及当前动作。`--fast` 省略延迟。两种模式都不访问相机桥、真机或付费模型。`check-x1` 运行设备脚本、真机入口、SDK 包装及监督相关的离线测试。

## 独立操作

以下命令默认都使用假设备。每条命令单独建立一次会话，模拟状态不会跨次保留。动作参数仅用于演示。

```bash
./scripts/x1 watch --seconds 5
./scripts/x1 lease --seconds 10
./scripts/x1 gripper left --opening 0.3
./scripts/x1 arm right --joint 6 --delta-rad 0.02
./scripts/x1 head --yaw-rad 0.05 --pitch-rad -0.1
./scripts/x1 lift --height-m 0.79
./scripts/x1 base --distance-m 0.05
./scripts/x1 base --angle-rad 0.1
```

| 子命令 | 行为 |
| --- | --- |
| `watch` | 只读连接，按配置间隔采样。显示底盘、升降、头部、双臂和夹爪。不会申请控制权、发动作或停车指令 |
| `lease` | 申请控制权，维持心跳，计时结束后释放。不会下发位移动作 |
| `gripper` | 左右侧选 `left` 或 `right`。开度为绝对目标，沿用 SDK 数值，真机单位与范围仍需标定 |
| `arm` | 只改变指定侧的一个关节，编号 1～6，增量为弧度。其余关节沿用本次实测值 |
| `head` | 偏航、俯仰均为绝对角，单位为弧度 |
| `lift` | 升降绝对高度，单位为米 |
| `base` | 沿起始朝向平移若干米或绕底盘 +Z 轴相对转动若干弧度，每次二选一 |

除只读观测外，单设备调试复用公共执行层和实测优先策略。正常结束时，空载且没有在途动作的调试会话释放控制权。执行异常仍按公共监督策略处理，保留停止请求与停稳确认记录。单设备调试使用参考正运动学展示末端位置，不执行笛卡尔规划，也不导入现场抓取、持瓶或归位工厂。

## 现场使用

真机操作需要明确授权和现场人员监督。先从 [配置模板](../controller/live.example.json) 准备 `controller/live.local.json`，核对设备地址、限位、单位和现场标定。模板中的关节限位与夹爪范围已对齐控制台 URDF 真值（2026-12-21 只读实测）：关节 lower `[-2.792, 0, -2.7925, -1.57, -1.4, -1.745]`、upper `[2.792, 3.44, 0, 1.57, 1.4, 1.745]` rad；夹爪 0~1.526 rad（min 留 -0.02 容忍传感器噪声）；`accepted_missing_health` 含 `lift`（升降无 component_health 报告，实测放行为 OK）。设备调试允许 `site_module` 保持 `null`。为脚本指定装有厂商 SDK 的 Python 解释器。以下命令会访问真机，第一条只读，第二条会申请控制权。

```bash
PYTHON=exp/.venv/bin/python ./scripts/x1 --live --config controller/live.local.json watch --seconds 10
PYTHON=exp/.venv/bin/python ./scripts/x1 --live --config controller/live.local.json lease --seconds 60
```

单设备动作沿用相同前缀，按现场实际参数选择一个子命令。全局选项 `--live`、`--config`、`--timeout-s` 和 `--log` 放在子命令之前。只提供配置文件时仍使用假设备。动作超时默认 15 秒。

## 底盘运动标志

SDK 状态里的 `motion.is_moving` 与 `motion.is_navigating` **不作为任何门禁依据**（2026-12-21 团队决定，李文桢实测反馈）：厂商未明确这两个字段描述的是底盘还是机械臂状态，真机调试中曾因误判引发阻断。公共执行层的处理：

- 适配器将 `base.is_moving`、`base.is_navigating` 恒置为 `None`（未知）；厂商报 `True` 时保留为告警 `base reports is_moving (ignored)`，原始读数不丢弃。
- 底盘到达与静止判定**只信里程计实测**（连续采样、`base_position_tolerance_m` / `base_heading_tolerance_rad` 容差）。
- `RobotFeedback.stationary` 采用实测语义：只有实测在动或实测导航才算不静止，未知一律放行；严格语义保留在 `strictly_stationary`（模拟后端与严格监督政策使用）。
- 任务中底盘移动阶段与机械臂阶段严格割离；底盘移动经控制台接口写死（固定路线录制回放），不走公共执行层的底盘位置控制。

## 核对日志

模拟与真机默认分别追加到 `logs/x1-mock.jsonl` 和 `logs/x1-live.jsonl`。每次运行都有独立的 `run_id`，首行记录命令参数和关键配置。可为一次实验单独指定文件。

```bash
./scripts/x1 --log logs/x1-demo.jsonl demo
tail -n 1 logs/x1-demo.jsonl
```

`command` 记录起点、目标和请求编号，`action` 记录动作状态、耗时和反馈。关节、夹爪、头部和升降的误差为反馈减目标。底盘误差为终点平面距离和归一化朝向差。缺失里程计时误差为 `null`，命令成功不代表已核实位移。只读观测的 `status` 为 `null`，按 `feedback`、`warnings` 和 `rejections` 查看采样质量。`result` 记录本次命令是否执行完成。
