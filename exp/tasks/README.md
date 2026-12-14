# Codex 多轮动作规划

规划器固定为当前 Codex 会话。Python 常驻进程负责提供观测、校验动作、调用本地 IK 与路径检查、返回反馈。它不启动另一个模型，不调用模型 API。单独在终端启动时，程序会等待输入。

在 [experiment.yaml](../configs/experiment.yaml) 指定目标颜色、允许的机械臂、重抓比例、任务提示词和距离要求。任务文件相对 `exp/` 解析。Codex 自己决定下一步，无需逐步改 YAML。旧的 `--planner`、`--mode`、`--reply`、`--stage` 和 API 参数已移除。规则候选只用于离线回归测试。

## 用历史观测做回放

在仓库根目录执行下列命令。使用 Codex 时，请让它在同一个可持续写入标准输入的终端中运行，逐轮读取消息并写回动作。以下观测与高度仅用来回放旧实验。

```bash
cd exp
obs=data/green-real-20261208
.venv/bin/python -m tasks.run --target green --table-z .758 --support-z .764 \
  --observation "$obs/00_enabled" "$obs/01_above_green" "$obs/02_open_above"
```

- 每个目录包含同一帧的 `head_rgb.jpg`、`head_depth.png`（16 位毫米深度）、`body_state.json`，可选腕部图像。默认标定位于 `data/head-registration-Ym7VUSCe/`，可用 `--calibration` 覆盖。历史数据与标定均由 Git 忽略。
- 目标可选 `green / red / yellow / blue`，或 `--target manual --bbox 左 上 右 下` 仅指定首帧的像素框。后续由 Codex 根据新观测重新定位。`--table-z` 为桌面高度，`--support-z` 为瓶底支撑面高度，缺少支撑面时保留原图供判断。
- 场景可用 `--scene` 传入 JSON，字段包括 `table_z_m`、`support_z_m`、`obstacles_xyr_top_m`。若桌面、支撑面或机身坐标发生变化，在对应帧目录放完整的 `scene.json` 覆盖公共值。
- 每条有效指令消耗一帧。回放中 `pose` 做 IK 和单臂路径预演，其余动作仅记录。后续图片来自给定的文件序列，不能当作本次动作成功的证据。回放结束不会切换到真机。

## 每轮交互

1. 读取标准输出中的 `ready` 事件，打开 `request` 指向的 JSON、`task_file` 指向的任务说明、`context.files` 下的原图及同目录 `target.jpg`。查看 `previous`、当前状态及 `localization_warning`。若自动定位不唯一或未看到目标，不假设物体仍在原处。
2. 从本轮请求复制 `request_id`，使用未用过的 `tag`（字母、数字、下划线或短横线，最多 80 字符）。通过进程标准输入发送一行 JSON。示例如下，数值仅展示离线格式。

```json
{"request_id":"替换为本轮标识","cmd":"pose","tag":"01_above","arm":"left","xyz":[0.744,0.147,0.99],"pitch":35,"yaw":-45,"roll":0,"obstacles":[[0.634,0.134,0.038,0.902]]}
```

3. `invalid` 表示字段或请求标识有误，修正后仍用本轮标识。收到 `feedback` 后，等待下一个 `ready` 并读取新观测。每轮只发一条，不预排动作。请求标识用于防串帧，不提供身份认证。
4. 真机、回放和仿真会话默认写入 `exp/data/experiments/YYYYMMDD-HHMMSS-目标颜色/`。使用上海时间，例如 `20261213-153000-red/`，同秒重名追加 `-01` 等序号。回放和仿真可用 `--output` 指定一个尚不存在的目录。

### 实验记录

| 文件 | 内容 |
| --- | --- |
| `task.md` | 本次实际使用的目标、约束和提示词快照 |
| `execution.jsonl` | 带时间戳的会话事件，包括请求、反馈、无效指令、异常和结束事件 |
| `result.json` | 最近一条已处理指令的结果，每轮覆盖。若最后发送 finish，这里记录会话结束 |
| `turn-XXXX/request.json` | 本轮请求标识、任务参数、可用观测、原文件路径及上一轮反馈 |
| `turn-XXXX/observation/` | 该轮头部 RGB、深度、可用腕部图像、叠加图、`body_state.json` 和 `scene.json` |
| `turn-XXXX/geometry.json` | 仿真输入的场景几何 |
| `turn-XXXX/target.jpg` | 有 RGB 图像时保存，定位成功时标出目标框 |
| `turn-XXXX/result.json` | 这轮处理完成后的动作参数、反馈与真机执行标志。回放 pose 还记录 IK 和路径检查结果 |

真机每轮决策前采集一组观测。回放复制该轮输入的图像和状态，`context.files` 指向本次存档，`context.replay_source` 保留来源。可用每轮的 `observation/` 直接作为回放输入。默认不录制连续视频或连续深度流，也不额外采集结束指令后的图像。需要最终画面时先请求 observe，核实下一轮观测。持瓶等待使用 hold，空爪结束使用 finish。

### 动作字段

| cmd | 除 request_id、cmd、tag 之外的参数 |
| --- | --- |
| pose | `arm`、`xyz`（指垫中心，米）、`pitch`、`yaw`、竖直落桌时加 `set_down: true`，可选 `roll`（角度，默认 0）、`obstacles`（数组，每项为中心 X、Y、半径、顶部 Z，米） |
| open / close | `arm`，open 另需 `rad`（夹爪电机弧度），持瓶松爪还需 `supported: true` |
| observe / sense / survey | 分别刷新观测、读取传感器和多视角观测。manual 模式的 observe 可加 `bbox` 为下一帧指定像素框 |
| head | `pitch`、`yaw`（头部 SDK 弧度） |
| lift | `height`（米） |
| drive | `kind` 为 move 或 turn，`amount` 为带符号的米或弧度 |
| confirm_grip | `stable: true`，确认试提画面及夹持稳定 |
| transport | `clear: true`，确认运输姿态和净空 |
| plan_exit | `goal: [x, y, yaw]`，里程计坐标系，米、米、弧度，仅规划 |
| hold | 确认停车，持瓶等待并禁止移动 |
| stop / finish | 结束会话。持瓶时拒绝 finish。stop 不代替急停 |

`arm: auto` 时 Codex 必须在每条手臂指令中选择 left 或 right。固定单臂时可省略。真机坐标系为 `chassis_base_link`。IK 从观测获取实测升降和关节角，按 ZYX 顺序使用 yaw、pitch、roll。模型补充的障碍物与现场障碍物合并后用于路径检查，不能删除实测障碍。单臂检查不能证明整机扫掠安全。

## 仿真和现场接入

`python -m tasks.run --geometry data/sim/geometry.json --target blue` 使用 [MuJoCo 场景](../sim/README.md) 做单次独立抓取验证。读出请求后发送一条 `pose`，采用 `sim_world` 坐标和场景真值，障碍物由 MuJoCo 几何表示，额外障碍物会被拒绝。仿真沿用双侧接触后无滑移的假设，不验证真实抓取。

真机入口为 `python -m tasks.run --live HOST:PORT`，默认只读。现场配置、执行授权、停止机制和持瓶等待见[真机会话说明](../execution/README.md)。

运行 `python -m unittest discover -s tests -v` 验证协议、模拟控制和可选本地数据回放。MuJoCo 或本地数据缺失时对应测试会跳过。
