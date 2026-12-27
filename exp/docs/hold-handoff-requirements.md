# 任务：为 hold 交接打开倾倒通道（协议扩展提案）

> 本提案由集成负责人王健豪基于 commit `1c4744d`（2026-12-15 拉取）的代码现状提出。
> 请先核实下文引用的代码，再决定采纳哪些内容。若你判断某处改动不必要、有风险或存在更优实现，请直接说明理由并采用你的方案；最终以「离线测试全部通过 + 设计约束不违反」为准。

## 背景与动机

- 团队架构：本模块（李文桢）负责抓取 → 转运 → 量筒旁悬停 → `hold`；张恩同负责定量倾倒闭环；王健豪负责状态机与系统集成。
- 现状：`hold` 之后 `Supervisor.holding = True`，`approve_action`（`execution/supervisor.py:131-132`）拒绝除 `sense` 外的一切指令，且协议中不存在解除 holding 的指令。倾倒动作（持瓶臂小角度翻转）因此被锁死。
- 协议层对「谁在发指令」无感（`tasks/session.py:1` 注释："The caller, not this process, is Codex"），倾倒控制器可以作为协议对端接入，无需改动 `serve()` 主循环。
- **液面读数不在本协议内**：吕佳恒的液面读数模块（`perception/volume`，ljh/dev 分支）走独立的手机相机桥——HTTP `GET /read` 返回读数 JSON，与本协议完全解耦。倾倒控制器自行 HTTP 拉读数，机器人进程无需感知液面值。
- 因此本提案的目标是：**在 holding 状态下开放一个受控的倾倒通道**，包括「翻转一点 / 回正 / 解除守瓶」三条新指令，其余一切权限维持现状。

## 改动需求（5 处）

### 1. 协议扩展 — `planners/codex.py`

`FIELDS`（第 8 行）新增四条 cmd，字段校验沿用现有 `vector()` 风格：

| cmd | 必填字段 | 可选字段 | 语义 |
| --- | --- | --- | --- |
| `pour_tilt` | `arm`, `pitch_deg` | `roll_deg` | 持瓶臂绕末端翻转一个小角度（分次倾倒的「一刀」） |
| `pour_return` | — | `arm` | 回到 hold 时刻的竖直参考姿态，等待余流滴尽 |
| `unhold` | — | — | 解除 holding，交还归位流程 |

校验规则建议：`pour_tilt` 的 `arm` 必须是当前持瓶臂（`payload["arm"]`）；翻转角限幅（如 |pitch_deg| ≤ 120）；`unhold`/`pour_return` 无额外字段。

### 2. holding 白名单 — `execution/supervisor.py` `approve_action`

现状（第 131 行）：`if self.holding and a["cmd"] != "sense": raise Blocked(...)`。

改为：holding 时仅放行 `{sense, pour_tilt, pour_return, unhold}`，其余指令（含 `pose`、`drive`、`lift`、`open`、`close`）继续拒绝。放行集合不得包含任何非倾倒用途的动作。

### 3. 倾倒期间的竖直检查绕过 — `execution/supervisor.py` `read()`

现状：`read()`（第 85 行）无条件调用 `upright(b, self.payload)`；倾倒翻转时瓶身必然倾斜，每轮 `read()` 都会抛错。

要求：为倾倒路径提供跳过 `upright` 的读取方式（例如 `read(upright_check=False)` 或独立方法），并且：

- 仅倾倒相关路径（`pour_tilt`、`pour_return` 的执行与反馈验证）允许跳过；
- `pose`/`transport`/`drive` 等既有路径的 `upright` 检查一律保持；
- 倾倒结束后（`pour_return` 完成、`unhold` 之后）恢复强制竖直检查。

### 4. 执行分支 — `execution/supervisor.py` `execute_auxiliary`

- `pour_tilt`：复用现有 carried 路径检查（`station_motion.cartesian_path` / `check_path`，bottle 圆柱体模型）。注意 `payload["axis_local"]` 描述瓶轴在夹爪坐标系的姿态，翻转后需更新，否则后续路径检查用错轴。
- `pour_return`：回到 hold 时刻的关节参考。建议执行 `hold` 时保存 `self.hold_body`（`execute_auxiliary` 的 hold 分支第 358-365 行已有 body），`pour_return` 用插值回到该参考，并做路径检查。
- `unhold`：`self.holding = False`，校验 `payload` 仍存在且 `trial_verified`，保持底盘停止。

边界说明：翻转速度、余流等待、分几次倒、何时回正——这些策略属于张恩同控制器的职责，协议只提供「翻 / 回正」两个原语。液面读数由张恩同控制器通过吕佳恒的手机相机桥（HTTP `GET /read`）自行获取，机器人协议不承载读数。

### 5. holding 期间的轻量观测 — `tasks/session.py` `Supervised.capture()`

现状：每轮 `capture()` 经 `measure_scene` 重建场景点云。holding 期间场景不变且点云重建耗时，建议跳过 `measure_scene`、复用上次 scene；但 `head_rgb.jpg`、`head_depth.png`、`body_state.json` 等观测文件的采集与保存必须保持不变（倾倒控制器依赖它们判断瓶姿与等待时机）。场景新鲜度（`max_age_s`）在 holding 期间的处理请自行决定并说明理由。

### 6. 请求头中立化 — `tasks/session.py` `serve()`

现状（第 191 行）：request 里 `provider="gpt"` 写死。倾倒控制器或状态机作为协议对端时该字段无意义，建议改为配置项或按对端类型设置，不改变现有 Codex 路径的默认行为。

## 设计约束（不得违反）

1. 离线测试全部通过：`cd exp && .venv/bin/python -m unittest discover -s tests -v`（当前基线 52 个测试 OK，10 个 skip）。
2. 安全逻辑不动：控制权租约（`ConsoleLease`）、原厂碰撞检测、人工急停处理、`stop()` 的底盘零速逻辑一律保持现状。
3. 向后兼容：现有 15 条指令（pose/open/close/observe/sense/survey/head/lift/drive/confirm_grip/transport/plan_exit/hold/stop/finish）的校验与执行语义不变。
4. holding 白名单的扩展不得顺带放开任何非倾倒动作的权限。

## 建议的验证方式

- 为新增指令补离线测试（沿用 `tests/` 的 Mock 风格，参考 `test_session.py` 的 mock 后端与 `test_onsite.py` 的 `Supervisor` 构造方式）。
- `pour_tilt`/`pour_return` 的校验逻辑在离线回放中可测：用历史观测目录跑 `Replay` 后端（参考 `test_replay.py`）。
- 真机执行不做自动化验证：倾倒动作风险高，真机前需人工 review，现场由专人守急停。

## 请你判断的问题

1. 以上 5 处是否都必要？有没有更小或更优的实现方式？
2. 竖直检查绕过的最佳形式是什么（`read()` 加参数、独立读取方法，还是其他）？
3. `pour_tilt` 用 ZYX 欧拉角还是绕瓶轴增量，与你的 `cartesian_path` 接口更贴合？
4. 液面读数走协议外的 HTTP 手机桥（吕佳恒模块），倾倒控制器自行拉读数——协议内是否还需要为「读数已完成、瓶姿已稳定」留任何同步指令，还是完全不需要？
5. 是否有本文未覆盖的状态需要处理（如倾倒中途 `stop`、读数失败时倾倒控制器如何安全退出、`pour_return` 后瓶身仍倾斜）？

## 交付要求

- 改动落在当前分支（`lwz/midterm-approach`），提交信息英文、动词开头。
- 全部离线测试通过。
- 在提交说明或 PR 描述中列出：对上述 5 处的采纳/修改/拒绝情况，以及每处判断的理由。
