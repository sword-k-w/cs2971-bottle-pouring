# 独立 X1 实验与 GPT API

分阶段总控的 `GraspBackend`、`ResetController` 和离线验证见[联调入口](../staged/README.md)。本页介绍独立实验宿主及其回调。

从仓库根目录进入 `exp/`。Python 常驻进程持有唯一 SDK 会话和控制租约，调用 [GPTPlanner](../planners/gpt_api.py) 获取一条候选动作。模型无法调用 SDK、改现场参数、解除 hold 或直接指定关节轨迹。Python 核对请求标识、阶段、最新状态、IK 和路径，再按现有执行协议处理。全程无需 Codex 会话。

## 配置和数据范围

- 环境变量 `OPENAI_API_KEY` 必填。独立实验默认使用 `gpt-6.3-astra`，可用 `OPENAI_MODEL` 显式覆盖。使用有权限且同时支持图像输入、Responses API 和严格 JSON Schema 的模型。不要把密钥写入仓库、命令参数或实验配置。使用标准库 HTTPS，无需另装 OpenAI SDK。
- 网络默认直连。已启用本机 HTTP 代理时，可在本轮终端设置 `X1_OPENAI_PROXY_PORT` 为实际代理端口。仅 OpenAI 请求走 `127.0.0.1` 的 CONNECT 隧道，仍校验官方域名证书。机器人 SDK 连接保持原样。
- 仅显式启用 `--gpt` 或调用下文的 `run_transfer(..., execute=True)` 时请求 OpenAI。每轮按 API 计费。请求包含任务说明、目标与约束、当前及前一轮头部 JPEG、当前可用腕部 JPEG、关节与夹持状态、局部几何和最近八轮动作反馈摘要。原始深度、完整状态、控制租约、文件路径和 SDK 日志保留本地。请求设置 `store=false`。使用前确认现场图像可以外发。
- 颜色从 [experiment.yaml](../configs/experiment.yaml) 读取，命令行可用 `--target` 覆盖，支持 blue、red、green、yellow。总控集成时以 Task.color 为准。默认提示文件使用第一至第四节，其他格式的自定义提示文件按全文发送。
- 每阶段最多 80 轮，每次请求限时 30 秒。等待回复时主线程持续核实现场状态。模型拒答、超时、错误响应、丢失租约或反馈异常时停止推进，不自动重发动作。动作执行前被几何检查拒绝时，换新观测重新规划。每次运行单独保存在 `data/experiments/`，包含 task.md、逐轮 context.json、request.json、proposal.json、result.json、观测和 execution.jsonl。交接成功保存 handoff.json。

## 验证与启动

每次闭爪产生的接触只能确认一次试提。第二次闭爪前要完成暂放和释放，并重新在暂放点定位目标瓶。开爪期间保留持瓶记录，动作完成且最新开度反馈通过复核后才清除。若开爪超时或反馈不一致，程序停止后续运动，保持只读监护并等待现场接管。监护过程中读数恢复也不会自动重发开爪指令。

常规采集遇到头部图像解码失败或无可用深度时，最多再采两次，日志记为 `observation_missing`。进入 hold 后及开始归位前，若只有量筒口深度不足，保持夹持和停车，最多再取两次新观测，日志记为 `rim_missing`。成功时使用通过验证的新帧。持续缺失时拒绝交接。复测不重发动作，不复用旧深度，不把位置错误、控制权丢失或设备故障作为相机噪声处理。几何检查细节见[现场手册](../execution/README.md#运行时如何复核可疑点)。

无网络测试使用模拟 API 和模拟设备。

```bash
.venv/bin/python -m unittest discover -s tests -p test_gpt_control.py -v
```

如需测试真实 API，可用有权上传的已录制帧。该方式不连接 SDK。输入帧应包含对应的 scene.json，或由参数提供其桌面与支撑面高度。

```bash
.venv/bin/python -m tasks.run --gpt --target blue --observation "${FRAME:?}"
```

真机先按[现场手册](../execution/README.md)做只读预检。下列第一条命令不调用模型，不获取控制权。第二条命令会实际请求控制权并可驱动机器人，须在本轮现场测量与保护已核实后运行。

```bash
.venv/bin/python -m tasks.run --live "${X1_SERVER:?}" --calibration "${X1_CALIB:?}"
.venv/bin/python -m tasks.run --live "${X1_SERVER:?}" --calibration "${X1_CALIB:?}" \
  --execute --site data/site.yaml --gpt --target blue --target-ml 40
```

`--target-ml` 仅记录共享任务的目标体积，本程序没有倾倒动作。默认在 hold 后重新观测并输出 GraspResult，保持会话监测，等待现场交接。独立往返测试在第二条命令末尾加 `--return-after-hold`，通过交接校验后直接归位放瓶。两种方式都不会请求倾倒。持瓶期间不要直接关闭终端。通信中断、进程被杀后不能保证保夹和停车，必须具备独立保护及现场接管方案。

真机 API 模式还需填写 [site.example.yaml](../configs/site.example.yaml) 的 transfer 段。两托盘靠近机器人的长边端点从预期停靠侧看按左至右排列，单位为米。量筒口中心及外半径和托盘边均使用本轮里程计坐标系。程序转换到 chassis_base_link，结合交接时的深度点检查量筒口。透明区域无有效深度或无法核实定位时将拒绝交接。测量和容差必须来自本轮现场，旧配置不能直接沿用。底盘里程计重置、托盘或量筒移动后须重新测量。

归位取首次抓取时记录的原瓶位作参考，使用当前点云核对空位及托盘支撑面，复核放置后才可松爪。完成条件包含持瓶臂退让和新图像重新定位到原位的目标瓶。这里的归位指返回源托盘并放瓶，不执行全机回零。

## 独立实验回调

在 exp 下运行，或让 Python 的模块搜索路径包含 exp。总控在同一进程中通过同步回调获得 PythonSession。仅传递同一会话返回的原始 PourReady 对象。不要读入磁盘快照启动真机。以下为无倾倒往返示例。

```python
from tasks.gpt_control import GraspController, ReturnController, Task, run_transfer

def workflow(task, robot):
    grasp = GraspController().run(task, robot)
    if not grasp.success:
        return grasp
    # 集成倾倒时，在此处接入同会话的执行器。仅在确认成功、回正和稳定持瓶后进入归位。
    return ReturnController().run(task, robot, grasp.ready)

# 经现场授权后，调用 run_transfer(task, server=address, site=site_path,
#                                 workflow=workflow, execute=True)
```

回调返回时，若仍持瓶，宿主保留会话并监控，现场接管前不会正常退出。程序的 stop 请求不能替代人工急停。模拟工作流测试只验证控制流与接口，无法证明真实识别、抓取稳定性、现场净空或模型决策正确。
