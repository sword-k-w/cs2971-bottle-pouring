# 取瓶量液实验

新版总控从仓库根目录运行 `exp/.venv/bin/python -m exp.staged.demo`。下面的独立实验和真机工具从 `exp/` 运行，共享 `.venv/` 和 `common.py`，用 `python -m 包名.模块名` 启动。首次安装 SDK 请看[真机接入与标定手册](docs/README.md)。

**[分阶段总控联调](staged/README.md)** · **[独立 X1 与 GPT API](tasks/gpt.md)** · **[真机启动](execution/README.md)** · **[Codex 多轮动作规划](tasks/README.md)** · [实验配置](configs/experiment.yaml)

真机任务提示词：[目标瓶抓取、水平重抓与量筒旁悬停](docs/bottle-transfer-prompt.md)。

## 按功能找入口

| 目录 | 用途 | 主要入口 |
| --- | --- | --- |
| [staged](staged/README.md) | 总控联调、持瓶交接和暂停恢复 | `integration.py`、`cycle.py`、`demo.py` |
| [diagnostics](diagnostics/) | SDK 连通性、状态导出、交互式动作检查 | `check_connect`、`dump_state`、`smoke_test` |
| [cameras](cameras/) | 实时预览、连拍、量筒标定采图 | `live_cameras`、`capture_cameras`、`cylinder_calib_capture` |
| [perception](perception/) | RGB-D 配准、四色选瓶、场景定位 | `register_head_rgbd`、`target_selector.py`、`x1_scene_perception` |
| [teleop](teleop/README.md) | 机械臂网页控制台、示范录制 | `arm_console` |
| [grasp](grasp/) | 真机抓取、运动学与轨迹检查 | `real_grasp_controller`、`x1_real_kinematics.py`（库） |
| [execution](execution/README.md) | 真机预检、控制权与动作监督，调用 navigation 和 safety | `python -m tasks.run --live HOST:PORT` |
| [tasks](tasks/README.md) | 多轮动作交接、回放与仿真 | `python -m tasks.run --help` |
| [planners](planners/) | GPT API、指令与参数校验 | `gpt_api.py`、`codex.py`、`base.py` |
| [wallx](wallx/) | 动作预测、离线对齐检查、执行函数 | `wallx_predict`、`check_action_alignment`、`wallx_arm_execution.py`（库） |
| [sim](sim/README.md) | USD 场景、MuJoCo 抓取与搬运 | 按仿真指南直接运行 `python sim/脚本名.py` |
| [docs](docs/) | 实验手册、背景知识、测量表和助教问题清单 | [现场测量表](docs/measurements.md) |

## 离线检查

以下命令不连接机器人。最后一条启动模拟控制台，在浏览器打开 <http://127.0.0.1:8765>，按 Ctrl+C 停止服务。

```bash
.venv/bin/python -m diagnostics.check_connect --help
.venv/bin/python -m perception.detect_yellow_bottle --help
.venv/bin/python -m teleop.arm_console --demo
```

真机操作前阅读[安全注意事项](docs/README.md#安全红线)。WALL-X 预测会读取真机观测并调用远程推理服务，运行前检查脚本中的服务器和项目路径。

## 本地数据

Codex 实验记录在 [data/experiments/](data/experiments/)，按上海时间和目标颜色分目录。每轮原始图像和状态见 `turn-XXXX/observation/`，详见[实验记录说明](tasks/README.md#实验记录)。

`data/`、`.venv/` 和 Python 缓存由 Git 忽略。相机照片在 `data/cameras/`，量筒标定图在 `data/cylinder_calib/`，示范在 `data/episodes/`，模拟示范在 `data/episodes/demo/`。仿真示例使用 `data/sim/`。

真机运动学模块默认从 `data/head-registration-Ym7VUSCe/` 读取头部相机标定文件。新克隆的仓库不含这些数据，运行相关任务前需准备对应机器的标定文件。
