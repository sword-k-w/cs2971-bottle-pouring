# WALL-OSS 公共工具

`controller.wall_oss` 将观测、推理和预览分开。三个命令均不申请机器人控制权，不切模式，不发送动作。抓取和倾倒模块也可以直接导入 [WallOssClient](../controller/models/wall_oss.py)。它使用独立的动作预测接口，无需建立 GPT 会话。

左爪持瓶抵达量筒工位后，参见[准备位复核、单步微调与试倒交接](wall-oss-pour-handoff.md)。其中记录了本次使用的提示词、首帧限幅计算和实测位移。

## 环境与密钥

在仓库根目录用 Python 3.10 或以上版本安装依赖。只读采集还需要本机厂商 SDK `x2robot==1.1.2` 及其依赖。离线预览仅需 Python 标准库。

```bash
python -m pip install -r controller/models/requirements-wall-oss.txt
python -m unittest controller.tests.test_wall_oss -v
```

测试使用模拟设备和本机回环服务，无需真实 Key。只有 `infer` 需要课程 Key。客户端优先读取环境变量 `WALL_OSS_API_KEY`，未设置时读取当前克隆内的 `controller/.wall-oss-key`。该文件仅存一行密钥，已被 Git 忽略。新克隆需单独配置。可在 Bash 中用以下命令输入，当前终端关闭后失效。

```bash
read -rs -p "WALL-OSS API key: " WALL_OSS_API_KEY
echo
export WALL_OSS_API_KEY
```

## 命令行

下例选择的文件名仅供一次运行使用，后续请更换输出文件名。工具拒绝覆盖已有文件。`logs/wall-oss/` 已被 Git 忽略，观测文件包含相机原图。

### 1. 只读采集

取得现场授权后，将下方 HOST 替换成机器人实际地址。此命令只连接 SDK，不访问云端。

```bash
python -m controller.wall_oss capture --server HOST:50051 \
  --output logs/wall-oss/obs-01.json
```

[采集器](../controller/adapters/x1_observation.py)并发读取头部、双腕彩色图像、双臂末端位姿和双爪开度。检查 EX001 机型、左右臂各自的 `*_arm_neutral` 坐标系、四元数与 JPEG。对带零填充的 JPEG 保留至结束标记。七个设备时间戳的跨度默认最多 100 ms，超限时重新采整组，合计最多三轮。该值是联调初值，尚待真机验证。缺时间戳或 RPC 失败会报错。

### 2. 用保存的观测请求一次预测

```bash
python -m controller.wall_oss infer --input logs/wall-oss/obs-01.json \
  --instruction 'Keep both arms still.' \
  --output logs/wall-oss/pred-01.json
```

每次调用都会将指令、三张 JPEG 和双臂状态发往自变量，可能消耗额度。推理命令不连接机器人，不自动重发。默认使用 [WALL-OSS 开发文档](https://x2robot.com/docs/quantax1pro/v1/maas/wallx-api/api-usage-instruction)中的 `wss://maas-api.x2robot.com/v1/vla` 和 `--model-version wall-oss-1.0`。默认 `--embodiment quanta_x1_pro/gripper-g`，如实机为 H 夹爪应显式选择 `quanta_x1_pro/gripper-h`。请求关闭底盘、头部和升降动作。

G、H 夹爪输入范围分别按 0–1.52 rad、0–4.6 rad 处理。考虑已记录的端点微小超差，越界不超过 0.02 rad 时，仅将发送值限制到端点。更大超差会在连接前拒绝。原始开度保留在观测及预览起点中。

### 3. 离线查看结果

```bash
python -m controller.wall_oss preview --input logs/wall-oss/pred-01.json
```

每行相对采集起点显示 XYZ 变化和距离（毫米）、三个 RPY 分量的最短角差（度）、夹爪开度变化（弧度）。RPY 分量差不能当作关节角。保存的 `actions` 是双臂**绝对末端目标**，位置为米，姿态与夹爪为弧度。有效帧数优先取响应的 `valid_rows`，其次取握手值，均缺失时使用双臂实际返回的相同帧数。预测文件不含图片，`executed_rows` 固定为 0。

## 在组员模块中调用

已有 SDK 连接时直接调用 `capture_observation(robot)`，由调用方维护连接生命周期。也可以用下面的函数读取同一格式的本地观测。

```python
import json
from pathlib import Path

from controller.models import WallOssClient
from controller.wall_oss import preview

observation = json.loads(Path("logs/wall-oss/obs-01.json").read_text(encoding="utf-8"))
prediction = WallOssClient.from_env().predict(observation, instruction="Keep both arms still.")
print(prediction.left_arm.positions[0], prediction.right_arm.rotations[0])
print(preview(prediction, observation["state"]))
```

自行提供观测时，`images` 需要 `front`、`left_wrist`、`right_wrist` 三张同步 JPEG，接受原始字节或 Base64。每个 `state.left_ee` 和 `state.right_ee` 均需提供同一时刻的裸法兰 `position`、`rotation_rpy` 三元组及标量 `gripper`。检查左右臂顺序、坐标系和单位。只向云端发送上述字段。

模型错误、响应格式异常、超时和观测校验失败会抛出 `WallOssError`。HTTP 401 时检查凭证，403 时检查模型权限。预测不校验碰撞、抓持或可达性，不能据此宣布交接成功。实际运动由调用方通过现有执行层处理。`pouring.WallOssApiClient` 保留原有字典接口，倾倒模块继续自行限制动作和选择执行帧数。
