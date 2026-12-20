# 模型服务接入

[ModelProvider](../controller/models/base.py) 为抓取、倾倒和归位模块提供相同的同步接口。模块自行选择调用时机，提供提示词、图片和输出格式，并核实返回值是否符合当前观测。总控继续调用原有的 `grasp.run()`、`pour.run()` 和 `reset.run()`。默认模拟任务不会连接模型服务。

抓取、转运和归位已提供 [GPT-6.3 Astra 接入](../exp/staged/README.md)。`controller.run --gpt` 使用真实模型和模拟设备，每轮按用量计费。

## 1. 运行离线示例

在仓库根目录使用 Python 3.10 或更高版本。基础 Mock 只需标准库，按顺序消费预设回复。

```bash
python -m controller.examples.model_example
```

使用 JSON Schema 校验或连接 Codex 时，在当前虚拟环境安装可选依赖。以下示例使用本地图片路径，Mock 只记录路径，不读取图像内容。

```bash
python -m pip install -r controller/models/requirements.txt
python -m controller.examples.model_example --schema --image arena/arena.jpg
python -m unittest controller.tests.test_models -v
```

## 2. 在模块中调用

在模块构造时传入 `ModelProvider`。同一阶段的多次请求复用一个模型会话。下例展示第一次观测和补充观测的处理，返回值仅供模块判断。

```python
from pathlib import Path
from controller.models import MockProvider, ModelProvider, model_session

schema = {
    "type": "object",
    "properties": {"visible": {"type": "boolean"}},
    "required": ["visible"],
    "additionalProperties": False,
}

def check_views(model: ModelProvider, frames: list[Path]) -> bool:
    with model_session(model) as sid:
        for frame in frames:
            reply = model.request(
                sid, "当前画面中能否看到量筒？将结果写入 visible。",
                images=[frame], output_schema=schema, timeout_s=20,
            )
            if reply["visible"]:
                return True
    return False

mock = MockProvider([{"visible": False}, {"visible": True}])
assert check_views(mock, [Path("arena/arena.jpg")] * 2)
assert mock.requests[0].session_id == mock.requests[1].session_id
```

| 接口 | 作用 |
| --- | --- |
| `create_session() -> str` | 新建对话并返回模型会话编号 |
| `resume_session(session_id) -> str` | 恢复已有对话，核对返回的会话编号 |
| `request(session_id, prompt, images=(), output_schema=None, *, timeout_s=60) -> dict` | 提交一轮文本和可选的本地图片，返回一个 JSON 对象 |
| `close_session(session_id)` | 断开当前会话连接，保留后台服务和已保存的对话 |
| `model_session(provider, session_id=None)` | 自动创建或恢复会话，退出时关闭连接，包括发生异常时 |

模型会话编号、机器人控制会话编号和观测编号各自独立。恢复模型对话只恢复对话上下文。模块仍需获取当前观测、检查动作条件。多个模块可以共用一个提供方实例并各建会话。同一个会话按顺序调用。

### 抓取模块的多轮调用

安装第 1 节的依赖后，运行[抓取观测示例](../controller/examples/grasp_model_example.py)。它默认使用 Mock，复用同一张场地图演示两轮交互。示例只记录 `observe` 和 `sense` 两种观测请求，不连接机器人。

```bash
python -m controller.examples.grasp_model_example
python -m controller.examples.grasp_model_example --mock-fault timeout
python -m controller.examples.grasp_model_example --mock-fault invalid
python -m controller.examples.grasp_model_example --mock-fault stale
```

正常运行时，第一轮建议刷新画面，第二轮收到上一轮记录后建议获取传感器数据。每轮输出一行 JSON，`executed=false`、`result.status="recorded_only"`。后三条命令分别模拟第二轮超时、指令不在允许范围和回复使用旧请求编号。它们只输出第一轮记录，在标准错误输出报告原因并返回退出码 1。

对接抓取程序时，保留原来的观测、校验和执行流程，在生成动作建议的位置调用 `propose()`。接入顺序如下。

1. 在抓取阶段开始时打开一个模型会话。每次收到 `ready`，读取本轮 `request.json`，提取 `request_id`、必要的 `context` 字段和 `previous`，通过 `images` 传入本轮图像。
2. 模块定义允许的指令和字段。模型原样返回本轮 `request_id`，调用方核对后分配本次会话内唯一的 `tag`。同一张图可对应多次请求，不能将观测编号用作请求编号。
3. 候选指令仍需经过抓取模块的 `action()` 和执行层检查。下一轮使用执行模块返回的实际反馈。模型与动作请求的关联见[架构规范](module-boundaries.md#模型调用)。示例里的 `recorded_only` 仅用于离线演示。
4. 如果模型超时、返回非法数据或请求已过期，丢弃本轮建议并上报。模型会话结束时释放模型连接，机器人控制会话由总控管理。

如需对接真实模型，设置下一节中的 `endpoint` 后运行 `python -m controller.examples.grasp_model_example --endpoint "$endpoint"`。该命令使用临时会话发送两轮场地图和状态数据，模型选择的观测指令可能与 Mock 不同。

## 3. 连接本机 Codex App Server

适配器只连接已启动的服务。使用独立的任务服务和会话，避免多个客户端同时写入同一对话。服务端需要完成登录，并能访问传入的图片绝对路径。选用云端模型时，提示词和图片可能发送给模型服务商。

在支持 Unix Socket 的 Linux 或 WSL 环境，可在独立终端运行以下命令。已有专用服务时复用它的地址。启动方式和版本支持见 [Codex App Server 官方文档](https://developers.openai.com/codex/app-server/)。

```bash
mkdir -p -m 700 "$HOME/.local/run/bottle-controller"
codex app-server --listen "unix://$HOME/.local/run/bottle-controller/model.sock"
```

在相同环境的另一个终端中，从仓库根目录运行以下命令。示例只请求一段观测摘要，标准输出为 JSON，标准错误输出会话编号。

```bash
endpoint="unix://$HOME/.local/run/bottle-controller/model.sock"
python -m controller.examples.model_example --endpoint "$endpoint" --schema --image arena/arena.jpg
```

再次运行时加上 `--session-id 上次输出的编号` 即可恢复。省略 `--model` 时使用服务端默认模型。也可以连接本机回环地址上的实验性 WebSocket 服务，例如 `ws://127.0.0.1:4500`。在 Python 中用 `CodexProvider(endpoint)` 替换上例的 Mock 即可。

每个已打开的 Codex 会话使用独立连接。客户端请求只读沙箱，提示模型只返回 JSON，遇到需要客户端处理的工具或审批请求时中止。适配器不负责登录、启动进程或执行机器人动作。

### 用场地图验证两轮推理

安装可选依赖并设置上文的 `endpoint` 后，可运行[场地图检查](../controller/examples/model_check.py)。每次检查会向真实服务提交两轮请求，使用服务端当前账号的模型额度。第一轮会传入仓库的 [arena.jpg](../arena/arena.jpg)，不连接机器人或手机。

```bash
python -m controller.examples.model_check --endpoint "$endpoint"
```

1. 第一轮要求模型根据图片报告彩色液体瓶的数量、按图像横坐标排序的颜色，以及前方托盘内的器材。程序在提示词中附带随机校验码。
2. 第二轮沿用同一会话，只发送文字，要求回忆校验码和最左侧瓶子的颜色。两轮分别使用不同的 JSON Schema。

程序将结果与该图的人工标注比较。瓶子共 4 个，从左到右为绿、蓝、黄、红，前方托盘内为量筒。两轮都符合预期时打印 `PASS` 并返回 0。输出与标注不符时打印 `CHECK OUTPUT` 并返回 1，可检查颜色或器材名称的具体用词。每轮计时包含请求和校验，不含建立会话的时间。

这项检查使用 `CodexProvider(endpoint, ephemeral=True)` 建立临时会话，在连接内保留上下文，关闭后不提供恢复。验证已保存会话的恢复请使用上一节的 `--session-id` 示例。

## 4. 输出与异常

- 每轮接收匹配当前会话和轮次的最终消息，等待 `turn/completed` 确认成功。拒绝 Markdown 包裹、重复键、非有限数值以及非对象 JSON。
- 提供 `output_schema` 时，适配器向 Codex 发送本轮的 `outputSchema`，并在本地用 JSON Schema Draft 2020-12 校验结果。Mock 使用相同的本地校验。使用服务端支持的结构，引用限制在本地，校验器不会联网下载模式。
- 建立连接及打开会话共用 15 s 等待预算。每次推理单独设置 `timeout_s`，默认 60 s，收到进度消息不会延长等待时间。它与总控的无进展提示和任务总时长相互独立。

| 异常 | 处理建议 |
| --- | --- |
| `ModelTimeout` | 已知轮次编号时尝试发送中断请求，随后断开连接。后台是否已停止仍需确认 |
| `ModelConnectionError` | 检查服务和连接。已发出的请求可能尚未结束 |
| `ModelSessionError` | 检查会话编号、是否已关闭、是否存在未结束的请求 |
| `InvalidModelOutput` | 丢弃本轮输出。由模块决定是否重新观测或结束任务 |
| `ModelError` | 上述异常的基类，也用于服务拒绝请求、轮次失败和协议错误 |

超时和断连后不会自动重发。模块可以捕获 `ModelError` 并返回带原因的失败结果，也可以交由总控统一处理。无效调用参数、错误的 Schema 或缺失文件可分别抛出 `ValueError` 或 `OSError`。Mock 支持在回复序列中放入原始文本和异常对象，例如 `MockProvider([ModelTimeout("timeout")])`。其会话仅保存在当前实例中，回复按调用顺序分配。序列也可包含接收 `MockRequest` 并返回 JSON 对象的函数。返回值沿用相同的格式校验。[模拟抓取示例](../controller/examples/robot_grasp.py)按当前请求生成回复，保留请求编号。
