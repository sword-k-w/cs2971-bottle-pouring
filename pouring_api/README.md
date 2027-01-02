# 倒液模块调用 J6

[接口实现](j6.py)通过 8088 控制台执行持瓶臂的单次关节运动。调用前应已确认持瓶、起始姿态、旋转方向和全程净空，底盘和机械臂已停稳。接口不会启动 GPT、操作夹爪或自动回正。当前只做过离线验证，首次联调请使用空瓶并安排急停值守。

**所有角度均指 J6 关节角，单位为度。** 正数增大关节角，负数减小关节角。瓶身相对竖直方向的倾角取决于夹持和其余关节。本次粗调的预计出液倾角为 `approach.preview.pour_tilt_deg`，对应的关节目标为 `approach.preview.end_j6_deg`。

## 三个非阻塞方法

同一次持瓶全程复用同一个 `J6Controller`。每次动作都用最新实测 J1–J5 作为目标的前五项。

| 调用示例 | J6 目标 |
| --- | --- |
| `wrist.rotate_j6(delta_deg=10.0, speed_deg_s=5.0)` | 当前实测角加 10°。反向可传负增量 |
| `wrist.rotate_j6_to(target_deg=45.0, speed_deg_s=5.0)` | 绝对关节角 45° |
| `wrist.return_to_ready(speed_deg_s=10.0)` | 本次绑定的起始角 `wrist.ready_deg`。粗调结束时若已预倾，返回后仍会预倾 |

`speed_deg_s` 为正数，范围 5–20°/s。接口将目标和速度转换为 rad 和 rad/s，向 `POST /api/joints` 提交一组绝对关节角。实际速度、加减速和到位耗时由控制台及硬件决定。表中数值只演示参数含义。

构造 `J6Controller` 时同步读取起点。三个运动方法均立即返回 `concurrent.futures.Future[J6Result]`。后台线程负责申请控制权、下发、重连、监测、到位复核和释放。返回任务句柄时，控制台可能尚未收到指令。同一实例一次只接受一个动作，忙时会直接抛出 `RobotError`，不会排队。

```python
from pouring_api import J6Controller

# 在倒液模块的控制循环中保存 wrist 和 task
def start_step(wrist: J6Controller):
    return wrist.rotate_j6(delta_deg=2.0, speed_deg_s=5.0)

# 每轮采集、处理液流图像时调用一次
def poll_step(task):
    if not task.done():
        return None
    return task.result()  # 此时立即返回结果，失败则抛出后台异常
```

只有上一步成功并复核后才能提交下一步。调用方应检查每个任务的结果。提前调用 `task.result()` 会等待完成，`task.result(timeout=...)` 只限制调用方的等待时间。`task.cancel()` 无法停止已开始的机械臂运动。

成功结果为冻结的 `J6Result`，包含起始实测角 `start_deg`、目标 `target_deg`、到位实测角 `actual_deg`、请求速度 `speed_deg_s`、提交到复核完成的耗时 `elapsed_s` 和任务号 `job_id`。目标与当前角度相同时仍检查状态，跳过运动请求，返回 `job_id=None`。

## 已有统一控制会话

在倒液阶段用 [RuntimeJ6Adapter](../controller/adapters/console.py) 复用 X1Runtime 的控制权。下例中 `devices` 是当前阶段的 `ArmRobot`，`ready` 是已验收的 `PourReady`，`delta_deg` 由上层依据本次持瓶和净空确定。

```python
from controller.adapters.console import RuntimeJ6Adapter
from controller.adapters.stage import StageSession
from controller.validation import validate_binding
from pouring_api import J6Controller

def start_wrist_step(devices, ready, delta_deg, *, verified_warnings=()):
    validate_binding(StageSession(devices), ready, "pour")
    wrist = J6Controller(RuntimeJ6Adapter(devices), arm=ready.arm,
                         verified_warnings=verified_warnings)
    task = wrist.rotate_j6(delta_deg=delta_deg, speed_deg_s=5.0)
    return wrist, task
```

适配器只允许持瓶侧 J6 变化，每个动作单独占用运行时的动作权限。外层会话负责心跳和释放，必须保持到任务结束。暂停、复位或交接后旧权限失效。不要在已有会话中另传服务器地址申请控制权。

现有 `PourReady` 要求交接时瓶身直立。GPT 预倾后的 `ApproachResult` 不能作为直立交接凭据。现有定量倒液的 `ArmRobotPourExecutor.tilt_to` 使用瓶身倾角和回正判据，接入这三个关节方法时需保留上层的液量、液流及直立复核。默认执行器未切换。

## 独立粗调后调用

在同一 Python 进程里保留 [open_pour](../grab_and_move/test/live_pivot.py) 的返回值。先退出粗调的 `with`，等它释放控制权，再创建控制器。示例只走到预览区间的中点并返回，需单独确认实际出液风险。示例用 `asyncio.wrap_future` 等待动作完成，其他协程可以同时运行。

```python
import asyncio
from pouring_api import J6Controller
from grab_and_move.test.live_pivot import open_pour

async def test_halfway(server, client, model, *, verified_warnings=()):
    with open_pour(server, client=client, model=model, approach_only=True) as approach:
        print("预计出液时的 J6", approach.preview.end_j6_deg)

    wrist = J6Controller(server, arm="left", approach=approach,
                         verified_warnings=verified_warnings)
    halfway = (wrist.ready_deg + approach.preview.end_j6_deg) / 2
    task = wrist.rotate_j6_to(target_deg=halfway, speed_deg_s=5.0)
    moved = await asyncio.wrap_future(task)
    print(moved.job_id, moved.actual_deg)
    return await asyncio.wrap_future(wrist.return_to_ready(speed_deg_s=5.0))
```

- 传入 `approach` 时，起点为粗调结束时的持瓶臂实测关节角，`arm` 必须与粗调位姿的坐标系一致。绑定时复核六个关节。共享视觉往返提供 `approach.sweep` 时，目标只允许在起点和本轮路径检查得到的 `approach.sweep.end_j6_deg` 之间。预测出液点仍保存在 `approach.preview.end_j6_deg`，两者可以不同。独立粗调未提供 `sweep` 时仍限于起点和预测出液点之间。执行时不会重做视觉估计或检测液流。
- 单独运行 `--approach-only` 后命令行会退出，不保存粗调对象。若上层已独立验证运动路径，可用 `wrist = J6Controller("192.168.31.126:8088", arm="left")` 将此刻实测角作为起点。未传 `approach` 时只应用关节限位，J6 参考范围为 ±1.71 rad，约 ±97.98°。该范围不代表现场净空。
- 独立模式构造时只读状态，每个方法单独获取并释放控制权。调用间隙没有后台持瓶监测。重抓、移动机身、改变场景或其他任务接管后须重新确认起点和路径。
- `verified_warnings` 默认空。仅在现场逐项确认常驻误报后，传入本次核实的组件名集合，限 `body`、`left_gripper`、`right_gripper`。例如只核实机身误报时传 `{"body"}`。活动故障、急停和供电异常仍会阻止执行。

## 完成与异常处理

- 每次检查控制权、关节模式、健康、持物反馈和夹爪开度。独立调用时，相对绑定时的开度变化不得超过 0.04 rad。接入[视觉总控](../docs/live-controller.md#持瓶监测)时沿用跨阶段持瓶开度范围和信号历史。持物标志始终未知时沿用开度监测，无法发现开度不变的滑落。
- 任务号和类型必须匹配，等待 `succeeded`、结束后的新反馈、手臂空闲及关节速度低于 0.05 rad/s。单步旋转的关节容差为 0.5°，J1–J5 还要与起点比较。自动液量脉冲中，J1–J5 相对参考位或本次指令偏差超过 0.5° 时仅记录 `[WARNING] joint_drift`。J6 回位仍须在原始参考角 ±2° 以内。下次脉冲仍使用原始参考角。等待期限为请求角差绝对值除以请求速度，再加 10 秒。
- 仅[成对执行的 J6 液量脉冲](../pouring/README.md#回位后峰值补偿)在转出时使用 `pulse_outbound=True`，将 J6 精度判断延至回位后。此时回执的 `actual_deg` 是实际换向起点，`peak_deg` 是这段运动中采样到的距离参考位最远的 J6 绝对关节角。上层合并往返反馈，转换为沿倾倒方向的相对转角后再判断精度。
- 参数或目标范围错误抛出 `ValueError`，不下发运动。参数格式、速度和绝对目标范围在调用时检查。相对目标依赖最新实测角，超限通过 `task.result()` 报告。

## 重连与重发

每次 HTTP 请求都会新建连接。短暂通信错误最多重试 3 次，间隔依次为 0.1、0.2、0.4 秒。重试仍受原动作期限和控制权约束。

| 场景 | 后台处理 |
| --- | --- |
| 状态读取中断、反馈短暂过期 | 重新连接并读取状态，继续监测同一任务 |
| 连接被拒绝、域名解析失败、关节请求被明确拒绝（HTTP 409） | 复核控制权、持瓶、停稳、原任务号和起始姿态，再重发原 J6 绝对目标。相对增量只换算一次 |
| 运动提交后超时或回执丢失 | 重连查询新任务。能确认新关节任务就继续监测，避免重复倾倒。无法确认时停止 |
| 控制权丢失、持瓶异常、急停、任务失败或替换、超出重试预算 | 中止动作，通过任务句柄报告错误。已接管时由控制层请求停止，不自动回位或松爪 |

执行异常可能包含 `RobotError`、`RobotTimeout` 或网络异常。若任务中止，请现场核实停稳、持瓶和控制权，重新确认后创建新实例。不要在 `finally` 里无条件发回位命令。

离线测试可在仓库根目录执行 `.venv/bin/python -B -m unittest pouring_api.tests.test_j6 controller.tests.test_console`。
