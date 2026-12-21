## 倒液姿态

目标为绝对关节角，单位为度。无论哪只手持瓶，两臂都调整到各自目标。

| 机械臂 | J1 | J2 | J3 | J4 | J5 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 左臂 | -3.9 | 125.7 | -73.7 | -58.8 | 0.2 | 22.9 |
| 右臂 | 27.7 | 114.5 | -107.5 | 17.5 | 0.6 | 0.5 |

[prepare_pour_pose](prepare_pour.py) 使用独立的 HTTP 会话。调用前先释放网页或其他程序的控制权。函数通过 8088 的 `/api/control/acquire` 申请控制权，轮询时维持心跳，退出时释放控制权。它不接受 `runtime.grasp()` 返回的设备视图，不连接 SDK，也不启动 X1Runtime 或 SupervisedSession。

```python
from grab_and_move import prepare_pour_pose

# 已人工确认左爪夹稳、另一爪空载、底盘停稳、路径净空且有人值守急停
prepare_pour_pose("192.168.31.125:8088", held="left")
```

通过 `POST /api/joints` **先左臂、后右臂**，每臂提交六关节绝对目标，速度 **5°/s**。接口使用弧度和弧度每秒。单臂超时根据启动前的最大关节角差除以 5°/s，再加 10 秒。左臂任务进度达到 `1.0` 且无异常时立即提交右臂，即使控制台仍显示 `running`。若控制台此时明确拒绝右臂请求并返回 HTTP 409，仅在原左臂任务转为 `succeeded` 后再次提交一次。右臂任务进度达到 `1.0` 后返回。关节角误差仅用于诊断，后续由倒液模块微调。

本流程不读 `motion.is_moving`，不据此推断底盘是否静止。保留控制台驾驶状态、导航、故障、急停、控制权和持瓶反馈检查。任务被替换、取消、超时或持瓶与健康反馈失效时中止，已接管时请求 `/api/stop`。发送结果不明确时不重发。进度达到 100% 不代表关节角已达标或整机已停稳。现场仍需关注底盘和夹持情况，程序没有碰撞检测，不自动回原位。

## 单独测试倒液姿态

在仓库根目录运行 [live_prepare.py](test/live_prepare.py)，默认只读，不申请控制权。可写 `HOST`、`HOST:8088`，旧命令的 `HOST:50051` 也会使用 8088。可用 `--console-port` 覆盖端口。

```bash
exp/.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088
```

确认底盘停稳、两臂及瓶子全程无障碍、有人值守急停并已释放网页控制权后，按实际情况二选一。空爪测试需人工确认双爪空载，报告持物时会中止。

```bash
exp/.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088 --execute-empty
```

人工持瓶时确认指定侧夹稳、另一侧空载。参数可用 `left` 或 `right`，不发送夹爪开合指令。

```bash
exp/.venv/bin/python -m grab_and_move.test.live_prepare --server HOST:8088 --execute-held left
```

先记录指定夹爪开度，接管后和运动时持续比对。开度须大于 0.15 rad 且小于 0.72 rad，与初始值相差不得超过 0.04 rad。持物标志整机共用，明确报告未持物或丢失已有信号会中止。标志从开始就未知时，依赖人工确认和开度监测，无法发现开度不变的滑落。传入 `HeldBottle` 时以其开度为基准，要求持物信号明确。脚本不验证瓶身是否直立，不执行实际倾倒。退出码 0 表示只读查询成功或双臂任务进度均已达到 100%，1 表示失败，130 表示手动中断。
