# 倾倒模块真机测试流程

本文说明如何从只读检查逐步推进到有色液体完整闭环倾倒。所有命令均在仓库根目录执行。

> 当前代码已通过离线测试，但尚未完成真机端到端验收。不得跳过只读和封盖测试直接使用开盖液体。

## 1. 当前测试边界

统一真机入口为：

```bash
exp/.venv/bin/python -m pouring.live_cli --help
```

它假设：

- 机器人已经抓稳瓶子；
- 持瓶臂已人工移动到量筒上方附近；
- 夹爪开度在测试期间保持不变；
- 底盘、升降柱和另一条机械臂保持静止；
- 倾倒关节默认为零起始编号 `5`，即 J6；
- 当前独立 CLI 会构造临时 `PourReady`，用于分阶段真机验证，不等同于任务控制器真实抓取阶段生成的交接数据。

完整任务控制器接入时，应使用抓取阶段真实产生的 `PourReady` 和同一控制会话，不能使用临时值替代。

`pouring.live_cli`、`X2JointPourer`、`X2PourExecutor`和旧版`PouringController`
属于独立真机实验路径，不得作为完整任务的动作授权依据。它们用于分阶段验证SDK、
J6方向、相机、模型和感知服务。完整任务必须由总控提供真实`PourReady`，并通过
公共`ArmRobotPourExecutor`提交轨迹，让公共执行层核验当前阶段授权。暂停后旧执行器
不得复用，恢复时必须使用新阶段接口重新构造执行器。

## 2. 安全要求

每次会运动的测试都必须满足：

1. 一名操作员始终站在急停旁。
2. 清空机械臂、瓶子和量筒周围的无关物体。
3. 确认另一条机械臂、头部、升降柱和底盘不会进入运动区域。
4. 第一轮运动只使用空瓶；第二轮使用封盖瓶；确认动作方向后才允许开盖。
5. 首次有液体测试只装少量有色水，量筒保持空置并放置接液托盘。
6. 出现夹爪滑动、瓶口远离量筒、关节方向错误、异常噪声、通信中断或状态未知时立即急停。

不要用真实危险液体、热液体、腐蚀性液体或易燃液体测试。

## 3. 环境检查

确认当前分支和工作区：

```bash
git branch --show-current
git status --short
```

确认虚拟环境可用：

```bash
exp/.venv/bin/python --version
exp/.venv/bin/python -c "import x2robot; print(x2robot.__file__)"
```

执行离线回归测试：

```bash
python -m unittest discover -s pouring/tests -v
python -m unittest discover -s controller/tests -v
python -m controller.examples.robot_pour
```

通过条件：`pouring` 测试全部通过；`controller` 测试除缺少可选模型依赖导致的 skip 外全部通过；离线示例返回成功的 `PourResult`。

## 4. 第一级：SDK只读连接

连接机器人并读取双臂关节，不切换运动控制模式：

```bash
exp/.venv/bin/python -m pouring.hardware_test status \
  --server 192.168.31.124:50051 \
  --arm both
```

通过条件：

- 能显示机器人型号、电量和静态信息；
- 左右臂各显示6个关节值；
- 终端明确显示没有发送机械臂运动命令；
- 关节读数与当前姿态基本一致且连续执行时没有异常跳变。

失败时不要继续。先检查SDK版本、机器人服务、网络和控制程序互斥锁。

## 5. 第二级：三相机和状态采集

选择实际持瓶臂，例如右臂：

```bash
exp/.venv/bin/python -m pouring.live_cli \
  --server 192.168.31.124:50051 \
  --arm right \
  --output pouring/data/observe.json \
  observe
```

该命令不调用模型、不发送动作。检查结果：

```bash
python -m json.tool pouring/data/observe.json
```

通过条件：

- `front`、`left_wrist`、`right_wrist` 三路JPEG长度均大于零；
- 双臂末端状态、夹爪、头部、升降和底盘状态存在；
- 持瓶臂选择正确；
- 相机画面中能观察到瓶子、量筒或其关键区域。

## 6. 第三级：WALL-OSS只推理

使用环境变量设置API密钥，不要把密钥写入代码、日志或Git：

```bash
read -rsp "WALL-OSS API key: " WALL_OSS_API_KEY; echo
export WALL_OSS_API_KEY
```

只调用模型并保存受限动作，不执行机器人运动：

```bash
exp/.venv/bin/python -m pouring.live_cli \
  --server 192.168.31.124:50051 \
  --arm right \
  --output pouring/data/infer.json \
  infer \
  --error-x-mm 2 \
  --error-y-mm -1 \
  --max-translation-mm 3
```

通过条件：

- WebSocket连接和推理成功；
- 输出动作只包含允许执行的受限双臂动作结构；
- 持瓶臂位移未超过 `3 mm`；
- 非持瓶臂、夹爪、底盘、升降柱和头部没有被允许运动；
- 机器人实际没有运动。

模型返回动作并不代表动作安全。禁止把全零假状态生成的动作下发真机。

## 7. 第四级：J6方向和回正

先卸下瓶子或使用轻质空瓶。测试J6正方向的 `2 deg` 小动作并自动回正：

```bash
exp/.venv/bin/python -m pouring.hardware_test joint \
  --server 192.168.31.124:50051 \
  --arm right \
  --joint-index 5 \
  --direction 1 \
  --delta-deg 2 \
  --hold 0.3 \
  --motion 1.5 \
  --execute
```

按提示输入 `MOVE`。通过条件：

- 瓶口朝预期倾倒方向运动；
- 只有持瓶臂J6发生主要变化；
- 动作结束后回到测试前关节位置；
- 回正误差、异常振动和夹爪变化均可接受。

若方向相反，停止测试并把后续命令的 `--direction` 改为 `-1`。不要通过增加角度猜方向。

## 8. 第五级：封盖瓶倾倒轨迹

装上封盖瓶，确认瓶内即使有水也无法流出。执行最小档倾倒脉冲并回正：

```bash
exp/.venv/bin/python -m pouring.hardware_test empty \
  --server 192.168.31.124:50051 \
  --arm right \
  --joint-index 5 \
  --direction 1 \
  --level fine \
  --execute
```

重点观察：

- 瓶口轨迹是否朝向量筒；
- 瓶身和夹爪是否碰撞量筒、桌面或机器人本体；
- 夹持是否滑动；
- 回正后瓶子是否回到测试开始时的直立参考，而不是机械臂零位；
- 每轮只发生一次回正。

只有封盖测试连续成功三次，才进入VLA运动测试。

## 9. 第六级：单帧VLA微调

左爪持瓶的现场记录见[WALL-OSS 单步微调与试倒交接](wall-oss-pour-handoff.md)。该次联调单独审查了保存的预测。下方右臂示例会重新采集并请求推理。

继续使用空瓶或封盖瓶，动作频率保持 `5 Hz`，只执行模型第一帧：

```bash
exp/.venv/bin/python -m pouring.live_cli \
  --server 192.168.31.124:50051 \
  --arm right \
  --output pouring/data/adjust.json \
  adjust \
  --error-x-mm 2 \
  --error-y-mm -1 \
  --max-translation-mm 3 \
  --execute-steps 1 \
  --action-hz 5
```

按提示输入 `MOVE`。通过条件：

- 只移动持瓶臂；
- 夹爪开度保持不变；
- 末端位移不超过设定上限；
- 动作结束后恢复关节位置控制模式；
- 反馈确认到位，另一臂未发生明显移动。

一次成功后仍不要立即增加 `execute-steps`。当前流程预期使用小步修正后重新观察，而不是连续播放整段模型动作。

## 10. 第七级：启动液流落点服务

顶部相机服务默认使用端口 `8446`。在一台能访问机器人SDK的电脑启动：

```bash
exp/.venv/bin/python -m perception.flow.server \
  --server 192.168.31.124:50051 \
  --cylinder-diameter-mm 32
```

另开终端检查：

```bash
curl http://127.0.0.1:8446/healthz
curl http://127.0.0.1:8446/read
```

通过条件：

- `/healthz` 返回成功；
- 服务先稳定识别量筒，再确定量筒口椭圆；
- `/tmp/flow-debug.jpg` 中量筒口定位正确，没有把电线圆环识别为量筒口；
- 移动量筒后，服务能够重新稳定定位，而不是继续使用旧坐标。

头部、升降柱、底盘或量筒位置改变后必须等待重新标定稳定。

## 11. 第八级：启动量筒体积服务

当前体积服务默认使用华为手机和端口 `8444`。手机打开 `CylinderCam` 并通过USB连接后启动：

```bash
python -m perception.volume.hdc_camera --hdc "path/to/hdc.exe"
```

检查：

```bash
curl http://127.0.0.1:8444/read
```

若服务在辅助电脑，把后续URL改为：

```text
http://<辅助电脑IP>:8444/read
```

通过条件：

- 空筒或低液面返回合理的 `below_range` 或 `unreadable`；
- 加入已知体积有色水后返回 `status=ok` 和合理的 `volume_ml`；
- 连续读取没有明显倒退或大幅跳变；
- 相机画面不被机械臂和原料瓶长期遮挡。

没有可用体积服务时，只能测试试流和落点，不能验收定量倾倒闭环。

## 12. 第九级：短试流和落点验证

准备少量有色水、开盖瓶、空量筒和接液托盘。先清空液流缓存：

```bash
curl -X POST http://127.0.0.1:8446/reset
```

统一 `pour` 命令会从保守角度开始，每次增加角度，检测到液流后回正并读取落点。首次使用较小最大角和较少尝试：

```bash
exp/.venv/bin/python -m pouring.live_cli \
  --server 192.168.31.124:50051 \
  --arm right \
  --output pouring/data/short-flow.json \
  pour \
  --color blue \
  --target-ml 5 \
  --flow-url http://127.0.0.1:8446/read \
  --volume-url http://127.0.0.1:8444/read \
  --joint-index 5 \
  --direction 1 \
  --start-angle 20 \
  --angle-step 1 \
  --max-angle 25 \
  --probe-hold 0.1 \
  --motion-time 1.5 \
  --max-attempts 3 \
  --execute-steps 1 \
  --action-hz 5
```

按提示输入 `MOVE`。首次试流的目的不是达到目标体积，而是验证：

- 起流搜索每次只增加 `1 deg`；
- 检测到液流后不再继续增加角度；
- 每次试流后都回正；
- 流入量筒时落点结果有效；
- 流到量筒外时先回正，再执行不超过 `3 mm` 的VLA修正，然后重新试流；
- 达到最大角仍无流时停止，不继续盲目加角度。

注意：`target-ml=5` 位于量筒下限附近，体积服务可能返回 `below_range`。这一步应以动作日志和液流落点为主，不应据此宣称定量闭环已经通过。

## 13. 第十级：完整定量闭环

短试流通过后，将目标设置为量筒可靠量程内的值，例如 `20 mL`：

```bash
exp/.venv/bin/python -m pouring.live_cli \
  --server 192.168.31.124:50051 \
  --arm right \
  --output pouring/data/full-pour.json \
  pour \
  --color blue \
  --target-ml 20 \
  --flow-url http://127.0.0.1:8446/read \
  --volume-url http://127.0.0.1:8444/read \
  --joint-index 5 \
  --direction 1 \
  --start-angle 20 \
  --angle-step 1 \
  --max-angle 35 \
  --probe-hold 0.2 \
  --motion-time 1.5 \
  --max-attempts 100 --max-pour-attempts 100 \
  --execute-steps 1 \
  --action-hz 5
```

完整流程为：

```text
确认当前夹持
  -> 保守角度短试流
  -> 未出流则逐度增加
  -> 出流后回正并读取落点
  -> 落点偏离则VLA小幅修正
  -> 重新短试流验证
  -> 读取试流后的量筒体积
  -> 根据剩余体积选择粗/中/细倾倒动作
  -> 每次回正并静置
  -> 重新读取体积
  -> 达到目标或安全停止
```

通过条件：

- 液流落在量筒口安全区域后才进入正式倾倒；
- 试流产生的液量被首次正式读数计入；
- 每轮倾倒只回正一次；
- 读数未知时只补读，不再次倾倒；
- `above_range`、超量、持续倒退、夹持变化、动作失败或回正失败都会停止；
- 最终结果文件中的 `success=true`，且 `measured_ml` 满足目标容差。

## 14. 暂停恢复验收

任务控制器暂停后恢复时，必须重新绑定新的执行器并调用 `resume_from_hold()`。验收要求：

1. 恢复后的第一项外部操作是读取量筒体积。
2. 补读成功前不得再次倾倒或重复试流对准。
3. 恢复后沿用暂停前累计倾倒次数。
4. 夹持、会话或 `handoff_id` 变化时禁止恢复。

独立 `live_cli` 当前不保存跨进程会话，因此暂停恢复应通过统一任务控制器测试，而不是结束CLI后重新运行命令来模拟。

## 15. 失败处理

以下任一情况都必须停止本轮测试：

- `hold_changed`：夹持或底盘状态变化；
- `return_failed`：回正失败；
- `above_range` 或 `overshoot`：量筒超量；
- `non_monotonic_reading`：读数持续倒退；
- `reading_unavailable`：有限补读后仍不可读；
- `flow_alignment_failed`：无法检测液流或落点无法收敛；
- WALL-OSS超时、返回非法动作或动作反馈未知；
- SDK断开、控制模式恢复失败或另一臂发生移动。

失败后不要直接重跑完整命令。先回收现场、确认瓶子处于稳定姿态、检查结果文件和服务日志，再从对应的前一级测试重新验证。

## 16. 建议的验收记录

每次真机测试至少记录：

- Git commit和分支；
- 机器人型号、SDK版本和服务地址；
- 持瓶臂、J6方向和瓶子是否封盖；
- 液体颜色、初始液量和目标体积；
- `start-angle`、`angle-step`、`max-angle`；
- 液流服务和体积服务地址；
- `observe`、`infer`、`adjust`及`pour`输出JSON；
- `/tmp/flow-debug.jpg`；
- 是否触发急停、错误码和人工观察结果。

推荐严格按以下顺序签字确认：

```text
SDK只读
-> 三相机采集
-> WALL-OSS只推理
-> 2度J6方向与回正
-> 封盖瓶脉冲
-> 单帧VLA微调
-> 液流服务
-> 体积服务
-> 少量有色水短试流
-> 20 mL完整闭环
-> 暂停恢复
```
