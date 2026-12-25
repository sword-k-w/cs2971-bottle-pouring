# 左臂绕瓶口下沿倾倒

入口为 [open_pour](test/live_pivot.py)，单独接在 `prepare_pour_pose(..., wait_for_success=True)` 成功、整机停稳且原控制权释放之后。现有 `live_trip outbound` 仍停在准备姿态。程序不会移动底盘、升降柱或右臂，不操作夹爪。仅做过离线验证。

## 1. 保存参考

从仓库根目录执行。使用 [requirements.txt](requirements.txt) 的 Python 3.11 环境，包含 SciPy 和厂商 SDK。共用 [common.json](calibration/common.json) 的左臂零位、指垫中心和相机标定。确认升降高度、相机安装和夹持方式与标定一致。

用封盖空瓶示教已对准、尚未出液的起始姿态。示教时先在瓶身确实竖直时记录左臂末端 RPY，再移动到参考姿态。释放控制权，保持静止。以下命令只读取控制台，不接管或调用 GPT。目录必须是新目录。重抓和交接分别记录，避免混用夹持关系。

```bash
.venv/bin/python -B -m grab_and_move.test.live_pivot \
  --server HOST:8088 --reference grab_and_move/test/runs/pour-left --capture
```

保存 `reference.json` 和同目录的 `head_rgb.png`、`left_wrist_rgb.png`、`right_wrist_rgb.png`、`head_depth.png`。前三张为 RGB，深度为 16 位毫米 PNG。只在组装模型请求时转换为厘米灰度图。也可按 [配置模板](calibration/pour.example.json) 手工准备同名文件，填入实际传感器的 frame_id。参考图必须与当前图的来源、分辨率分别一致。

在生成的 `reference.json` 中补全 `bottle`。所有长度用米。

| 字段 | 现场数据 |
| --- | --- |
| upright_rpy_deg | 同一夹持关系下，瓶身直立时实测的左臂末端 [roll, pitch, yaw]，单位度。不要填关节角。准备姿态有预倾时不能把它当成零度 |
| grip_to_mouth_m | 沿瓶轴从指垫夹持中心量到瓶口中心的距离 |
| lip_radius_m | 瓶口出液边缘半径 |
| height_m | 瓶底到瓶口平面的高度 |
| body_radius_m | 包含瓶肩、外凸边缘的最大外半径 |
| cylinder_outer_radius_m | 量筒外半径，含凸缘 |

当前模型假定夹持中心在瓶轴上、瓶口为圆形、夹持无滑移。发生偏心、换抓、滑移或场地变化时需重新核实。开度不变不能证明没有滑移。

不带 `--capture` 或 `--execute` 时只离线检查参考文件、角度和速度，不采集当前图像、不做现场逆解。

```bash
.venv/bin/python -B -m grab_and_move.test.live_pivot \
  --reference grab_and_move/test/runs/pour-left --tilt 30.5 5 --tilt 0 8
```

## 2. 对准和旋转

左爪已持瓶、右爪空载、关节位置模式、全程净空、现场有人值守急停时才执行。先用封盖空瓶，首轮选接近实测起始倾角的小幅变化。下例的数值只展示接口。配置 OPENAI_API_KEY 和 OPENAI_MODEL。执行会把两组图像、位姿和标定数据发送给模型并产生费用。

```bash
.venv/bin/python -B -m grab_and_move.test.live_pivot \
  --server HOST:8088 --reference grab_and_move/test/runs/pour-left \
  --tilt 30.5 5 --tilt 0 8 --execute
```

每个 `--tilt` 后依次是绝对瓶身倾角和正角速度。0° 竖直，90° 水平。支持小数，速度范围 5–20°/s，目标小于当前倾角时反向转。命令行对准后先预检所有指定段，再逐段按实测起点重算。最后停在最后一个目标角，不自动回正。若最后一段仍处于出液角，液体可能继续流出。

外部控制器可在同一上下文中多次改角，使用示例如下。

```python
import os
from openai import OpenAI
from grab_and_move.test.live_pivot import open_pour

with OpenAI(timeout=40, max_retries=0) as client, open_pour(
    "HOST:8088", "grab_and_move/test/runs/pour-left",
    client=client, model=os.environ["OPENAI_MODEL"],
) as arm:
    print(arm.pivot.point)  # left_zero 下的虚拟支点，米
    arm.preflight([(30.5, 5), (34, 7.5), (0, 10)])
    result = arm.tilt_to(angle_deg=30.5, speed_deg_s=5)
    print(result.angle_deg, result.planned_s, result.command_s)
    arm.tilt_to(34, 7.5)
    arm.tilt_to(0, 10)
```

上下文进入时已执行视觉对准。预检不会发送倾倒命令。建议将所有已知目标和回正角都纳入预检。每次调用阻塞到该段结束并复核，段间有计算、通信和停稳时间。返回值依次为根据实测末端和夹持标定推算的瓶身倾角、计划运动时间、实际发送指令耗时。禁止并发发送。会话结束后不得复用。

## 3. 执行边界

- [视觉规划](pivot_gpt.py) 每轮传当前四图、参考四图、两组双臂末端、左臂关节、头部、升降及标定。GPT 输出当前量筒口中心和一次 `left_zero` 绝对末端目标。单次指垫和末端平移最多 10 mm，旋转最多 2°，累计指垫行程最多 50 mm、旋转 6°、最多 6 次。控制台 `/api/pose` 成功后复核实测位姿并重新取图。相机未做 RGB-D 像素配准，GPT 的毫米级空间估计需现场检验。
- 对准后重新采集，由 GPT 提出量筒口中心、瓶口中心、下沿支点和水平倾倒方向。当前只支持从左向右。程序用实测姿态和已知瓶身几何校验，支点偏差超过 3 mm 或相对首轮量筒口估计偏差超过 5 mm 时不倾倒。最终锚点取标定下沿，避免发出一次跳变指令。方向和瓶轴决定竖直倾倒平面，竖直时选朝向量筒的边沿。
- [轨迹计算](pivot.py) 使用绝对瓶轴角，按不超过 1° 的间隔求逆解。检查模型关节范围、相邻解连续性、部分机身净空和瓶身包络。瓶子以最大半径圆柱近似。固定支点太靠内时，回到 0° 可能撞筒，这种轨迹会被拒绝。调整参考位置后重新规划，不要缩小器具尺寸规避检查。未覆盖双臂、手指、桌面、管线和所有障碍物的完整碰撞检查。
- [执行器](pivot_control.py) 在同一 8088 控制权下连接同主机的 50051 SDK，仅对左臂以约 25 Hz 发送定时关节位置。每次指令前读取关节并复核跟踪。速度是瓶身轨迹设定值，非 J6 速度或实测恒速保证。实际速度、控制台与 SDK 协同、网络延迟和跟踪容差需现场验证。此模块不检测液流、不控制体积。
- 租约、持瓶反馈、任务、时序或跟踪异常时中止并尝试请求停止。不会重发结果未知的指令、松爪或盲目回正。断网和软件停止不能保证机械停止或停止出液，须现场处置。

## 离线测试

```bash
.venv/bin/python -B -m unittest grab_and_move.test.test_pivot
```
