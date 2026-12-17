# 第一版定量倾倒控制

本模块实现不依赖 VLA/WAM 的第一版倾倒闭环：机械臂执行一次受限倾倒脉冲，回正并等待液面稳定，再通过 `perception.volume` 读取量筒体积，根据剩余量选择粗、中、细三档动作。

## 1. 控制流程

```text
瓶子已抓稳且瓶口已对准量筒
  -> 读取当前体积
  -> 执行一次倾倒脉冲
  -> 回正瓶子
  -> 静置约 2 秒
  -> 再次读取体积
  -> 根据剩余量选择下一档动作或结束
```

该流程刻意不在液体持续流动时读数，因为手机拍照、CV计算和液面稳定均存在延迟。任何读数异常、HTTP超时或量筒超范围都会触发回正与保持。

## 2. 文件说明

| 文件 | 用途 |
| --- | --- |
| `controller.py` | 粗/中/细倾倒状态机和安全处理 |
| `volume_client.py` | `perception.volume` 的 `/read` HTTP客户端 |
| `robot.py` | 模拟适配器和X2Robot关节位置原型 |
| `__main__.py` | 命令行入口 |
| `tests/test_controller.py` | 不连接相机和机器人的单元测试 |

## 3. 安装与液位服务

从仓库根目录安装感知依赖：

```bash
python -m pip install -r perception/volume/requirements.txt
```

手机打开 `CylinderCam`，通过USB连接后启动读数服务：

```bash
python -m perception.volume.hdc_camera --hdc "path/to/hdc.exe"
```

确认接口可用：

```bash
curl http://127.0.0.1:8444/read
```

## 4. 默认模拟运行

默认不连接机器人、不发送任何真机动作，但会调用真实液位接口并打印计划动作：

```bash
python -m pouring --target 40
```

使用辅助电脑提供液位读数时：

```bash
python -m pouring \
  --target 40 \
  --volume-url http://<辅助电脑IP>:8444/read
```

建议先通过人工分次加水运行模拟模式，确认状态机能够从 `below_range`、`unreadable` 和 `ok` 状态正确推进。

## 5. 真机模式

真机模式必须显式传入 `--execute`，并在终端输入 `POUR` 二次确认：

```bash
python -m pouring \
  --target 40 \
  --execute \
  --server 192.168.10.1:50051 \
  --arm left \
  --joint-index 5 \
  --direction 1
```

参数含义：

- `--joint-index`：零起始的倾倒关节编号，默认 `5` 即第六关节；
- `--direction`：倾倒方向，只能为 `1` 或 `-1`；
- `--stop-margin`：提前停止余量，默认 `0.7 mL`；
- `--settle`：回正后的静置时间，默认 `2 s`；
- `--max-pulses`：最大倾倒次数，默认20次。

### 重要安全限制

当前SDK示例只确认了关节位置控制，因此真机适配器采用以下保守方式：

1. 启动时读取当前六轴关节角，记录为“回正姿态”；
2. 每个脉冲只将指定关节移动到相对回正姿态的绝对偏移；
3. 保持短时间后恢复回正姿态；
4. 所有目标值经过官方关节限位裁剪。

首次真机测试必须：

1. 使用空瓶；
2. 由助教确认倾倒关节和正负方向；
3. 专人守急停；
4. 从更小角度开始；
5. 确认瓶口不会撞量筒，机械臂不会进入奇异姿态；
6. 空瓶验证完成后才加入少量水。

`robot.py`中的默认角度只是初始保守参数，不代表已经适配真机：

```python
coarse = 12 degrees, hold 0.8 s
medium = 8 degrees, hold 0.4 s
fine = 4 degrees, hold 0.2 s
```

实际出液通常存在一个起流临界角。现场应根据瓶口、剩余液量和初始持瓶姿态调整这些参数。

## 6. 感知状态处理

| 状态 | 控制行为 |
| --- | --- |
| `ok` | 使用 `volume_ml` 计算剩余量 |
| `below_range` | 保留上次可靠读数并允许继续倾倒 |
| `above_range` | 立即回正、保持并报错 |
| `unreadable` | 回正、静置并重试；超过次数后安全停止 |

首次读数若为 `unreadable/meniscus_not_visible`，控制器将其视为空筒并允许第一次粗倾倒。其他不可读原因不会触发新的倾倒动作。

## 7. 参数标定

建议现场记录每次实验：

```text
动作档位、倾角、保持时间、动作前体积、动作后体积、瓶内剩余量
```

标定顺序：

1. 找到刚开始稳定出液的临界倾角；
2. 标定粗档，使单次增量不会跨过中档区间；
3. 标定中档，使单次增量不会跨过细档区间；
4. 标定细档，使单次增量明显小于允许体积误差；
5. 根据最终误差调整 `stop_margin_ml`。

## 8. 测试

运行倾倒控制单元测试：

```bash
python -m unittest discover -s pouring/tests -v
```

运行感知模块回归测试：

```bash
python -m unittest discover -s perception/volume/tests -v
```

### 8.1 分阶段真机测试

所有真机测试命令和参数：

```bash
python -m pouring.hardware_test --help
```

第一步只连接SDK并读取关节角，不发送机械臂运动命令：

```bash
python -m pouring.hardware_test status \
  --server 192.168.10.1:50051 \
  --arm left
```

第二步测试候选倾倒关节的正负方向。首次只移动2度，并自动回正：

```bash
python -m pouring.hardware_test joint \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --delta-deg 2
```

观察方向错误时，保持关节编号不变，将`--direction`改为`-1`。如果运动轴不是倾倒轴，应停止并更换`--joint-index`，不要扩大角度试探。

第三步抓持空瓶，执行一次最小档脉冲：

```bash
python -m pouring.hardware_test empty \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --level fine
```

第四步加入少量水，测量单次脉冲前后的体积变化：

```bash
python -m pouring.hardware_test pulse \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --level fine \
  --volume-url http://127.0.0.1:8444/read
```

结果默认追加到`pouring/data/pulse_tests.jsonl`，包含动作档位、倾角、保持时间、动作前后体积和体积增量。

空瓶和单次脉冲均验证安全后，重复标定三档动作：

```bash
python -m pouring.hardware_test calibrate \
  --execute \
  --arm left \
  --joint-index 5 \
  --direction 1 \
  --levels fine,medium,coarse \
  --repeats 5
```

标定结果默认追加到`pouring/data/profile_calibration.jsonl`，结束时会打印各档体积增量的均值、最小值、最大值和范围。

所有运动子命令都必须同时满足：

- 显式传入`--execute`；
- 在终端输入`MOVE`；
- 工作空间清空；
- 已确认急停负责人；
- `joint`之后确认关节和方向正确；
- `empty`成功后才运行带水测试。

## 9. 当前边界

- 前置条件是瓶子已经抓稳且瓶口完成对准；
- 第一版不负责抓取、搬运和放回；
- 第一版不使用Wall-X、Dream、自变量模型API或WAM；
- 真机倾倒轴、方向、角度和动作完成时间必须现场验证；
- 当前`clear_action_queue()`没有底层队列可清，只保留接口供后续执行器扩展；
- 后续可加入关节到位检测、视觉瓶口对准、流速估计和自适应脉冲参数。
