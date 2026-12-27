# 仿真

头部和左右腕 RGB、头部深度默认使用相机噪声模型，RGB-D 定位、导航、WALL-X 输入及机载相机录像都读取带噪观测。可用 `--sensor-seed 42` 复现噪声，用 `--sensor-noise-scale 0` 做理想图像对照；倍率默认为 1，与起点或策略的随机种子独立。深度在内存中以米表示，缺测为 NaN，保存为 16 位毫米 PNG 时缺测为 0。

默认值参考 12 月 3 日现场静止片段（`astra-yellow-w5iO78UF/cleared`），用相邻帧差分估计时间波动。头部与腕部 RGB 的单通道标准差分别取 1.6 和 1.0 个灰度级（0–255），并保留通道间相关性。深度按距离插值：在 0.45、0.75、1.05、1.40、1.90、2.60 米处标准差分别取 0.8、2.2、3.7、5.9、12.4、12.6 毫米，超出采样段沿用最近端值。模型按 1 毫米量化，平滑区和深度边缘分别以约 0.1% 和 3.7% 的概率产生瞬时缺测。该片段可以估计重复测量的波动；透明瓶持续透射、绝对测距偏差与 RGB-D 配准偏差仍需单独标定。

以下命令从 `exp/` 目录运行。USD 脚本需要提供 `pxr` 的环境；CPU 仿真脚本需要 MuJoCo、NumPy、SciPy，渲染脚本还需要 Pillow。仿真资产、模型权重和推理服务不包含在本目录中。

- `sim/build_pouring_tabletop.py`：生成桌面和托盘的 USD 资产。
- `sim/export_ex001_grasp_geometry.py`：读取 EX001 机器人和桌面的 USD，导出关节与碰撞几何。
- `sim/check_ex001_grasp.py`：对指定颜色的瓶子做 CPU 运动学抓取检查，可选输出 MP4。
- `sim/run_gpt_grasp_plan.py`：在 CPU 仿真中复现蓝瓶抓取计划。
- `sim/round_trip_carry.py geometry.json 新输出目录 --sensor-seed 43` 使用头部 RGB-D、腕部 RGB 和 IK，在瓶高三分之一处夹住后排绿瓶，送到量筒上方，再把瓶子放回原托盘并将机器人归位。输出目录含连续录像、逐段动作记录和两个终点的测量结果。
- `sim/run_wallx_ex001.py`：不带 `--endpoint` 时只保存初始观测；带 `--endpoint` 和 `--client-python` 时，经同目录的 `wallx_ex001_client.py` 请求 WALL-X 动作并在仿真中执行。客户端环境需安装 NumPy、msgpack、msgpack-numpy 和 websockets。

```bash
mkdir -p data/sim
python sim/build_pouring_tabletop.py data/sim/pouring_tabletop.usda
python sim/export_ex001_grasp_geometry.py /path/to/robot.usd data/sim/pouring_tabletop.usda > data/sim/geometry.json
python sim/check_ex001_grasp.py data/sim/geometry.json --target BlueBottle
python sim/run_wallx_ex001.py data/sim/geometry.json data/sim/observations
```
