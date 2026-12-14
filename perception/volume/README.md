# 量筒液面体积读数模块（`perception.volume`）

面向本项目 50 mL 量筒（5～50 mL，分度 1 mL）的单帧体积读数模块，**无需标定，不要求固定相机机位**，默认使用本地 CV（`method="cv"`）。

## 1. 环境安装

Python ≥ 3.10，从仓库根目录运行：

```bash
python -m pip install -r perception/volume/requirements.txt
```

## 2. 手机 USB 取图与读数（HarmonyOS `CylinderCam` + `hdc`）

通过华为鸿蒙原生 Camera Kit App（[harmony_camera/](harmony_camera/README.md)）+ USB `hdc fport` 直传原图。（使用我的手机）

**前置条件**：若使用 Win11 + WSL2，需在 `C:\Users\<用户名>\.wslconfig` 配置 `networkingMode=mirrored` 并执行一次 `wsl --shutdown`。

### 方式 A：手机直接插总控电脑（单机直连）

1. **换到新电脑需复制的文件**：把 `hdc.exe` 及其同级动态库（如 `libusb_shared.dll`，来自 DevEco Studio SDK 的 `toolchains/` 目录，后续可随仓库存放）整体拷到一个目录；将其加入 Windows `Path`，或运行时通过 `--hdc` / 环境变量 `HDC_PATH` 指定路径。
2. 手机打开 `CylinderCam`，用 USB 线连电脑并在手机上点「允许 USB 调试」。
3. 启动本地桥接服务（默认监听 `http://127.0.0.1:8444`）：

   ```bash
   python -m perception.volume.hdc_camera
   # 若未配 Path，可手动指定：
   # python -m perception.volume.hdc_camera --hdc "/mnt/c/path/to/toolchains/hdc.exe"
   ```

4. 在控制循环中拉图读数（从仓库根目录运行；也可直接 `GET /read` 一步完成抓拍、读数与自动双焦距兜底）：

   ```python
   from perception.volume import read_volume
   from perception.volume.hdc_camera import fetch_hdc_photo

   photo_bytes = fetch_hdc_photo(control_url="http://127.0.0.1:8444/capture")
   reading = read_volume(photo_bytes)         # 排查时可加 debug_image="debug.png"
   if reading.status == "ok":
       vol = reading.volume_ml                # 原始浮点值；reading.reported_volume_ml 保留 1 位小数
   ```

### 方式 B：手机插已装 `hdc` 的辅助电脑，局域网只转发读数 JSON

若总控电脑不想插手机或安装视觉依赖，可由辅助电脑 USB 本地拍照 + 算完 CV，总控电脑仅通过局域网拉取约 **100 字节** 的 JSON 读数（网络延时 < 5 ms）：

1. **辅助电脑（插手机）**监听局域网启动：

   ```bash
   python -m perception.volume.hdc_camera --control-host 0.0.0.0
   ```

   *(Win11 + WSL2 首次在辅助电脑管理员 PowerShell 放行 TCP `8444` 端口：)*

   ```powershell
   New-NetFirewallHyperVRule -Name "WSL-VolRead-8444" -DisplayName "WSL Volume Read 8444" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8444 -Action Allow
   New-NetFirewallRule -DisplayName "Volume Read 8444" -Direction Inbound -Protocol TCP -LocalPort 8444 -Action Allow -Profile Any
   ```

2. **总控电脑**直接请求 `/read` 获取读数：

   ```python
   import json, urllib.request

   with urllib.request.urlopen("http://<辅助电脑IP>:8444/read", timeout=15) as r:
       data = json.loads(r.read())
   if data["status"] == "ok":
       vol = data["volume_ml"]
   ```

### 常用调试接口

```bash
curl http://127.0.0.1:8444/status                              # 查看镜头、分辨率、倾角与对焦状态
curl "http://127.0.0.1:8444/config?zoom=0.6&macro=1&ev=-0.5"   # 远程切超广角/主摄、微距、曝光
curl -o shot.jpg http://127.0.0.1:8444/capture                 # 抓拍一张原图（无损去 EXIF）
curl http://127.0.0.1:8444/read                                # 拍照 + CV 读数（失败时自动双焦距兜底）
```

## 3. 返回值约定（供状态机与倾倒控制对接）

`read_volume()` 返回不可变对象 `Reading(method, status, volume_ml, reason)`，`/read` 接口返回同结构 JSON；调用方应**先检查 `status`**：

| `status` | `volume_ml` | 含义与建议处理 |
| --- | --- | --- |
| `"ok"` | `float`（4.0～51.0） | 读数有效（在 5～50 mL 两端保留 1 mL 外推余量，避免边界抖动）。 |
| `"below_range"` | `None` | 液面明显低于 4 mL，可继续加液。 |
| `"above_range"` | `None` | 液面明显高于 51 mL，应立即停止倾倒。 |
| `"unreadable"` | `None` | 空筒（`meniscus_not_visible`）或刻线被遮挡（如机械臂经过），建议等待后重试。 |

> 注意：手机未连 USB、App 未在前台或超时时，`fetch_hdc_photo()` / `urlopen()` 会抛出 `URLError` / `TimeoutError` / `ConnectionError`（均为 `OSError` 子类），不会返回 `Reading`，状态机调用时建议捕获并重试。

## 4. 使用注意事项

- **取景与对焦**：5～50 mL 全部 46 条刻线须完整落入 App 中央虚线框（约占画面 50%～65%，距离约 25 cm）；借助屏幕顶部 `Tilt` 水平仪将机身调至 `±2.5°` 内（支持倒放垫高，界面与成片均自动转正）。摆好后点击前景量筒中间刻度，绿框合焦即自动进入 **`AF: Lock`** 防跑焦。
- **静置再读**：每次停倒后等待约 **1 s** 让液面波动和气泡稳定后再读数。
- **背景避让**：尽量避免将与当前液体**同色**的原料瓶正对摆在量筒正后方。
- **自动兜底**：通过 `/read` 读数时，若单帧因倾斜或低对比度返回 `unreadable`（且非空筒），会自动触发一次上下双焦距景深合成补读。

## 5. 实现原理简述（`cv`）

1. **直接刻线提取**（`detect_ticks.py`）：不依赖模板或标定，直接提取 50～5 mL 共 46 条刻线曲线，通过 5 mL 长短刻线周期校验后在量筒窄带内完成全分辨率追踪。
2. **筒壁定位与 3D 透视拟合**（`cv_reader.py`）：在刻线两侧窄带拟合左右筒壁得到真实筒心、半径与轻微倾角，再联合长刻线拟合二次弯曲度曲线，自动适配不同拍摄高度与俯仰角。
3. **前弧液面定位**：在 5 mL 以下液柱自动采样 CIELAB 液色，自底向上追踪空气→液体上边界（排除挂壁液滴与异色背景瓶），结合筒壁外缘交点与 3D 椭圆模型锁定粗液位，再沿刻线平行的前弧曲线做局部液柱颜色精修。
4. **1 mL 刻线插值**：按相邻两条 1 mL 实测刻线线性插值（4～5 mL 与 50～51 mL 按相邻 1 mL 间距外推）。排查问题时可传 `debug_image="out.png"` 输出叠加调试图。

---

*补充：本模块同时保留了外部模型读数方法（`api_reader.py`、`gpt_reader.py`）（延迟高，可达20s以上）以及旧版无线浏览器取图桥接（`phone_camera.py`）（不依赖手机系统但传输慢）；运行 `python -m unittest discover -s perception/volume/tests -v` 可执行回归测试。*
