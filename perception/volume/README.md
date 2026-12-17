# 量筒液面体积读数模块（`perception.volume`）

面向本项目 50 mL 量筒（5～50 mL，分度 1 mL）的单帧体积读数模块，**无需标定，不要求固定相机机位**，默认使用本地 CV（`method="cv"`）。

## 1. 环境安装

Python ≥ 3.10，从仓库根目录运行：

```bash
python -m pip install -r perception/volume/requirements.txt
```

## 2. 手机 USB 取图与读数（HarmonyOS `CylinderCam` + `hdc`）

通过华为鸿蒙原生 Camera Kit App（[harmony_camera/](harmony_camera/README.md)）+ USB `hdc fport` 直传原图。（使用我的手机）

### 方式 A：手机直接插总控电脑（单机直连）

1. **换到新电脑需复制的鸿蒙SDK**： `hdc.exe` 及其同级动态库`libusb_shared.dll`
2. 手机打开 `CylinderCam`，用 USB 线连电脑。
3. 启动本地桥接服务（默认监听 `http://127.0.0.1:8444`）：

   ```bash
   python -m perception.volume.hdc_camera --hdc "path/to/hdc.exe"
   ```

   > 若使用 WSL2，需在 `C:\Users\<用户名>\.wslconfig` 配置 `networkingMode=mirrored` 并执行一次 `wsl --shutdown`

4. 在控制循环中任选一种方式调用读数：

   ```python
   # 推荐：直接拿读数 JSON（单帧失败时会自动触发双焦距补读）
   import json, urllib.request

   with urllib.request.urlopen("http://127.0.0.1:8444/read", timeout=15) as r:
       data = json.loads(r.read())      # {"method": "cv", "status": "ok", "volume_ml": 18.3, ...}
   if data["status"] == "ok":
       vol = data["volume_ml"]          # 保留 1 位小数，如 18.3
   ```

   ```python
   # 或自行拉图后读数（排查时 read_volume 可传 debug_image="debug.png"）
   from perception.volume import read_volume
   from perception.volume.hdc_camera import fetch_hdc_photo

   photo_bytes = fetch_hdc_photo(control_url="http://127.0.0.1:8444/capture")
   reading = read_volume(photo_bytes)
   if reading.status == "ok":
       vol = reading.reported_volume_ml
   ```

### 方式 B：手机插已装 `hdc` 的辅助电脑，局域网只转发读数 JSON

若总控电脑不想插手机或安装视觉依赖，可由辅助电脑 USB 本地拍照 + 算完 CV，总控电脑仅通过局域网拉取约 100 字节 的 JSON 读数（网络延时 < 5 ms）：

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
   # 只需把上面 /read 地址里的 127.0.0.1 换成 <辅助电脑IP>
   import json, urllib.request

   with urllib.request.urlopen("http://<辅助电脑IP>:8444/read", timeout=15) as r:
       data = json.loads(r.read())
   if data["status"] == "ok":
       vol = data["volume_ml"]
   ```

## 3. 返回值约定（供状态机与倾倒控制对接）

`/read` 接口返回 JSON，结构示例如下，调用方应**先检查 `status`**：

```json
{
  "method": "cv",
  "status": "ok",
  "volume_ml": 18.3,
  "reason": null,
  "capture_ms": 520.4,
  "cv_ms": 680.2,
  "used_focus_stack": false
}
```

| `status` | `volume_ml` | 含义与建议处理 |
| --- | --- | --- |
| `"ok"` | `float`（4.0～51.0） | 读数有效（在 5～50 mL 两端保留 1 mL 外推余量，避免边界抖动）。 |
| `"below_range"` | `None` | 液面明显低于 4 mL，可继续加液。 |
| `"above_range"` | `None` | 液面明显高于 51 mL，应立即停止倾倒。 |
| `"unreadable"` | `None` | 空筒（`meniscus_not_visible`）或刻线被遮挡（如机械臂经过），建议等待后重试。 |

> 异常：USB 断开、手机 App 未在前台或超时时，`urlopen()` / `fetch_hdc_photo()` 会抛出 `OSError` 子类异常，建议状态机捕获并重试。

## 4. 注意事项

- **静置再读**：每次停倒后等待约 **2 s** 让液面波动和气泡稳定后再读数。
- **背景避让**：尽量避免将与当前液体**同色**的原料瓶正对摆在量筒正后方。

## 5. 实现原理简述（`cv`）

1. **直接刻线提取**（`detect_ticks.py`）：不依赖模板或标定，直接提取 50～5 mL 共 46 条刻线曲线，在量筒窄带内完成全分辨率追踪，并通过 5 mL 长短刻线周期校验。
2. **筒壁定位与 3D 透视拟合**（`cv_reader.py`）：在刻线两侧窄带拟合左右筒壁得到真实筒心、半径与轻微倾角，再联合长刻线拟合二次弯曲度曲线，自动适配不同拍摄高度与俯仰角。
3. **前弧液面定位**：在 5 mL 以下液柱自动采样 CIELAB 液色，自底向上追踪空气→液体上边界，结合筒壁外缘交点与 3D 椭圆模型锁定粗液位，再沿刻线平行的前弧曲线做局部液柱颜色精修。
4. **1 mL 刻线插值**：按相邻两条 1 mL 实测刻线线性插值（4～5 mL 与 50～51 mL 按相邻 1 mL 间距外推）。

---

*补充：本模块同时保留了外部模型读数方法（`api_reader.py`、`gpt_reader.py`，延迟高，可达20s以上）以及旧版无线浏览器取图桥接（`phone_camera.py`，不依赖手机系统但传输慢）；运行 `python -m unittest discover -s perception/volume/tests -v` 可执行回归测试。*
