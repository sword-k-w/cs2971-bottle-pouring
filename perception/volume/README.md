# 量筒液面体积读数模块（`perception.volume`）

面向本项目 50 mL 量筒（5～50 mL，分度 1 mL）的单帧体积读数模块，**无需标定，不要求固定相机机位**，默认使用本地 CV（`method="cv"`）。

## 1. 环境安装

Python ≥ 3.10，从仓库根目录运行：

```bash
python -m pip install -r perception/volume/requirements.txt
```

## 2. Python 调用方式（手机浏览器实时取图，无需安装 App）

1. 手机与运行代码的电脑连入**同一局域网**，在电脑上启动取图服务（仅依赖 Python 标准库与 `openssl`）：

   ```bash
   python -m perception.volume.phone_camera
   ```

2. 用**手机浏览器**打开终端打印的 `https://<ip>:8443/?token=...`（Android 推荐 Chrome / Edge，iPhone 推荐 Safari；首次点击「高级 → 继续前往」信任本地自签名证书），选择后置主摄并保持分辨率为默认 `Balanced (~4 MP, fast)`。
   - macOS / Linux 可直连；若在 Windows 11 + WSL2（需先在 `C:\Users\<用户名>\.wslconfig` 配置 `networkingMode=mirrored` 并 `wsl --shutdown` 重启一次）运行，首次在**管理员 PowerShell** 放行 TCP `8443`：

     ```powershell
     New-NetFirewallHyperVRule -Name "WSL-PhoneCam-8443" -DisplayName "WSL Phone Camera 8443" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8443 -Action Allow
     New-NetFirewallRule -DisplayName "Phone Camera 8443" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -Profile Any
     ```

     *(项目结束后如需移除规则，在管理员 PowerShell 运行 `Remove-NetFirewallHyperVRule -Name "WSL-PhoneCam-8443"` 和 `Remove-NetFirewallRule -DisplayName "Phone Camera 8443"`。)*
3. 在控制循环中按需拉取照片并读数（请从**仓库根目录**运行，如运行子目录脚本可加 `PYTHONPATH=.`）：

```python
from perception.volume import read_volume
from perception.volume.phone_camera import fetch_phone_photo

photo_bytes = fetch_phone_photo()          # 默认请求 http://127.0.0.1:8444/capture
reading = read_volume(photo_bytes)         # 排查时可加 debug_image="debug.png"
if reading.status == "ok":
    vol = reading.volume_ml                # 原始浮点值；reading.reported_volume_ml 为保留 1 位小数
```

## 3. 返回值约定（供状态机与倾倒控制对接）

`read_volume()` 返回不可变对象 `Reading(method, status, volume_ml, reason)`，调用方应**先检查 `status`**：

| `status` | `volume_ml` | 含义与建议处理 |
| --- | --- | --- |
| `"ok"` | `float`（4.0～51.0） | 读数有效（在 5～50 mL 两端保留 1 mL 外推余量，避免边界抖动）。 |
| `"below_range"` | `None` | 液面明显低于 4 mL，可继续加液。 |
| `"above_range"` | `None` | 液面明显高于 51 mL，应立即停止倾倒。 |
| `"unreadable"` | `None` | 空筒（`meniscus_not_visible`）或刻线被遮挡（如机械臂经过），建议等待后重试。 |

> 注意：手机未连上网页、锁屏或超时时，`fetch_phone_photo()` 会抛出 `URLError` / `TimeoutError`（均为 `OSError` 子类），不会返回 `Reading`，状态机调用时建议捕获并重试。

## 4. 使用注意事项

- **取景要求**：5～50 mL 全部 46 条刻线须完整可见、竖直摆放且刻度面大致朝向手机，量筒高度建议占画面的 45%～70%；手机机位不要求严格固定。
- **静置再读**：每次停倒后等待约 **1 s** 让液面波动和气泡稳定后再调用 `read_volume()`。
- **背景避让**：尽量避免将与当前液体**同色**的原料瓶正对摆在量筒正后方。
- **耗时**：实测单次取图 + 读数共约 **3.5～4 s**（手机拍照传输约 1.4 s + `1440×1920` JPEG 的 `cv` 读数约 2.2 s），适合「分次倾倒 → 停顿读数 → 微调」的闭环，不适合放入高频伺服循环。

## 5. 实现原理简述（`cv`）

1. **直接刻线提取**（`detect_ticks.py`）：不依赖模板或标定，直接全图提取 50～5 mL 共 46 条刻线曲线。
2. **筒壁定位与 3D 透视拟合**（`cv_reader.py`）：在刻线两侧拟合量筒左右筒壁得到真实筒心、半径与轻微倾角，再联合长刻线拟合二次弯曲度曲线，自动适配不同拍摄高度与俯仰角。
3. **前弧液面定位**：在 5 mL 以下液柱自动采样 CIELAB 液色，自底向上追踪空气→液体上边界（排除挂壁液滴与异色背景瓶），结合筒壁外缘交点与 3D 椭圆模型锁定粗液位，再沿刻线平行的前弧曲线做局部液柱颜色精修。
4. **1 mL 刻线插值**：按相邻两条 1 mL 实测刻线线性插值（4～5 mL 与 50～51 mL 按相邻 1 mL 间距外推）。排查问题时可传 `debug_image="out.png"` 输出叠加调试图。

---

*补充：本模块同时保留了 `api`、`gpt` 两种外部大模型读数方法（详见 `api_reader.py`、`gpt_reader.py`）；运行 `python -m unittest discover -s perception/volume/tests -v` 可执行回归测试。*
