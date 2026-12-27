# 量筒液面体积读数模块（`perception.volume`）

面向本项目 50 mL 量筒（5～50 mL，分度 1 mL）的单帧体积读数模块，**无需标定，不要求固定相机机位**，默认使用本地 CV（`method="cv"`）。

量筒拍照与 CV 计算由独立的读数服务主机完成，**总控电脑无需连接相机或安装视觉依赖**，仅通过局域网 HTTP 请求拉取约 100 字节的 JSON 读数（单帧读数失败时服务端会自动补读）。

## 1. 调用方式

总控电脑直接向读数服务发送 `GET /read` 请求即可（将 `<服务IP>` 替换为现场提供的读数主机 IP）：

```python
import json, urllib.request

with urllib.request.urlopen("http://<服务IP>:8444/read", timeout=15) as r:
    data = json.loads(r.read())      # {"method": "cv", "status": "ok", "volume_ml": 18.3, ...}
if data["status"] == "ok":
    vol = data["volume_ml"]          # 保留 1 位小数，如 18.3
```

命令行快速测试：

```bash
curl http://<服务IP>:8444/read
```

## 2. 返回值约定（供状态机与倾倒控制对接）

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

> 异常：服务不可达、相机断开或超时时，`urlopen()` 会抛出 `OSError` 子类异常，建议状态机捕获并重试。

## 3. 使用注意事项

- **静置再读**：每次停倒后等待约 **2 s** 让液面波动和气泡稳定后再请求读数。
- **避免遮挡**：读数时确保机械臂与瓶身不遮挡 5～50 mL 刻度段。

## 4. 实现原理简述（`cv`）

1. **直接刻线提取**（`detect_ticks.py`）：不依赖模板或标定，直接提取 50～5 mL 共 46 条刻线曲线，在量筒窄带内完成全分辨率追踪，并通过 5 mL 长短刻线周期校验。
2. **筒壁定位与 3D 透视拟合**（`cv_reader.py`）：在刻线两侧窄带拟合左右筒壁得到真实筒心、半径与轻微倾角，再联合长刻线拟合二次弯曲度曲线，自动适配不同拍摄高度与俯仰角。
3. **前弧液面定位**：在 5 mL 以下液柱自动采样 CIELAB 液色，自底向上追踪空气→液体上边界，结合筒壁外缘交点与 3D 椭圆模型锁定粗液位，再沿刻线平行的前弧曲线做局部液柱颜色精修。
4. **1 mL 刻线插值**：按相邻两条 1 mL 实测刻线线性插值（4～5 mL 与 50～51 mL 按相邻 1 mL 间距外推）。
