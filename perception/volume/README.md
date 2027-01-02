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

## 3. 抓拍与广角观测切换（可选）

除 `/read` 体积读数外，服务还支持直接拉取原始 JPEG 图像（`GET /capture`，不跑体积读数）用于辅助观测（如检查瓶口对准、是否外洒），并可在广角与量筒读数态之间一键切换：

| 接口 | 说明 |
| --- | --- |
| `GET /capture` | 抓拍并返回当前视角的原始 JPEG 字节流（`Content-Type: image/jpeg`），不做体积读数。 |
| `GET /wide` | 切到广角 + 连续自动对焦（默认 `zoom=0.6`），切换前自动记住当前读数态参数与对焦点。可传 `?zoom=<倍率>`，范围 `[0.6, zoomMax]`（最小 `0.6`，最大 `30`，超出会自动截断）。 |
| `GET /restore` | 切回原量筒读数配置，并在服务端内部自动按原对焦点完成一次重对焦与重新锁定，返回后即可直接开始读数或拍摄。 |
| `GET /config` | 底层相机参数微调（按需使用），支持 `zoom`、`ev`、`focus_mode`（`continuous`/`auto`/`locked`）、`focus_x`、`focus_y`、`camera`、`preset`（`auto_12mp`/`fast_4mp`/`max`）；`GET /status` 可查当前参数与 `zoomMin`/`zoomMax`。 |

典型用法：

```bash
# 1. 切到广角（默认 0.6x，或传入自定义倍率如 /wide?zoom=0.8）
curl http://<服务IP>:8444/wide

# 2. 广角下抓拍一张或多张照片用于辅助判断
curl -o wide.jpg http://<服务IP>:8444/capture

# 3. 切回原读数机位并自动重对焦锁定（之后直接调 /read 即可）
curl http://<服务IP>:8444/restore
```

> 若切到广角后忘记手动调用 `/restore` 而直接请求 `/read`，服务端也会先自动恢复并重对焦，再执行读数。

## 4. 使用注意事项

- **静置再读**：每次停倒后等待约 **2 s** 让液面波动和气泡稳定后再请求读数。
- **避免遮挡**：读数时确保机械臂与瓶身不遮挡 5～50 mL 刻度段。

## 5. 实现原理简述（`cv`）

1. **直接刻线提取**（`detect_ticks.py`）：不依赖模板或标定，直接提取 50～5 mL 共 46 条刻线曲线，在量筒窄带内完成全分辨率追踪，并通过 5 mL 长短刻线周期校验。
2. **筒壁定位与 3D 透视拟合**（`cv_reader.py`）：在刻线两侧窄带拟合左右筒壁得到真实筒心、半径与轻微倾角，再联合长刻线拟合二次弯曲度曲线，自动适配不同拍摄高度与俯仰角。
3. **前弧液面定位**：在 5 mL 以下液柱自动采样 CIELAB 液色，自底向上追踪空气→液体上边界，结合筒壁外缘交点与 3D 椭圆模型锁定粗液位，再沿刻线平行的前弧曲线做局部液柱颜色精修。
4. **1 mL 刻线插值**：按相邻两条 1 mL 实测刻线线性插值（4～5 mL 与 50～51 mL 按相邻 1 mL 间距外推）。
