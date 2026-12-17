# CylinderCam（HarmonyOS Camera Kit USB 拍照桥接 App）

面向华为 HarmonyOS 5.1+ / 6.0 / 7.0（如 nova 14）的极简原生拍照服务端，通过 USB `hdc fport` 向电脑（Win11 / WSL2 / Linux）直接输出原生 Camera Kit JPEG，无需 Wi-Fi、无 `<canvas>` 二次压缩、不污染相册。

## 1. 首次编译与安装（仅需一次）

1. 在 Windows 11 安装 **DevEco Studio**（5.1 / 6.0+），登录任意已实名认证的华为开发者账号（无需与手机登录同一个账号）。
2. 在手机打开「设置 → 关于手机（连点版本号开开发者选项）→ 系统和更新 → 开发人员选项 → 开启 **USB 调试**」，用数据线连电脑并在手机上点「始终信任」。
3. 在 DevEco Studio 选择 **File → Open** 打开本目录 `perception/volume/harmony_camera`。
   - 若 DevEco Studio 提示同步 `modelVersion` / `compileSdkVersion` 以匹配本机 SDK，点确认同步即可。
4. 打开 **File → Project Structure → Signing Configs**，勾选 **Automatically generate signature**，等待自动生成本机调试签名。
5. 点击顶部绿色 **Run** 按钮安装并运行 `CylinderCam`，首次弹窗允许相机权限。

> 装好一次后 App 会常驻手机。后续若换到队友的 Win11 电脑，**无需再装 DevEco Studio**，只需把 DevEco Studio SDK 里的 `toolchains/hdc.exe` 及同目录 `*.dll` 拷过去即可使用。

## 2. 摆位与使用

- 手机打开 `CylinderCam`（已自动常亮不息屏），看着顶部 `Tilt` 数值调到 `±2.5°` 内（变绿）即可尽量垂直；
- 让量筒的 **5–50 mL 刻度段** 落在画面中央虚线框内（框中心即默认 27.5 mL 对焦中心）；
- 底部按钮可随时切镜头（主摄 / 超广角微距）、分辨率（默认 `12MP` 甜点档，也可切 `4MP`/`Max`）、`Macro` 微距开关与 `EV` 曝光补偿；电脑端也可以通过 `/config` 远程修改这些参数。

## 3. 本地 HTTP 接口（仅监听手机 `127.0.0.1:8445`）

电脑侧用 `perception.volume.hdc_camera` 自动执行 `hdc fport tcp:8445 tcp:8445` 后，直接访问 `http://127.0.0.1:8445`：

- `GET /status` — 返回当前镜头、分辨率列表、是否支持微距、倾角与最近耗时（JSON）
- `GET /config?camera=0&preset=auto_12mp&macro=1&ev=-0.5&focus_x=0.5&focus_y=0.5` — 远程修改相机配置
- `GET /capture` — 直接抓拍一张原生高画质 JPEG（可选参数：`refocus=1&focus_x=0.5&focus_y=0.35&ev=-0.5&quality=high|medium&macro=0|1`）
