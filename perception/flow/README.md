# 顶部相机液流落点服务

该服务读取量子一号Pro头部相机，使用颜色分割和连续帧差分检测有色液流，并缓存最近一次液流落点。`pouring.flow_alignment`在试流结束、机械臂回到参考姿态后读取缓存结果。

## 标定参数

默认模式会自动从静止画面中搜索量筒口椭圆，并要求连续多帧的位置和尺寸一致后才锁定。无法稳定检测时`/healthz`返回503，倾倒程序不会开始试流。

量筒口实际内径仍作为器具规格传入，用于把归一化图像误差换算成毫米。它不是每次场景需要人工观察填写的坐标。也可以在调试时显式覆盖自动检测结果：

- `cylinder-cx/cy`：量筒口中心像素；
- `cylinder-rx/ry`：量筒口椭圆水平和垂直半径；
- `cylinder-diameter-mm`：量筒口实际内径。

头部、升降柱、底盘或量筒位置改变后需要重新标定。当前像素到毫米转换假设量筒口局部平面可用该椭圆近似，只适合小范围微调。

## 启动

在联想电脑上使用已经安装的`x2robot` SDK远程读取机器人头部相机：

```bash
exp/.venv/bin/python -m perception.flow.server \
  --server 192.168.31.124:50051 \
  --cylinder-diameter-mm 32
```

如果服务部署在机器人本机且环境包含`quanta_sdk`，可使用`--server local`。

默认蓝色液体HSV范围为`85 50 40`到`140 255 255`。现场可用`--hsv-lower`和`--hsv-upper`调整。检测叠加图持续写入`/tmp/flow-debug.jpg`。

检查接口：

```bash
curl http://127.0.0.1:8446/healthz
curl http://127.0.0.1:8446/read
```

`/read`使用三态语义：`status=ok, flow_detected=false`表示观测有效且确认无流；
`status=ok, flow_detected=true`表示检测到液流并可判断落点；`status=unreadable`
表示相机、量筒定位或当前观测不可靠。量筒口未锁定时`/healthz`和`/reset`
均返回503，因此控制器不会开始试流。

经过离线验证的依赖组合为OpenCV 4.12.0和NumPy 2.2.6：

```bash
python -m pip install 'opencv-python==4.12.0.88' 'numpy==2.2.6'
```

定位器同时兼容`HoughLinesP`常见的`(N,1,4)`和`(N,4)`输出，并避免使用
NumPy 2.x中行为变化的二维`np.cross()`。

一次新的试流前可清空旧缓存：

```bash
curl -X POST http://127.0.0.1:8446/reset
```

## 限制

- 第一版适用于有色液体，透明液体需要背光或更专门的视觉方法；
- 机械臂、瓶子或液流遮住量筒口时结果不可靠；
- 单目图像的毫米换算是局部近似，不替代完整相机内参与手眼标定；
- 服务只负责感知，不发送任何机器人动作。
