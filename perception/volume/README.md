# 量筒单帧读数

适用于本项目的 50 mL 量筒。第一条真实刻线为 5 mL，分度为 1 mL，印字刻度为 10、20、30、40、50 mL。从仓库根目录运行以下命令，使用 Python 3.10 或更高版本。

```bash
python -m pip install -r perception/volume/requirements.txt
```

## 标定腕部相机

批量实拍照片、视频和临时评测输出可以放在已被 Git 忽略的 `perception/volume/local-data/` 中。需要共享的大型数据集按仓库约定上传网盘，并在仓库记录下载位置。

选一张量筒直立、刻度面朝向镜头的清晰原图。尽量平视工作液位，留出刻度上下的成像空间。标定和读数使用相同尺寸和方向的图像。

```bash
python -m perception.volume calibrate reference.jpg --output calibration/calibration.json
```

在桌面窗口中，沿刻线同一侧从 5 到 50 mL 每隔 5 mL 点击一次线中心。再框出筒内中央的液面搜索区域、穿过 5～10 mL 所有小刻线的窄竖条，以及五个带数字的主刻度模板。液面区域要覆盖预期水位，上下留出能看到空气和有色液体的余量，避开印字和筒壁。窄竖条应穿过每条线的墨迹并避开数字。每个模板同时包含数字和对应长刻线。

每次选择后按 Enter 或空格确认，Esc 取消。完成后，配置和配套参考 PNG 保存在同一目录，移动时请一起复制。

## 读取一张照片

```bash
python -m perception.volume read sample.jpg --method fixed --calibration calibration/calibration.json --debug-image fixed.png
python -m perception.volume read sample.jpg --method template --calibration calibration/calibration.json --debug-image template.png
python -m perception.volume read sample.jpg --method gpt
```

`fixed` 在参考图的刻线间插值。`template` 在当前图中匹配刻线，低液位时通过 10 mL 以下五个分格定位 5 mL。两者都在染色水与空气的交界附近寻找凹液面中央的最低处。`--debug-image` 用来复核所选液面和刻线，可以省略。

`gpt` 向 `gpt-6.2-sol` 发送你提供的 JPEG、PNG 或 WebP 文件原始字节。提示词为英文。终端会单独提示输入已授权的 ChatGPT 订阅额度令牌并隐藏输入。脚本调用可用 `--token-stdin` 从调用方显式提供的标准输入读取令牌。额度、网络和超时错误会体现在返回结果中。[OpenAI 订阅额度调用说明](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

命令在标准输出返回 JSON。上层控制应先检查 `status`。只有 `ok` 带数值。可见液面超出量程时返回 `below_range` 或 `above_range`，缺少液面或刻度信息返回 `unreadable`，远程请求失败返回 `api_error`。这些状态的 `volume_ml` 均为 `null`。

Python 调用可以直接传入图片文件路径或编码后的图片字节。循环读取时可以复用标定对象。

```python
from perception.volume import read_volume
from perception.volume.calibration import load_calibration

calibration = load_calibration("calibration/calibration.json")
reading = read_volume("sample.jpg", "template", calibration=calibration)
if reading.status == "ok":
    print(reading.volume_ml)
```

GPT 调用使用 `read_volume(photo, "gpt", client=client)`，其中 `client` 为调用方已经授权的 OpenAI 客户端。

## 批量比较

准备 CSV，`image` 为相对于 CSV 所在目录的图片路径，`reference_ml` 使用现场平视的人工读数。无法给出精确体积的对照图也可以填 `below_range`、`above_range` 或 `unreadable`。可选的 `color` 和 `pose` 用于分组，例如让腕臂回位前后各拍一张同水量的照片。

```csv
image,reference_ml,color,pose
photos/blue_fixed.jpg,23.5,blue,fixed
photos/blue_return.jpg,23.5,blue,returned
```

```bash
python -m perception.volume evaluate samples.csv --calibration calibration/calibration.json > local-report.json
python -m perception.volume evaluate samples.csv --calibration calibration/calibration.json --methods fixed template gpt > comparison.json
```

报告包含逐图结果、各方法总计和按颜色及机位分组的指标。可读率的分母是量程内的参考样本数。绝对误差和最大低估量只统计成功读出的量程内样本，两者结合可读率一起看。报告还记录平均耗时和各种返回状态的次数。

从仓库根目录运行 `python -m unittest discover -s perception/volume/tests -v` 可执行回归测试。测试用合成照片检查回位偏移、5 mL 刻线遮挡和量程边界，用模拟响应检查 GPT 请求的原图字节和流式完成状态。
