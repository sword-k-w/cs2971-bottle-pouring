# 量筒单帧读数

适用于本项目的 50 mL 量筒。第一条真实刻线为 5 mL，分度为 1 mL，印字刻度为 10、20、30、40、50 mL。从仓库根目录运行以下命令，使用 Python 3.10 或更高版本。

```bash
python -m pip install -r perception/volume/requirements.txt
```

## 标定相机

批量实拍照片、视频和临时评测输出可以放在已被 Git 忽略的 `perception/volume/local-data/` 中。需要共享的大型数据集按仓库约定上传网盘，并在仓库记录下载位置。

选一张量筒直立、刻度面朝向镜头的清晰原图。尽量平视工作液位，留出刻度上下的成像空间。固定映射和模板备用策略要求标定与读数图像具有相同尺寸和方向；直接刻线识别使用当前图像的坐标，不受标定尺寸限制。

```bash
python -m perception.volume calibrate reference.HEIC --output calibration/calibration.json
```

在桌面窗口中，沿刻线同一侧从 5 到 50 mL 每隔 5 mL 点击一次线中心。再框出筒内中央的液面搜索区域、穿过 5～10 mL 所有小刻线的窄竖条，以及五个带数字的主刻度模板。液面区域要覆盖预期水位，上下留出能看到空气和有色液体的余量，避开印字和筒壁。窄竖条应穿过每条线的墨迹并避开数字。每个模板同时包含数字和对应长刻线。

手机的 `.HEIC` 照片可直接用于标定和读数。解码时应用照片的方向信息，保持原分辨率。固定映射请使用同一拍摄设置采集标定图和读数图。

框选时可按住左键从一个角拖到对角，也可以分别单击两个对角。黄框出现后按 Enter 或空格确认。确认前可重画，Esc 取消本次标定。完成后，配置和配套参考 PNG 保存在同一目录，移动时请一起复制。

## 读取一张照片

```bash
python -m perception.volume read sample.HEIC --method fixed --calibration calibration/calibration.json --debug-image fixed.png
python -m perception.volume read sample.HEIC --method template --calibration calibration/calibration.json --debug-image template.png
python -m perception.volume read sample.HEIC --method gpt
```

`fixed` 在参考图的刻线间插值。`template` 按以下顺序定位刻度，成功后停止尝试后续定位策略：

1. **直接识别刻线**：不使用标定或模板，全图寻找完整、连续且无歧义的 46 条刻线，从上到下赋值 50～5 mL，保留每条线的实际曲线。拍摄时须完整覆盖全部刻线，数字可以在画面外。
2. **主刻度模板**：直接识别失败后，运行原来的主刻度匹配、全图 SIFT 及蓝色模板补救。蓝色补救仍仅在常规模板报 `no_consistent_scale_marks` 或 `missing_bracketing_marks` 且配置了蓝色模板时尝试。
3. **三竖条模板**：普通和蓝色补救后仍报 `no_consistent_scale_marks`，且配置了三竖条标定时，依次尝试中央、左侧、右侧模板。已有部分刻度但不能夹住液面时，不触发该定位回退。

定位结果进入共用的液面识别与插值流程。刻度已定位但液面无法识别时直接返回 `meniscus_not_visible`，不会因此切换定位策略。`template` 命令仍需提供标定，供后两种备用策略使用。

直接刻线分支根据全部刻线共同覆盖的横向区间及量程高度生成液面搜索区，并在上下留出余量。液面读数点确定后，在它的同一横坐标上分别求出上下相邻刻线的高度，再按 1 mL 插值；不向刻线实际观测范围之外外推，也不平均整段液面弧的读数。

主刻度模板分支继续从已匹配主刻度逐条数到液面，优先在读数点所在列定位墨迹，读数点与刻线区分开时使用标定的刻线窄条。短线缺失或编号冲突时停止使用这条计数路径；无法确定相邻 1 mL 刻线时，尝试用已匹配且夹住液面的主刻度插值。公共插值始终使用上下刻度的真实 mL 差值，例如 20～30 mL 不会被当作一格 1 mL。

调试图左上角的 `Scale` 显示实际采用的定位策略：`ticks`、`major_templates`、`cylinder_strips` 或 `fixed`。完整刻线分支画出检测到的整条刻线；模板数格分支用短横标出计数路径。参与插值的两条线用亮青色标出，`Interpolation` 显示实际使用的刻度间隔。

两者都根据颜色和亮度变化追踪候选液面轮廓。能看到椭圆时，优先使用前弧中央的低点；液面接近平直时，取中央区域的中位高度。用 `--debug-image` 可查看候选轮廓（蓝色）、选中的轮廓（紫色）、最终读数点（红点）及其高度（黄线）。

当 `template` 找到多个候选液面时，会在液柱两侧的空白区域拟合上下弧。调试图用浅绿色画拟合的弧段，白点标记估计的汇合位置。两个白点之间的白线给出红点所在列的参考高度；中央前弧还需与侧面下弧接得上。只有一侧可用时仅作辅助。橙框表示侧面搜索区域。

`gpt` 使用 `gpt-6.2-sol`，接受 JPEG、PNG、WebP 和 HEIC。HEIC 在内存中转成高质量 JPEG 后发送，其他三种格式直接发送原始字节。提示词为英文。终端会单独提示输入已授权的 ChatGPT 订阅额度令牌并隐藏输入。脚本调用可用 `--token-stdin` 从调用方显式提供的标准输入读取令牌。额度、网络和超时错误会体现在返回结果中。[OpenAI 订阅额度调用说明](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

终端、调试图和评测记录中的体积保留一位小数，恰好在中点时舍入到偶数。误差统计使用舍入前的读数。命令在标准输出返回 JSON。上层控制应先检查 `status`。只有 `ok` 带数值。可见液面超出量程时返回 `below_range` 或 `above_range`，缺少液面或刻度信息返回 `unreadable`，远程请求失败返回 `api_error`。这些状态的 `volume_ml` 均为 `null`。

Python 调用可以直接传入图片文件路径或编码后的图片字节。循环读取时可以复用标定对象。

```python
from perception.volume import read_volume
from perception.volume.calibration import load_calibration

calibration = load_calibration("calibration/calibration.json")
reading = read_volume("sample.HEIC", "template", calibration=calibration)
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

### 蓝色液体的备用主刻度模板

在仓库根目录选一张蓝色液体照片，尽量让液面以下的数字清晰可见。用原标定生成一份组合标定：

```bash
D=perception/volume/local-data
python -m perception.volume calibrate-blue "$D/volume_data/IMG_3293.HEIC" \
    --calibration "$D/calibration.json" --output "$D/calibration_blue.json"
python -m perception.volume read "$D/volume_data/IMG_3294.HEIC" --method template \
    --calibration "$D/calibration_blue.json" --debug-image "$D/blue_3294.png"
```

依次标 10、20、30、40、50 mL。每个刻度先点长线中央的线心并确认，再框住完整数字和对应长线并确认。沿用原标定的筒身区域和 1 mL 规则。组合 JSON 通过相对路径引用原标定的参考 PNG 和蓝色原图，移动时要保持这两个引用有效。Python 接口和批量评测同样通过 `calibration` 使用组合标定。

常规模板报 `no_consistent_scale_marks` 或 `missing_bracketing_marks` 时，程序检查蓝色液柱，在其所在列匹配主刻度。已有液面时保留原读数点，用已有刻度约束补匹配；没有起点时要求至少两个主刻度的位置和比例一致。新刻度可作为 1 mL 数线起点，短线不足时再检查主刻度能否夹住液面。调试图左上角的 `Blue templates` 列出本次补入的刻度。

### 单独检查直接刻线识别

独立脚本 `detect_ticks.py` 与主读数流程复用同一个 `detect_ticks()`，不依赖任何标定。可单独输出整条刻线及 50～5 mL 编号，检查刻线检测效果：

```bash
python -m perception.volume.detect_ticks sample.HEIC --debug-image ticks.png > ticks.json
```

完整识别并通过校验时退出码为 0；刻线不足、数量异常或有歧义时退出码为 2，仍保存已检测刻线的诊断 PNG，但不强行赋予 mL 编号。该脚本只检查刻线，不识别液面。

### 保留的三竖条模板回退

该模块独立保留为最后一种定位策略。直接刻线识别失败，且普通主刻度匹配（含全图 SIFT）及已配置的蓝色补救结束后仍返回 `no_consistent_scale_marks` 时，若已添加三竖条标定，`template` 启动此回退。拍摄时须完整覆盖 5～50 mL 共 46 条刻线，上下留出约一格余量，数字可以在画面外。

选择同一量筒的清晰正面照片，用 `calibrate-cylinder` 在原标定或蓝色组合标定上追加模板。

```bash
python -m perception.volume calibrate-cylinder cylinder.png \
    --calibration calibration/calibration_blue.json --output calibration/combined.json
python -m perception.volume read sample.HEIC --method template \
    --calibration calibration/combined.json --debug-image result.png
```

由操作者依次框选四个区域。

1. **中央竖条**的中线穿过全部 46 条刻线，覆盖整个量程，上下各留约一格空白。中央竖条宽度至少 7 像素，参考照片每 1 mL 至少 4 像素。每条竖条的宽度至少为平均刻线间距的一半，以保留缩小搜索后的横向结构。
2. **左侧竖条**覆盖整个量程，保留刻线左侧形状并避开数字、筒壁和强反光。
3. **右侧竖条**同样覆盖整个量程，保留刻线右侧形状。左右竖条可以与中央竖条重叠，也可以只包含长刻线伸出的部分。
4. **液面搜索区**框在筒内中央，覆盖量程并留出上下余量。

工具提取框内的墨线结构，识别中央列的 46 条线，并展示三个模板及 50～5 mL 编号。操作者可滚轮放大检查，确认每条真实刻线恰好对应一个编号后按 Enter 保存。发现错误时按 Esc 取消后重新框选。标定过程通过框选和最后确认完成。

新标定采用 `cylinder.version = 2`，三条模板以 PNG 数据嵌入组合 JSON，同时保存参考坐标、编号和液面区域。该回退读取保存好的模板。普通和蓝色方法仍使用组合 JSON 引用的原参考照片，部署时将这些文件一起复制。旧的 `strip/landmarks` 量筒标定可继续加载普通和蓝色配置，启用新回退需重新执行 `calibrate-cylinder`。

运行顺序为中央、左侧、右侧。每条竖条在全图进行多比例匹配，并尝试小幅横向缩放和倾斜。匹配得到候选位置后，程序映射到中央刻线区，在目标图中实际检测并连续计数，核对完整 46 条、间距和标定中可辨认的长短排列。只有验证通过才结束定位并停止后续模板尝试。

定位成功后，换算液面搜索区，进入共用液面识别与插值流程，使用该模块实测并编号的相邻两条 1 mL 刻线。此时液面识别失败会返回 `meniscus_not_visible`。三个模板均未通过定位验证时，保留原来的不可读结果。

调试图左上角的 `Cylinder strip: center`、`left` 或 `right` 表示成功使用的竖条。图中标出实际计数的刻线位置，参与插值的两条线用亮青色表示。
