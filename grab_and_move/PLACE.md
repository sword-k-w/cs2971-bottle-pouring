# 放回原瓶位

[放瓶入口](test/live_place.py) 单独接管 8088 控制台，每次放一瓶。起点是持瓶执行 `live_trip return` 并完成移动结束动作后的状态。底盘停在托盘 1 前，升降柱 40 cm，双臂回零，左爪持瓶，右爪空载。程序不驾驶底盘、不改变升降高度。放回右侧瓶子时，左臂交接撤离后先闭合空爪并回零。所有瓶位都在放瓶臂撤离、复核瓶子放稳后，闭合放瓶侧空爪，再调用控制台同侧单臂关节回零服务。

## 从去程记录启动

从仓库根目录执行。将 `LOG` 换成**当前这瓶**的 `live_trip outbound` 日志，勿选 `return` 或 `carry` 日志。程序读取唯一成功的 `pick` 步骤，要求颜色与去程目标一致。后续行驶中断的记录仍可提供原瓶位，此时会提示核对。指定了服务器时还会比对主机名。

```bash
LOG=grab_and_move/test/runs/trip/outbound_YYYYMMDD_HHMMSS_ffffff.json
.venv/bin/python -B -m grab_and_move.test.live_place --outbound-log "$LOG"
```

无执行参数时仅在本地校验标定并打印步骤。若用独立的 `live_pick` 抓瓶，可将 `--outbound-log "$LOG"` 换成抓取结果中记录的颜色和瓶位，例如 `--color green --position left_near`。颜色和瓶位没有固定对应关系。也可以用 `--calibration-dir` 指定抓取时使用的标定目录。

只读检查时将 `HOST` 换成机器人地址。程序读取四图及控制台状态，核对停稳、升降高度（±5 mm）、双臂回零（各关节 ±3°）、左爪持瓶反馈和右爪空载开度（距全开或闭合限位 0.04 rad 内）。不接管、不调用模型。现场仍需核对停靠位置、瓶色、夹持、原位空闲和整段净空。

```bash
.venv/bin/python -B -m grab_and_move.test.live_place --outbound-log "$LOG" --server HOST:8088 --check
```

实际执行前释放网页控制权，确保关节模式、标定与现场一致且有人值守急停。沿用[抓瓶环境](PICK.md)的 `OPENAI_API_KEY` 和 `OPENAI_MODEL`，也可用 `--model` 指定模型。执行会向模型发送四图和状态并产生费用。当前仅经过离线模拟，未在真机上验证。

```bash
.venv/bin/python -B -m grab_and_move.test.live_place --outbound-log "$LOG" --server HOST:8088 --execute
```

- 默认 `--confirmation-mode human`，按提示核实起始状态、每次运动、开闭爪、夹稳、松爪条件和最终结果。普通移动按规划器的 `is_final_step` 判断，可附加 `--completion-mode human` 逐步输入 `done` 或 `next`。
- `--confirmation-mode automatic` 额外调用同一模型核验视觉检查点。只有帧号、检查点匹配且明确通过才继续。无法核实的组件报错会中止。现场仍须有人值守。
- `--confirmation-mode free` 仅用于 `--execute`，不能搭配 `--completion-mode human`。程序跳过人工和常规 GPT 确认，包括常驻误报、交接、抓空重试和左臂松爪。**右臂落盘后仍会额外调用 GPT 判断瓶底接触，最多 4 次。** 保留运动规划、本地设备健康、夹持反馈、运动限幅和回零到位检查。现场须有人值守急停。

```bash
.venv/bin/python -B -m grab_and_move.test.live_place --outbound-log "$LOG" --server HOST:8088 --execute --confirmation-mode free
```

和抓瓶共用末端任务停稳检查。进度达到 100% 后，任务释放、末端反馈刷新和关节停稳共用 3 秒等待时间。双臂任一关节速度绝对值达到或超过 0.05 rad/s 时，每隔 0.1 秒复查。采图时发现超限会丢弃该组四图，停稳后重新采集。等待期间不重发运动指令、不调用 GPT，超时则中止。

控制台在规划阶段以 0% 进度报告“路径不可达”、“触及关节限位”或“逆解在奇异点附近不连续”，且明确注明“未下发运动”时，程序复核停稳、位姿和夹持状态，重新取图，将失败目标和原因交给 GPT 重新规划同一步。若已观察到运动进度或指令下发，则中止。

观测过期、模型报告阻挡、夹持丢失或执行状态不明时中止。中止后不会自动松爪或重发动作。若中途停止，请现场检查，不能把中间姿态直接当作放瓶起点。

## 抓放参考对应关系

[放瓶规划](place_gpt.py) 复用[抓瓶标定](calibration/README.md)，每步只发送相关末端参考。左右以机器人面向托盘的视角判断。近排靠近机器人，远排需越过前排。示范用于引导 GPT 根据新四图和实测姿态规划，不直接回放。

| 放瓶阶段 | 左近、左远 | 右近、右远 |
| --- | --- | --- |
| 1 | 水平持瓶至暂放点上方，参考 `left_table_lift_reference` | 左爪移到交接点，参考 `receive_closed_reference.left` |
| 2 | 下降 10 cm 落桌，参考 `left_table_regrasp_closed_reference` | 右臂移到准备位置，参考 `retreat_reference` |
| 3–4 | 确认桌面支撑及距盘左缘至少 7 cm，松爪并从 `left_table_regrasp_reference` 水平撤离 | 右爪张开并斜向接近，参考 `place_receive_pregrasp_reference.right` |
| 5–7 | 参考 `left_table_place_reference` 斜向重抓、闭爪，竖直抬升 10 cm | 右爪闭合接稳，左爪松开并从 `receive_pregrasp_reference.left` 水平撤离 |
| 8 | 到原瓶位上方，参考该瓶位斜抓位姿向上平移 10 cm | 确认右爪独立夹稳，原地闭合空载左爪 |
| 9 | 下降 10 cm 落盘 | 调用控制台 `joint_home("left")`，等待左臂六关节回零 |
| 10 | 确认支撑，松开左爪 | 右臂移至原瓶位上方，默认参考 `tray_lift_reference`，右远夹住瓶口时使用下述瓶口参考 |
| 11 | 左爪斜向上撤离 | 下降 15 cm 落盘 |
| 12–13 | 闭合空载左爪，再调用 `joint_home("left")` | 确认支撑，松开右爪，瓶口夹持时参考实测终点向上撤离，斜抓时斜向上撤离 |
| 14–15 | 已完成 | 闭合空载右爪，再调用 `joint_home("right")` |

每次收臂都先确认对应空爪连续三次稳定到达闭限位附近，再在同一控制会话内发送一次单臂关节回零请求。控制台任务成功、手臂停稳且完成后的新反馈显示各关节偏差不超过 3°，才算回零完成。右侧第 8、9 步还会监测右爪夹持，左臂回零完成后才重新取图规划右臂运瓶。最终收臂期间持续监测双爪空载和已闭合的空爪开度。

左近当前用 `tray_pregrasp_reference` 兼作闭爪参考，左远用 `tray_grasp_reference` 兼作张爪参考。右侧默认用各自的 `tray_grasp_reference` 落盘、`tray_pregrasp_reference` 撤离。右近通过 `handoff_from` 共用右远的交接示范。普通斜抓的 `transfer_reference` 仅描述运瓶出发状态，没有对应的独立移动。

**右远瓶口夹持**仅在第 10 步开始前选择一次。左臂回零后，读取右爪独立持瓶时的开度。开度在 **0.20～0.38 rad（含两端）** 时使用瓶口参考，范围由 [right_far.json](calibration/right_far.json) 中的 `place_mouth_reference.opening_range_rad` 指定。`opening_rad` 保留实测值。旧标定未指定范围时，沿用其 `opening_tolerance_rad`。

选用瓶口参考时，第 10 步用实测下放前位姿 `place_mouth_above_reference` 作为终点示范，第 11 步用 `place_mouth_reference` 作为落盘参考，第 13 步以落盘参考为起点示范，张爪后的实测位姿 `place_mouth_retreat_reference` 为撤离终点示范，末端比落盘时高约 10.21 cm。撤离时的张爪开度只作记录。旧标定缺少撤离终点时仍仅提供起点示范。下放前与落盘时的末端 Z 相差约 14.62 cm。仅当旧标定有瓶口落盘参考但缺少下放前参考时，才沿 Z 轴上移 15 cm 推算。重新规划或松爪后不再按开度切换。超出范围或缺少瓶口落盘参考时，沿用斜抓示范。开度只用于选择示范，无法单独确认夹持位置或稳定性。

每个移动子任务最多规划 12 轮。每轮末端与指垫中心位移各限 15 cm，整体转角限 20°。下发前检查竖直下降目标及累计行程，左侧回盘还检查末端和指垫中心的标定高度下限。

**托盘落瓶**（左侧第 9 步、右侧第 11 步）末步执行成功、停稳并取得新观测后，结束常规下降。中间步若已进入名义行程最后 2 mm，也结束常规下降。在 `human` 和 `automatic` 模式下，须确认瓶身在原位直立、瓶底受盘底支撑且未卡在盘沿或邻瓶上，才允许松爪。无法确认时保持夹持并中止。`free` 模式下左臂跳过这项确认，右臂按下述规则处理。

**右近、右远的 free 落盘检查**在第 11 步常规下降结束和每次补降停稳后进行。用本轮新采集的头部 RGB、左右腕 RGB 和头部深度图判断瓶底接触，同时计算 `right_zero` 系的实测末端 Z 减去本轮已执行目标的 Z。

- GPT 确认接触时松爪。GPT 判断悬空但实测末端高于本轮目标超过 10 mm 时，**也会松爪**。高度差不能证明瓶底受支撑，仍可能发生瓶子掉落或倾倒。
- GPT 明确判断悬空且上述高差不超过 10 mm 时，从当前实测末端位姿保持 XY 和姿态，沿 Z 轴下降 10 mm，再取四图判断。补降独立于常规 15 cm 行程，最多 3 次。恰好 10 mm 或负高差不触发高差松爪。
- 第 3 次补降后仍不满足松爪条件，或模型无法判断、帧号错误、观测失效、运动或夹持异常时，中止且不自动松爪。

**桌面暂放**（左侧第 2 步）名义下降行程为 10 cm。末步停稳后不设最小下降量，也不会为凑足行程补降。仍检查实测指垫中心横移不超过 10 mm、整体转角不超过 3°，以及累计下降是否越界。`human` 和 `automatic` 模式须确认瓶身直立、瓶底受桌面支撑且瓶身距盘左缘至少 7 cm 才松爪。`free` 模式跳过这项确认。程序没有直接测力验收，末步结束本身不能证明瓶底已经落桌。

## 右爪交接抓空

右近、右远第 4 步优先使用 `right_far.json` 的 `place_receive_pregrasp_reference`。这组示范记录左爪持瓶、右爪张开且即将闭合时的双臂位姿。旧标定缺少该组时沿用 `receive_closed_reference`。第 1 步左爪到达交接点的参考保持不变。

仅第 5 步允许抓空重试。右爪连续三次新开度读数距闭限位不超过 0.04 rad，且相邻变化不超过 0.01 rad 时判为抓空。程序重新取图，在 `handoff_retry` 确认左爪仍独立夹稳、右爪空载且可以张开。右爪重新张开后再取四图，由 GPT 结合历次失败时的双臂位姿、闭合开度修正右臂接近位置。

首次抓空后最多再调用两次 GPT 运动规划，中间步和未下发后的重新规划也计入。独立视觉确认不消耗运动规划次数。总共最多闭合右爪三次。预算耗尽、左爪失去夹持、右爪状态不明、遥测超时或确认未通过均中止，不松开左爪。左侧桌面换抓不使用这一逻辑。

## Python 接口与离线测试

`place_bottle(devices, held, console=console, planner=planner)` 接受抓取返回的 `HeldBottle` 或跨会话的 `PlaceTarget(color, position)`。使用当前会话的 [PlaceConsole](place.py) 和 `GPTPlacePlanner(client, model)`。现场入口 `run_place` 管理控制权，调用方不要同时接管控制台。成功返回 `None`，失败抛出异常。

```bash
.venv/bin/python -B -m unittest grab_and_move.test.test_live_place
```
