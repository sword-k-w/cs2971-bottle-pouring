"""Bind the serial SDK pour to the immediately preceding visual approach."""

import json
import os
from math import degrees

import numpy as np
from openai import OpenAI

from controller.adapters.volume import HttpVolumeReader
from controller.validation import validate_hold
from grab_and_move.pivot import ArmModel, Bottle, check, preview_j6, vector
from grab_and_move.pivot_control import ApproachResult, refine_spill
from grab_and_move.pivot_gpt import PivotPlanner, Reference, reference_directory
from grab_and_move.test.live_pivot import DEFAULT_CAL, calibration, measured_arm, monitored
from grab_and_move.test.live_pick import DEFAULT_CALIBRATION_DIR
from grab_and_move.test.pick_console import REQUIRED, PickHTTP, site_warnings

from .robot import normalize_server, pour_direction
from .spill import SpillMonitor


def serial_spill(args) -> SpillMonitor:
    side = args.arm
    direction = pour_direction(side, 5, None)
    check(args.onset_mode == "volume" and args.joint_index == 5 and args.volume_url
          and args.direction in (None, direction), "倒偏复核需要手机读数和同侧向内 J6 倾倒")
    model = os.environ["OPENAI_MODEL"]
    check(model.strip() and os.environ.get("OPENAI_API_KEY"), "缺少倒偏复核模型配置")
    phone = HttpVolumeReader(args.volume_url)
    http = PickHTTP(normalize_server(args.server).split(":")[0] + ":8088")
    cal = calibration(DEFAULT_CAL)
    ref = Reference.load(reference_directory(DEFAULT_CALIBRATION_DIR, side), cal).for_arm(side)
    data = json.loads(args.spill_approach.read_text(encoding="utf-8"))
    check((data["host"], data["side"], data["calibration"]) == (http.host, side, cal["id"]),
          "串行粗调交接与机器人、持瓶侧或标定不符")
    arm = ArmModel(vector(cal["neutral_origin_m"][side]), vector(cal["tcp_offset_m"][side]),
                   cal["lift_m"], tuple(vector(data["head"], 2).tolist()), side)
    joints = tuple(vector(data["joints_deg"], 6).tolist())
    rim = vector(data["rim_m"])
    bottle = Bottle(**data["bottle"])
    pose = arm.fk(np.deg2rad(joints))
    preview = preview_j6(arm, bottle, joints, rim)
    result = ApproachResult(pose, bottle.angle(pose), 0, preview, tuple(rim.tolist()), joints, bottle)
    result = result.with_j6_sweep(arm, args.max_angle)

    def guard(executor, pulse):
        # Also cover tracking corrections, whose requested peak can exceed the nominal profile.
        reference = tuple(map(degrees, executor.pourer.upright))
        check(max(abs(a-b) for a, b in zip(reference, result.joints_deg, strict=True)) <= .5,
              "SDK 关节参考位与视觉交接不一致")
        available = direction * (result.sweep.end_j6_deg - reference[5])
        check(pulse.command_deg <= available + 1e-9, f"超出本轮 J6 净空范围 {available:.2f}°")

    def adjust(executor, spill):
        nonlocal result
        status = http.ready(required=REQUIRED)
        warnings = site_warnings(status)
        check(warnings <= set(data["warnings"]), "微调前出现新的组件告警")
        # Only the visual driver commands the arm while it owns the console. SDK reads are feedback.
        with OpenAI(timeout=40., max_retries=0) as client, monitored(
                http, cal, executor.pourer.arm, None, warnings=warnings, side=side) as driver:
            validate_hold(executor.get_state())
            current = measured_arm(driver, cal, side)
            planner = PivotPlanner(client, model, ref, cal)
            fresh = refine_spill(driver, planner, current, result, spill).with_j6_sweep(current, args.max_angle)
        updated = executor.update_upright_reference(expected_deg=fresh.joints_deg)
        check(updated.success, updated.error or "微调后 SDK 关节复核失败")
        result = fresh

    monitor = SpillMonitor.phone(phone.capture, model, adjust, print, lambda executor: result)
    monitor.guard = guard
    return monitor
