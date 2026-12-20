"""X1 onsite host. Reading observations never acquires the control lease."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import yaml

from grasp.real_grasp_controller import X1RealGraspController
from grasp.x1_real_kinematics import CALIB_DIR
from navigation import navigation as nav
from planners.base import vector
from safety.wrist_geometry import wrist_model
from tasks.session import Supervised, new_run, save, serve
from .console_lease import ConsoleLease
from .supervisor import (StationaryPause, StationaryReference, Supervisor, check_status,
                         require_success, stamp_ns, stationary)


def device(address):
    host, _, port = address.partition(":")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host) or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError("Expected the current SDK host:port")
    return host


ONSITE_CHECKS = ("workspace_checked", "empty_grippers", "independent_stop_verified", "operator_present",
                 "calibration_verified", "no_contact", "exclusive_control_checked")


def site_config(path, server):
    site = yaml.safe_load(path.read_text())
    if isinstance(site, dict) and "auto_site_run" in site:
        raise ValueError("Auto-site records cannot be reused. Start a new --auto-site survey")
    return validate_site(site, server)


def validate_site(site, server):
    if not isinstance(site, dict) or site.get("server") != server:
        raise ValueError("Site measurements must match --live host:port")
    for key in ONSITE_CHECKS:
        if site.get(key) is not True:
            raise ValueError(f"Unconfirmed onsite condition: {key}")
    for field in ("table_z_m", "support_z_m", "max_age_s", "margin_m"):
        if vector([site.get(field)], 1)[0] <= 0:
            raise ValueError(f"Invalid {field}")
    if "braking_margin_m" in site and vector([site["braking_margin_m"]], 1)[0] <= 0:
        raise ValueError("Invalid braking_margin_m")
    mask, = vector([site.get("self_mask_m", .008)], 1)
    if not 0 <= mask <= .035:
        raise ValueError("Check measured self mask against the original 35 mm bound")
    StationaryReference(site)  # Validate measured noise bounds before any SDK access.
    wrist_model(site)
    for fixture in site.get("fixtures_odom_xyr_top_m", []):
        if min(vector(fixture, 4)[2:]) <= 0:
            raise ValueError("Invalid station fixture radius or height")
    if not str(site.get("margin_basis") or "").strip():
        raise ValueError("Missing measured clearance budget")
    bounds = np.array(vector(site["verified_bounds_m"], 6)).reshape(2, 3)
    if np.any(bounds[0] >= bounds[1]):
        raise ValueError("Invalid verified workspace")
    if not isinstance(site.get("views_rad"), list) or not site["views_rad"]:
        raise ValueError("Provide the survey views")
    for view in site["views_rad"]:
        vector(view, 2)
    return site


@contextmanager
def exclusive(out, host):
    lock = out.parent / f".x1-{host}.lock"
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
        conflicts = []
        for line in rows.splitlines():
            pid, _, cmd = line.strip().partition(" ")
            # Ignore parent shells/editors whose arguments merely quote the CLI.
            executable = cmd.strip().split(maxsplit=1)
            if not executable or not re.search(r"(?i)(?:^|/)python(?:[0-9.]+)?$", executable[0]):
                continue
            if pid != str(os.getpid()) and re.search(
                    r"(?:^|[ /])(?:teleop[./]arm_console|grasp[./](?:real_grasp_controller|gemini_real_grasp)|"
                    r"diagnostics[./]smoke_test|live\.py|tasks[./]run(?:\.py)? .*?--live)(?:\.py)?(?: |$)", cmd):
                conflicts.append(pid)
        if conflicts:
            raise RuntimeError(f"Possible active control processes: {conflicts}")
        yield


def preflight(c, out, lease, *, reference=None, record=None):
    status = stationary(c.check_health(), c, allow_idle=True, reference=reference, record=record)
    warnings = check_status(status)
    obs = c.capture_step_observation("preflight", output_root=out)
    summary = dict(status=status, body=obs["body"], pose=nav.odom(c).tolist(),
                   diagnostic_warnings=sorted(warnings), observation=obs["step_dir"])
    save(out/"preflight.json", summary)
    lease.available()
    return summary


def region_change(reference, current, region):
    """Largest local mean intensity change in the visible tray region, in 8-bit levels."""
    import cv2
    x, y, right, bottom = vector(region, 4)
    if (reference is None or current is None or reference.shape != current.shape
            or any(type(v) is not int for v in region)
            or not (0 <= x < right <= current.shape[1] and 0 <= y < bottom <= current.shape[0])
            or min(right-x, bottom-y) < 16):
        raise ValueError("Unusable tray survey or preflight image")

    def patch(image):
        gray = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(float)

    return float(cv2.boxFilter(abs(patch(reference)-patch(current)), -1, (16,16)).max())


def check_start_scene(site, pre, calibration, *, mobile_session=False):
    """Optional same-setup check before acquiring a lease, never a motion target."""
    if "start_check" not in site:
        return
    import cv2
    from perception.target_selector import localize
    from .supervisor import STATIONARY_XY_TOLERANCE_M, STATIONARY_YAW_RAD
    ref = site["start_check"]
    expected = vector(ref["odom"], 3)
    current = vector(pre["pose"], 3)
    if (np.linalg.norm(np.subtract(current[:2], expected[:2])) > STATIONARY_XY_TOLERANCE_M
            or abs(nav.angle(current[2]-expected[2])) > STATIONARY_YAW_RAD):
        raise ValueError("Odometry changed since survey; remeasure before control")
    folder = Path(pre["observation"])
    rgb = cv2.imread(str(folder/"head_rgb.jpg"))
    depth = cv2.imread(str(folder/"head_depth.png"), -1)
    if rgb is None or depth is None or not ref["bottle_xy_m"]:
        raise ValueError("Incomplete start scene")
    # Mobile auto-site remeasures the actual rims and bottles in Survey.finish.
    # A four-frame brightness maximum is not a physical displacement limit.
    if "tray_reference" in ref and not mobile_session:
        before = cv2.imread(str(ref["tray_reference"]))
        change = region_change(before, rgb, ref["tray_region_xyxy"])
        limit, = vector([ref["tray_change_limit"]], 1)
        if not 0 <= limit < 255 or change > limit:
            raise ValueError(f"Destination image changed since survey ({change:.2f}); recheck before control")
    for color, xy in ref["bottle_xy_m"].items():
        expected_xy = vector(xy, 2)
        # Match exactly one fit at each surveyed slot. This check never supplies a
        # target to the planner, which still needs unambiguous live localization.
        def at_slot(fit):
            return np.linalg.norm(np.subtract(fit["center_xy_m"], expected_xy)) <= site["transfer"]["position_tol_m"]
        localize(rgb, depth, pre["body"], site["support_z_m"], color, calibration=calibration, accept=at_slot,
                 partial_neighbor="auto_site_run" in site and color in ref.get("partial_neighbors", []))


def monitor_pause(guard, *, leased=True):
    """Read-only until local takeover. Do not consume commands or clear the latch."""
    print(f"PAUSED: {guard.pause_reason}. Check the robot locally. "
          "Only after supervised takeover, interrupt with Ctrl+C to end monitoring. "
          "No automatic resume.", file=sys.stderr, flush=True)
    previous_error = None
    while True:
        try:
            if leased:
                status = guard.health(allow_idle=not guard.velocity_enabled)
            else:
                status = guard.c.check_health(allow_idle=True)
                check_status(status)
            body = guard.read_body()
            msg = guard.c.robot.chassis.get_odometry(timeout=.5)
            guard.record("paused_feedback", stamp_ns=stamp_ns(msg), pose=nav.odom_pose(msg).tolist(),
                         motion=status.get("motion"), body=body, payload=bool(guard.payload))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if error != previous_error:
                print("PAUSED, check immediately:", error, file=sys.stderr, flush=True)
                guard.record("paused_feedback_error", error=error)
            previous_error = error
        else:
            if previous_error:
                print("Feedback restored. Motion remains disabled.", file=sys.stderr, flush=True)
            previous_error = None
        time.sleep(.5)


@contextmanager
def monitor_before_release(guard):
    try:
        yield
    finally:
        if guard.pause_reason:
            monitor_pause(guard)


def launch(args, base, prompt, *, run_session=None):
    from x2robot.sdk import ChassisControlMode, ChassisControlModeParam
    host = device(args.live)
    if not 0 < args.console_port < 65536:
        raise ValueError("Invalid console port")
    auto = getattr(args, "auto_site", False)
    fixed = getattr(args, "regrasp_hold", False)
    if auto and (args.site or base["target"] != "green" or
                 (args.execute and not (run_session and args.gpt and (fixed or args.empty_tray_hold)))):
        raise ValueError("Invalid auto-site mode")
    if args.execute and not (args.site or auto):
        raise ValueError("Execution requires a current --site file")
    site = site_config(args.site, args.live) if args.execute and not auto else None
    out = new_run(base["target"])
    print(json.dumps(dict(event="live_directory", directory=str(out), execute=args.execute)), flush=True)

    def record(event, **fields):
        with (out/"hardware.jsonl").open("a") as log:
            log.write(json.dumps(dict(time=time.time(), event=event, **fields), allow_nan=False)+"\n")

    with exclusive(out, host):
        controller = X1RealGraspController(args.live, out, calibration=args.calibration or CALIB_DIR)
        lease = ConsoleLease(host, args.console_port, record)
        guard = None
        try:
            from .auto_site import Survey, SurveyExpired
            for attempt in range(2):
                guard = None
                try:
                    if auto:
                        survey = Survey(controller, lease, out, record)
                        site = survey.prepare(args.execute, regrasp_hold=fixed, rear_tray=getattr(args, "rear_tray", False),
                                              return_after_hold=getattr(args, "return_after_hold", False))
                        if not args.execute:
                            print(json.dumps(dict(event="survey_only", draft=str(out/"site.draft.yaml"))), flush=True)
                            return 0
                    if args.execute:
                        guard = Supervisor(controller, lease, site, record)
                        guard.fixed_base = fixed
                        if auto:
                            guard.reference = survey.reference
                    pre = preflight(controller, out, lease, reference=guard.reference if guard else None, record=record)
                    if args.execute:
                        check_before_control(controller, out, site, pre, args)
                    if auto:
                        survey.finish(site, pre)
                        guard.uptime = survey.uptime
                        lease.before_acquire = survey.fresh
                    break
                except SurveyExpired:
                    # Still inside the exclusive lock, before any lease or SDK write.
                    # Never repeat a refusal, an unanswered prompt or a safety fault.
                    if attempt or not auto or not args.execute or fixed or guard is None:
                        raise
                    previous = out
                    renewed = new_run(base["target"])
                    record("survey_expired", replacement=renewed.name)
                    out = controller.run_dir = renewed
                    record("survey_restarted", previous=previous.name)
                    print("复检时测量已过期，尚未取得控制权。重新测量一次，请核对新图并使用新 START 码。", flush=True)
                    print(json.dumps(dict(event="live_directory", directory=str(out), execute=True)), flush=True)
        except StationaryPause as exc:
            if auto and args.execute and guard is None:
                guard = survey  # Read-only monitor before site geometry exists.
            if guard:
                guard.pause_reason = str(exc)
                record("stationary_paused", reason=str(exc), preflight=True)
                monitor_pause(guard, leased=False)
            elif auto:
                record("survey_aborted", reason=str(exc), error=type(exc).__name__)
            raise
        except BaseException as exc:
            if auto:
                record("survey_aborted", reason=str(exc), error=type(exc).__name__)
            raise
        if not args.execute:
            if getattr(args, "wrist_audit", None):
                from diagnostics.wrist_motion import audit
                report = audit(args.wrist_audit, [out/"preflight"], controller.mapper)
                save(out/"wrist-audit.json", report)
                print(json.dumps(dict(event="wrist_audit", report=str(out/"wrist-audit.json"))), flush=True)
            print(json.dumps(dict(event="preflight_only", report=str(out/"preflight.json"))), flush=True)
            return 0
        save(out/"site.json", site)
        with lease, monitor_before_release(guard):
            guard.warnings = set(pre["diagnostic_warnings"])
            guard.require_stationary(guard.health(allow_idle=True), allow_idle=True)
            if auto:
                survey.fresh()
            controller.enable_joint_sdk()
            # Legacy left-arm-only reference must not constrain a new dual-arm session.
            controller.q_right_hold = None
            guard.read()
            lease.check()
            require_success(controller.robot.chassis.set_control_mode(
                ChassisControlModeParam(mode=ChassisControlMode.VELOCITY), timeout=1))
            guard.velocity_enabled = True
            try:
                guard.stop()
                backend = Supervised(controller, guard, base, bbox=args.bbox)
                if run_session is not None:
                    return run_session(backend, out, prompt)
                return serve(backend, out, prompt, sys.stdin, sys.stdout)
            finally:
                guard.stop()


def check_before_control(controller, out, site, pre, args):
    if pre["status"]["execution"].get("control_owner") is not None:
        raise RuntimeError("Existing control owner. Do not acquire an unknown session.")
    if ((getattr(args, "empty_tray_hold", False) or getattr(args, "regrasp_hold", False))
            and not site.get("start_check", {}).get("tray_reference")):
        raise ValueError("Tray execution needs the current tray reference image")
    mobile = (getattr(args, "auto_site", False) and getattr(args, "empty_tray_hold", False)
              and not getattr(args, "regrasp_hold", False) and "auto_site_run" in site)
    check_start_scene(site, pre, args.calibration or CALIB_DIR, mobile_session=mobile)
    if getattr(args, "regrasp_hold", False):
        from .transfer import aligned
        aligned(site["transfer"], pre["pose"], "source")
        if not abs(pre["body"]["lift_m"]-.40) <= .005:
            raise ValueError("Stationary regrasp requires initial lift at 0.40 m")
    if "right_strip_m" in site.get("start_check", {}):
        width, depth = vector(site["start_check"]["right_strip_m"], 2)
        laser = nav.lidar(controller)
        np.save(out/"start-lidar.npy", laser)
        right = laser[(abs(laser[:, 0]) <= width) & (laser[:, 1] < 0)]
        if min(width, depth) <= 0 or not len(right) or (-right[:, 1]).min() < depth:
            raise ValueError("Right aisle changed or not observed; recheck before control")
