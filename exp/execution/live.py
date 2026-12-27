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
from .supervisor import Supervisor, check_status, require_success, stationary


def device(address):
    host, _, port = address.partition(":")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host) or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError("Expected the current SDK host:port")
    return host


def site_config(path, server):
    site = yaml.safe_load(path.read_text())
    if not isinstance(site, dict) or site.get("server") != server:
        raise ValueError("Site measurements must match --live host:port")
    for key in ("workspace_checked", "empty_grippers", "independent_stop_verified", "operator_present",
                "calibration_verified", "no_contact", "exclusive_control_checked"):
        if site.get(key) is not True:
            raise ValueError(f"Unconfirmed onsite condition: {key}")
    for field in ("table_z_m", "support_z_m", "max_age_s", "margin_m"):
        if vector([site.get(field)], 1)[0] <= 0:
            raise ValueError(f"Invalid {field}")
    mask, = vector([site.get("self_mask_m", .008)], 1)
    if not 0 <= mask <= .035:
        raise ValueError("Check measured self mask against the original 35 mm bound")
    wrist_model(site)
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


def preflight(c, out, lease):
    status = stationary(c.check_health(), c, allow_idle=True)
    warnings = check_status(status)
    obs = c.capture_step_observation("preflight", output_root=out)
    summary = dict(status=status, body=obs["body"], pose=nav.odom(c).tolist(),
                   diagnostic_warnings=sorted(warnings), observation=obs["step_dir"])
    save(out/"preflight.json", summary)
    lease.available()
    return summary


def launch(args, base, prompt, *, run_session=None):
    from x2robot.sdk import ChassisControlMode, ChassisControlModeParam
    host = device(args.live)
    if not 0 < args.console_port < 65536:
        raise ValueError("Invalid console port")
    if args.execute and not args.site:
        raise ValueError("Execution requires a current --site file")
    site = site_config(args.site, args.live) if args.execute else None
    out = new_run(base["target"])
    print(json.dumps(dict(event="live_directory", directory=str(out), execute=args.execute)), flush=True)

    def record(event, **fields):
        with (out/"hardware.jsonl").open("a") as log:
            log.write(json.dumps(dict(time=time.time(), event=event, **fields), allow_nan=False)+"\n")

    with exclusive(out, host):
        controller = X1RealGraspController(args.live, out, calibration=args.calibration or CALIB_DIR)
        lease = ConsoleLease(host, args.console_port, record)
        pre = preflight(controller, out, lease)
        if not args.execute:
            if getattr(args, "wrist_audit", None):
                from diagnostics.wrist_motion import audit
                report = audit(args.wrist_audit, [out/"preflight"], controller.mapper)
                save(out/"wrist-audit.json", report)
                print(json.dumps(dict(event="wrist_audit", report=str(out/"wrist-audit.json"))), flush=True)
            print(json.dumps(dict(event="preflight_only", report=str(out/"preflight.json"))), flush=True)
            return 0
        if pre["status"]["execution"].get("control_owner") is not None:
            raise RuntimeError("Existing control owner. Do not acquire an unknown session.")
        save(out/"site.json", site)
        with lease:
            lease.check()
            status = stationary(controller.check_health(), controller, allow_idle=True, lease=lease, record=record)
            if check_status(status) - set(pre["diagnostic_warnings"]):
                raise RuntimeError("New component error since preflight")
            guard = Supervisor(controller, lease, site, record)
            guard.warnings = set(pre["diagnostic_warnings"])
            controller.enable_joint_sdk()
            # Legacy left-arm-only reference must not constrain a new dual-arm session.
            controller.q_right_hold = None
            guard.read()
            lease.check()
            require_success(controller.robot.chassis.set_control_mode(
                ChassisControlModeParam(mode=ChassisControlMode.VELOCITY), timeout=1))
            try:
                guard.stop()
                backend = Supervised(controller, guard, base, bbox=args.bbox)
                if run_session is not None:
                    return run_session(backend, out, prompt)
                return serve(backend, out, prompt, sys.stdin, sys.stdout)
            finally:
                guard.stop()
