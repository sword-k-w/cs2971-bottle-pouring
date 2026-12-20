"""Python-owned X1 session. GPT supplies a single untrusted proposal at a time."""
from dataclasses import asdict, dataclass
from pathlib import Path
import secrets
import sys
import threading
import time

import numpy as np

from execution.recovery import recover
from execution.supervisor import StationaryPause
from execution.transfer import (aligned, cylinder, held, local, tray_coordinates, validate_transfer,
                                verify_handoff, verify_placement, verify_regrasp, verify_regrasp_hold,
                                verify_tray_hold, xyz_world)
from grasp.x1_real_kinematics import pinch_pose
from navigation.station_motion import Blocked, ObservationMissing
from planners.codex import FIELDS, action
from planners.gpt_api import monitored
from .session import Replay, Supervised, dump, new_run, save

# Existing X1 tools launch from exp/. Keep exp's perception package first.
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
from controller.interfaces import RobotSession
from controller.types import BottleState, CylinderState, GraspResult, PourReady, ResetResult, RobotState, Task


@dataclass(frozen=True)
class ReturnResult(ResetResult):
    """The standalone X1 workflow also records the final release frame."""
    observation_id: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.success != bool(self.observation_id):
            raise ValueError("Successful return requires a final observation")


@dataclass(frozen=True)
class TrayTask:
    color: str
    endpoint: str = "tray_hold"


@dataclass(frozen=True)
class TrayResult:
    success: bool
    hold: dict | None = None
    error: str | None = None


class PythonSession:
    def __init__(self, backend, out, prompt, planner, *, session_id=None, max_steps=80, auto_recover=False):
        self.backend, self.out, self.planner = backend, out, planner
        self.mode = "live" if isinstance(backend, Supervised) else "mock"
        self.guard = None if isinstance(backend, Replay) else backend.supervisor
        self.session_id = session_id or secrets.token_hex(16)
        self.prompt = prompt
        self.max_steps = max_steps
        self.auto_recover = auto_recover
        self.cancelled = threading.Event()
        if self.guard:
            self.guard.cancel_event = self.cancelled
        self.lock = threading.Lock()
        self.phase = "new"
        self.ready = self.task = self.slot = self.placed = None
        self.return_arm = self.return_height = None
        self.return_stage = None
        self.staging_slot = self.pending_grip = None
        self.count = self.grasps = 0
        self.released = self.retreated = False
        self.last_image = None
        self.history = []
        self.tags = set()
        (out/"task.md").write_text(prompt, encoding="utf8")

    def log(self, event, **data):
        with (self.out/"execution.jsonl").open("a", encoding="utf8") as f:
            f.write(dump(dict(event=event, time=time.time(), session_id=self.session_id,
                              phase=self.phase, **data))+"\n")

    def stop(self):
        self.cancelled.set()
        if self.guard:
            self.guard.stop()

    def check(self):
        if self.cancelled.is_set():
            raise RuntimeError("Session stopped")
        if self.guard:
            self.guard.current()

    @property
    def regrasp_only(self):
        return isinstance(self.task, TrayTask) and self.task.endpoint == "regrasp_hold"

    def capture(self):
        folder = self.out/f"turn-{self.count:04d}"
        self.count += 1
        captured = self.backend.capture(folder)
        if captured is None:
            return None, None
        c, image = captured
        folder.mkdir(exist_ok=True)
        if image:
            (folder/"target.jpg").write_bytes(image)
        if self.guard:
            pose = c["scene"]["odom"]
            cfg = self.guard.site["transfer"]
            if isinstance(self.task, TrayTask):
                if not self.regrasp_only:
                    c["scene"]["dock"] = {k: cfg[k] for k in
                        ("dock_distance_m", "heading_tol_deg", "source_size_m", "position_tol_m")}
                    c["scene"]["dock"]["dock_position_tol_m"] = cfg.get("dock_position_tol_m", cfg["position_tol_m"])
                for x, y, radius, top in self.guard.site.get("fixtures_odom_xyr_top_m", []):
                    c["scene"]["obstacles_xyr_top_m"].append([*local([x,y], pose).tolist(), radius, top])
            if not isinstance(self.task, TrayTask) or cfg.get("cylinder_odom_m") is not None:
                x, y, z, r = cylinder(cfg, pose)
                c["scene"]["cylinder_xy_rim_radius_m"] = [x,y,z,r]
                c["scene"]["obstacles_xyr_top_m"].append([x,y,r,z])
            for station in (("source",) if self.regrasp_only else ("source", "destination")):
                key = station+"_edge_m"
                c["scene"][key] = local(np.array(cfg[key]).reshape(2,2), pose).tolist()
            if self.slot:
                c["scene"]["return_slot_xyz_m"] = [*local(self.slot[:2], pose).tolist(), self.slot[2]]
            c["scene"]["placement_z_m"] = self.guard.placement_z
        save(folder/"context.json", c)
        return folder, c

    def allowed(self):
        commands = list(FIELDS)
        if self.phase == "grasp":
            commands.remove("finish")
            if self.pending_grip is None:
                commands.remove("confirm_grip")
            if self.grasps < 2:
                commands.remove("hold")
            else:
                commands.remove("open")
                commands.remove("close")
        if self.phase == "return":
            commands = ["observe", "sense", "head", "pose", "stop"]
            if self.released:
                if self.retreated:
                    commands.append("finish")
            elif self.return_stage == "angled_regrasp":
                commands.extend(["open", "close"] if self.pending_grip is None else ["confirm_grip"])
            elif self.return_stage == "to_slot":
                commands.append("open")
            else:
                commands.extend(["transport", "survey", "lift", "plan_exit", "drive", "open"])
        if self.regrasp_only:
            if self.grasps >= 2:
                return ["observe", "sense", "hold", "stop"]
            stationary = {"observe", "sense", "head", "pose", "open", "close", "confirm_grip", "stop"}
            commands = [cmd for cmd in commands if cmd in stationary]
        return commands

    def decide(self, folder, c):
        req = dict(request_id=secrets.token_hex(16), tag=folder.name, phase=self.phase,
                   allowed=self.allowed(), progress=dict(grasps=self.grasps, released=self.released,
                   retreated=self.retreated, set_down=self.placed is not None, return_stage=self.return_stage),
                   previous=self.history[-8:])
        save(folder/"request.json", dict(req, provider="gpt", model=self.planner.model,
                                         session_id=self.session_id, observation_id=c["observation_id"]))
        view = dict(c, files=dict(c.get("files", {})))
        if self.last_image:
            view["files"]["previous_head_rgb.jpg"] = self.last_image
        self.last_image = view["files"].get("head_rgb.jpg")
        raw = monitored(lambda: self.planner.propose(req, view, self.prompt), self.check, self.planner.timeout)
        a = action(raw, dict(req, context=c), self.tags)
        if a["cmd"] not in req["allowed"] or a["tag"] != req["tag"]:
            raise ValueError("Invalid phase or tag")
        self.tags.add(a["tag"])
        save(folder/"proposal.json", a)
        self.log("request", command=a)
        return a

    def apply(self, c, a):
        cmd = a["cmd"]
        if self.regrasp_only and cmd not in self.allowed():
            raise Blocked("Action outside stationary regrasp phase")
        if self.phase == "replay":
            return self.backend.apply(c, a)
        g = self.guard
        cfg, pose, payload = g.site["transfer"], c["scene"]["odom"], g.payload
        dropping = cmd == "open" and payload and a["arm"] == payload["arm"]
        returning = self.phase == "return"
        slot = placement = None
        if cmd in ("open", "close") or a.get("set_down"):
            aligned(cfg, pose, "source")
        if cmd in ("open", "close") and abs(c["body"]["lift_m"]-.40) > .005:
            raise Blocked("Tray handling requires measured 40 cm lift")
        if cmd == "close":
            if not c.get("bottle") or payload:
                raise Blocked("Need current target localization")
            bottle = c["bottle"]
            if isinstance(self.task, TrayTask):
                b = g.current()
                tip, rot = pinch_pose(a["arm"], b["q_"+a["arm"]], b["lift_m"])
                if not self.grasps or self.return_stage == "angled_regrasp":
                    if rot.apply([1, 0, 0])[2] >= -np.sin(np.deg2rad(3)):
                        raise Blocked("Downward inclination required for this grasp")
                else:
                    verify_regrasp(dict(axis_local=rot.inv().apply([0, 0, 1]),
                                        offset=tip[2]-bottle["support_z_m"], height=bottle["height_m"]),
                                   c, cfg["position_tol_m"])
            center = xyz_world([*bottle["center_xy_m"], bottle["support_z_m"]], pose)
            if not self.grasps:
                slot = center.tolist()
                along, depth = tray_coordinates(cfg, np.array(slot[:2]))
                width, length = cfg["source_size_m"]
                if abs(along) >= width/2 or not 0 < depth < length:
                    raise Blocked("Target outside measured source tray")
            elif returning and (self.return_stage != "angled_regrasp" or self.grasps != 2
                                or abs(bottle["height_m"]-self.return_height) > cfg["position_tol_m"]):
                raise Blocked("Return requires the same staged bottle and a new angled grasp")
            elif ((not returning and self.grasps != 1) or self.staging_slot is None
                  or np.linalg.norm(center-self.staging_slot) > cfg["position_tol_m"]):
                raise Blocked("Regrasp requires the bottle at its verified staging location")
        if cmd == "confirm_grip":
            if not payload or payload is not self.pending_grip or payload["trial_verified"]:
                raise Blocked("Trial confirmation requires a new close with contact")
        if a.get("set_down") or dropping:
            if not returning and self.grasps != 1:
                raise Blocked("Only one staging release before handoff")
            if not payload or a["arm"] != payload["arm"] or not payload["trial_verified"]:
                raise Blocked("Unverified placement arm")
            bottom, _ = held(g.current(), payload)
            if dropping and (not self.placed or not a.get("supported") or
                             np.linalg.norm(xyz_world(bottom, pose)-self.placed) > .005):
                raise Blocked("No matching measured set-down")
            xy = bottom[:2] if dropping else a["xyz"][:2]
            placement = verify_placement(g, c, xy, returning and not g.return_staging, self.slot)
        if cmd == "drive" and (payload or self.grasps) and not returning and self.grasps < 2:
            raise Blocked("Horizontal regrasp required before transport")
        if isinstance(self.task, TrayTask) and cmd in ("transport", "drive", "hold") and self.grasps:
            if self.grasps != 2 or not payload or not payload["trial_verified"]:
                raise Blocked("Transport requires a verified second grip")
            verify_regrasp(payload, c, cfg["position_tol_m"])
        if cmd == "hold":
            if self.grasps != 2 or self.staging_slot is None:
                raise Blocked("Staging release and second trial lift required")
            if isinstance(self.task, TrayTask):
                g.stop()
                if self.regrasp_only:
                    verify_regrasp_hold(g, c)
                else:
                    g.transport_check(g.current())
                    verify_tray_hold(g, c)
            else:
                verify_handoff(g, c)
        if cmd == "finish":
            self.verify_return(c)
            return dict(status="return_verified")
        self.check()
        result = self.backend.apply(c, a)
        if result["status"] == "replan_required":
            # A command was sent, but it cannot establish a placement or advance a phase.
            self.placed = None
            return result
        if result["status"] == "feedback_verified":
            if cmd == "close":
                self.pending_grip = g.payload
                if slot and g.payload:
                    self.slot = slot
            if cmd == "confirm_grip":
                if g.payload is not self.pending_grip or not g.payload["trial_verified"]:
                    raise RuntimeError("Missing trial lift feedback")
                self.grasps += 1
                self.pending_grip = None
                if self.return_stage == "angled_regrasp":
                    self.return_stage = "to_slot"
                    self.return_arm = g.payload["arm"]
                    g.return_staging = False
            if cmd in ("pose", "lift", "drive", "close", "open"):
                self.placed = placement if a.get("set_down") else None
            if dropping:
                if g.payload is not None:
                    raise RuntimeError("Missing release feedback")
                if self.return_stage == "to_table":
                    self.staging_slot = placement
                    self.return_stage = "angled_regrasp"
                elif returning:
                    self.released = True
                else:
                    self.staging_slot = placement
            if returning and self.released and cmd == "pose" and a["arm"] == self.return_arm:
                self.retreated = True
        return result

    def verify_return(self, c):
        g = self.guard
        b = g.current()
        aligned(g.site["transfer"], c["scene"]["odom"], "source")
        if g.payload or not self.released or not self.retreated or not c.get("bottle"):
            raise Blocked("Return requires release, retreat and fresh bottle localization")
        obs = c["bottle"]
        center = xyz_world([*obs["center_xy_m"], obs["support_z_m"]], c["scene"]["odom"])
        tol = g.site["transfer"]["position_tol_m"]
        if (np.linalg.norm(center-self.slot) > tol or
                abs(obs["height_m"]-self.return_height) > tol or
                b["grip_"+self.return_arm+"_rad"] <= .14):
            raise Blocked("Returned bottle or gripper not confirmed at source")
        g.stop()

    def verify_held_frame(self):
        """Reacquire a lost rim without replaying hold, moving, or trusting old points."""
        g = self.guard
        for attempt in range(3):
            if not g.holding or not g.stopped or not self.slot or self.cancelled.is_set():
                raise RuntimeError("Missing verified hold")
            folder, c = self.capture()
            if not c or not c["scene"]["holding"] or self.cancelled.is_set():
                raise RuntimeError("Missing verified hold")
            try:
                if self.regrasp_only:
                    return folder, c, verify_regrasp_hold(g, c)
                verify = verify_tray_hold if isinstance(self.task, TrayTask) else verify_handoff
                return folder, c, verify(g, c)
            except ObservationMissing as exc:
                self.log("rim_missing", attempt=attempt+1, reason=str(exc))
                if attempt == 2:
                    raise

    def handoff(self):
        folder, c, geometry = self.verify_held_frame()
        if isinstance(self.task, TrayTask):
            save(folder/("regrasp-hold.json" if self.regrasp_only else "tray-hold.json"), geometry)
            self.phase = "held"
            return TrayResult(True, hold=geometry)
        mouth, rim, radius = geometry
        g = self.guard
        p = g.payload
        bottle = BottleState(self.task.color, p["height"], p["radius"], p["offset"],
                             mouth, tuple(p["axis_local"]))
        state = RobotState(mode=self.mode, session_id=self.session_id, handoff_id=secrets.token_hex(16),
                           observation_id=c["observation_id"], holding=True, base_stopped=True,
                           grip_verified=True, upright=True)
        self.ready = PourReady(p["arm"], bottle, CylinderState(rim, radius), state)
        self.phase = "held"
        save(folder/"handoff.json", asdict(self.ready))
        return GraspResult(True, self.ready)

    def run_phase(self, phase):
        self.phase = phase
        for step in range(self.max_steps):
            if self.cancelled.is_set():
                raise RuntimeError("Session stopped")
            a = None
            try:
                folder, c = self.capture()
                if folder is None:
                    if phase == "replay":
                        return
                    raise RuntimeError("Missing live observation")
                a = self.decide(folder, c)
                if a["cmd"] == "stop":
                    raise RuntimeError("Planner requested stop")
                try:
                    result = self.apply(c, a)
                except Blocked as exc:
                    if self.guard:
                        self.guard.require_resolved_release()
                        self.guard.stop()
                    result = dict(status="rejected", reason=str(exc))
            except StationaryPause as exc:
                # Unwind the entire SDK action / API wait before considering a
                # restart. No interrupted trajectory or reply can be reused.
                folder = self.out/f"turn-{self.count-1:04d}"
                if (not self.auto_recover or phase == "replay" or step+1 >= self.max_steps
                        or not recover(self.guard, exc, a, folder)):
                    raise
                self.placed = self.last_image = None
                result = dict(status="replan_required", reason="Standstill reverified after interruption. "
                              "Execution incomplete or unknown. Use fresh observation and renew transport/survey.")
                record = dict(command=a, result=result, executed=None)
                save(folder/"result.json", record)
                self.log("recovered", **record)
                self.history.append(dict(action=a, status=result["status"], reason=result["reason"], feedback={}))
                continue
            record = dict(command=a, result=result, executed=self.mode == "live" and
                          result["status"] in ("feedback_verified", "replan_required"))
            save(folder/"result.json", record)
            self.log("feedback", **record)
            if self.mode == "live":
                print(dump(dict(event="feedback", action=a["cmd"], status=result["status"],
                                reason=result.get("reason"))), flush=True)
            # Send only bounded, selected feedback. No local paths or raw SDK logs.
            reason = result.get("reason") or result.get("check", {}).get("reason")
            feedback = result.get("feedback", {})
            summary = {k: feedback[k] for k in ("contact_candidate", "found", "route", "travel", "yaw",
                                                "residual", "measured", "xyz_m", "zyx_deg")
                       if k in feedback}
            self.history.append(dict(action=a, status=result["status"], reason=reason, feedback=summary))
            if phase == "replay":
                if a["cmd"] == "finish":
                    return
                continue
            if result["status"] == "return_verified":
                self.phase = "returned"
                return ReturnResult(True, observation_id=c["observation_id"])
            if a["cmd"] == "hold" and result["status"] == "feedback_verified":
                return self.handoff()
        raise RuntimeError("Planning step budget exhausted")

    def return_from_hold(self, arm, height):
        self.verify_held_frame()
        self.check()
        self.guard.begin_return(arm)
        if isinstance(self.task, TrayTask):
            self.return_stage = "to_table"
            self.guard.return_staging = True
        self.return_arm, self.return_height = arm, height
        self.placed = None
        self.log("return_started", arm=arm, slot=self.slot)
        return self.run_phase("return")

    def dispatch(self, task, ready=None):
        kind = GraspResult if ready is None else ReturnResult
        if isinstance(task, TrayTask):
            if ready is not None:
                raise ValueError("No return from standalone tray hold")
            kind = TrayResult
        expected = "new" if ready is None else "held"
        if not self.lock.acquire(blocking=False):
            return kind(False, error="Session busy")
        try:
            if (not self.guard or self.cancelled.is_set() or self.phase != expected
                    or task.color != self.backend.base["target"]):
                return kind(False, error="Wrong task, phase or session")
            if ready is None:
                self.task = task
                save(self.out/"task.json", asdict(task))
                result = self.run_phase("grasp")
                if isinstance(task, TrayTask) and task.endpoint == "tray_round_trip" and result.success:
                    if self.phase != "held" or not result.hold or self.guard.fixed_base:
                        raise RuntimeError("Missing verified tray stop for return")
                    self.log("tray_hold_verified", hold=result.hold)
                    kind = ReturnResult
                    result = self.return_from_hold(result.hold["arm"], self.guard.payload["height"])
            else:
                if (self.ready is not ready or task != self.task or ready.robot.mode != self.mode
                        or ready.robot.session_id != self.session_id):
                    return kind(False, error="Return requires this exact session handoff")
                result = self.return_from_hold(ready.arm, ready.bottle.height_m)
            save(self.out/"result.json", asdict(result))
            self.log("completed", result=asdict(result))
            return result
        except Exception as exc:
            try:
                self.stop()
            except StationaryPause as pause:
                self.log("interrupted", error=str(exc))
                exc = pause
            self.phase = "paused" if self.guard.pause_reason else "failed"
            result = kind(False, error=f"{type(exc).__name__}: {exc}")
            self.log(self.phase, error=result.error)
            save(self.out/"result.json", asdict(result))
            return result
        finally:
            self.lock.release()


class GraspController:
    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        if not isinstance(robot, PythonSession):
            return GraspResult(False, error="Expected the active X1 PythonSession")
        return robot.dispatch(task)


class ReturnController:
    def run(self, task: Task, robot: RobotSession, ready: PourReady) -> ReturnResult:
        if not isinstance(robot, PythonSession) or not isinstance(ready, PourReady):
            return ReturnResult(False, error="Missing handoff")
        return robot.dispatch(task, ready)


def api_prompt(prompt):
    # Exclude Codex-specific file handling and historical diagnostic instructions.
    start = prompt.find("## 一、")
    end = prompt.find("## 五、")
    return prompt[start:end] if 0 <= start < end else prompt


def monitor_payload(guard):
    """Keep the session open for supervised takeover, even after partial opening."""
    if guard.pause_reason or not guard.payload:
        return
    print("Payload held or release unknown. Take over locally before exiting.", flush=True)
    feedback_lost = False
    while guard.payload:
        try:
            guard.read()
        except StationaryPause:
            # The lease owner now monitors both empty and loaded grippers.
            return
        except Exception as exc:
            if not feedback_lost:
                print(f"Hold feedback unavailable ({type(exc).__name__}). Manual takeover required.",
                      file=sys.stderr, flush=True)
            feedback_lost = True
        else:
            if feedback_lost:
                print("Feedback restored. Still waiting for manual takeover.", flush=True)
            feedback_lost = False
        time.sleep(.5)


def run_gpt(args, base, prompt, replay=None, *, workflow=None):
    from planners.gpt_api import GPTPlanner
    if base["target"] == "manual":
        raise ValueError("GPT transfer requires a named task color")
    planner = GPTPlanner()
    prompt = api_prompt(prompt)
    empty = getattr(args, "empty_tray_hold", False)
    short = getattr(args, "regrasp_hold", False)
    standalone = empty or short
    round_trip = empty and args.return_after_hold
    if standalone and (workflow is not None or args.target_ml is not None or (empty and short)
                       or (args.return_after_hold and not (empty and getattr(args, "auto_site", False)))):
        raise ValueError("Select one standalone hold. Tray return requires auto-site")
    if short:
        before, marker, _ = prompt.partition("4. **运至第二托盘正前方。**")
        start = "按第二节完成四瓶托盘前的底盘对齐、停车互斥和升降。"
        if not marker or start not in before:
            raise ValueError("Stationary regrasp requires the standard transfer prompt")
        prompt = (before.replace(start, "确认底盘已在源托盘前对齐并停稳，升降柱固定在 0.40 m。") +
                  "4. **原地持瓶等待。** 第二次试提确认后复核直立和夹持稳定，发送 hold。禁止再次放瓶或松爪。"
                  "全程禁止底盘行驶或转向、升降柱移动、转运、倾倒和归位。每轮以新观测和反馈规划，"
                  "低速分段执行，考虑双臂、夹爪、瓶子和周围障碍的净空。观测不足先补充观测。"
                  "人员进入、环境变化、意外运动、接触、滑移、急停、故障或无法确认安全时立即 stop。")
    elif empty:
        before, marker, tail = prompt.partition("5. **量筒旁悬停。**")
        _, section, after = tail.partition("## 二、")
        if not marker or not section:
            raise ValueError("Empty tray hold requires the standard transfer prompt")
        prompt = ("启动时不假定源盘已对齐或终点可达。先用当前 source_edge_m 核对源盘横向偏差"
                  "和朝向，容差见 scene.dock.position_tol_m 和 heading_tol_deg。"
                  "如需空爪调整底盘，先核实收臂净空、升至 0.50 m、transport、survey，按新观测分段规划，"
                  "对齐停稳再降至 0.40 m。路径受阻重新观测，无法确认安全时 stop。"
                  + before.replace("四瓶托盘", "源托盘") +
                  "5. **托盘前持瓶等待。** 目标为右侧托盘朝右侧桌沿的长边。量筒、手机、支架和线缆是需要避让的工位设备，"
                  "不得在托盘上方操作，禁止接触设备。有人伸手或物品移动时立即 stop。按 scene.dock 的距离和容差"
                  "核对底盘中心与长边中点，保持运输高度和瓶身竖直，停车后以当前画面复核长边两端和夹持，"
                  "确认无滑移再 hold。禁止倾倒或靠近量筒。"
                  + ("grasp 阶段到此保持。仅 Python 切换至 return 阶段后才持瓶返回，重新检查收臂、运输高度和路线，"
                     "回到源盘前对齐停车，降至 0.40 m。按 progress.return_stage 执行。to_table 按步骤2在源盘外桌面暂放，"
                     "核实支撑再松爪。angled_regrasp 退让并重新观测，斜向下重抓、竖直试提并确认稳定。"
                     "to_slot 以 return_slot_xyz_m 为原位参考，复核空位、邻瓶与净空，"
                     "竖直放回并核实支撑后松爪，持瓶臂退让并重新观测核实后 finish。无法安全放回时 stop。"
                     if round_trip else "禁止在终点放瓶、归位。")
                  + "\n\n" + section + after.replace("四瓶托盘", "源托盘"))
    if standalone:
        endpoint = "regrasp_hold" if short else ("tray_round_trip" if round_trip else "tray_hold")
        base = dict(base, task=dict(endpoint=endpoint,
                    placement_clearance_m=base["task"]["placement_clearance_m"]))
        if replay is not None:
            replay.base = base
    if replay is not None:
        out = args.output or new_run(base["target"])
        print(dump(dict(mode="replay", directory=str(out))), flush=True)
        session = PythonSession(replay, out, prompt, planner)
        if standalone:
            session.task = TrayTask(base["target"], endpoint)
        session.run_phase("replay")
        return 0

    auto = getattr(args, "auto_site", False)
    if not args.live or not args.execute or not (args.site or auto):
        raise ValueError("Missing explicit X1 execution configuration")
    from execution.live import launch, site_config
    task = TrayTask(base["target"], endpoint) if standalone else Task(base["target"], args.target_ml)
    if auto:
        from planners.gpt_api import ASTRA
        if planner.model != ASTRA or not standalone or workflow is not None or args.site:
            raise ValueError("Auto-site requires standalone Astra hold")
    else:
        validate_transfer(site_config(args.site, args.live), empty_tray=standalone)

    def run(backend, out, instructions):
        robot = PythonSession(backend, out, instructions, planner, auto_recover=workflow is None)
        try:
            if workflow is not None:
                return workflow(task, robot)
            result = robot.dispatch(task) if standalone else GraspController().run(task, robot)
            print(dump(asdict(result)), flush=True)
            if result.success and args.return_after_hold and not standalone:
                result = ReturnController().run(task, robot, result.ready)
                print(dump(asdict(result)), flush=True)
            return 0 if result.success else 1
        finally:
            try:
                if robot.phase != "held":
                    robot.stop()
            finally:
                monitor_payload(backend.supervisor)

    return launch(args, base, prompt, run_session=run)


def run_transfer(task: Task, *, server: str, site: Path, workflow, execute: bool,
                 config=None, calibration=None, console_port=8088):
    """Run a caller-supplied synchronous workflow in one supervised live session."""
    from types import SimpleNamespace
    from .run import DEFAULT, settings
    if execute is not True or not callable(workflow) or not isinstance(task, Task):
        raise ValueError("Explicit execution, Task and a workflow callback are required")
    base, prompt = settings(Path(config) if config else DEFAULT, task.color)
    args = SimpleNamespace(live=server, site=Path(site), console_port=console_port, execute=True,
                           calibration=Path(calibration) if calibration else None,
                           bbox=None, target_ml=task.target_ml)
    return run_gpt(args, base, prompt, workflow=workflow)
