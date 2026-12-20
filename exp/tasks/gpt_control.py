"""Python-owned X1 session. GPT supplies a single untrusted proposal at a time."""
from dataclasses import asdict, dataclass
from pathlib import Path
import secrets
import sys
import threading
import time

import numpy as np

from execution.transfer import (aligned, cylinder, held, local, tray_coordinates, validate_transfer,
                                verify_handoff, verify_placement, xyz_world)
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


class PythonSession:
    def __init__(self, backend, out, prompt, planner, *, session_id=None, max_steps=80):
        self.backend, self.out, self.planner = backend, out, planner
        self.mode = "live" if isinstance(backend, Supervised) else "mock"
        self.guard = None if isinstance(backend, Replay) else backend.supervisor
        self.session_id = session_id or secrets.token_hex(16)
        self.prompt = prompt
        self.max_steps = max_steps
        self.cancelled = threading.Event()
        if self.guard:
            self.guard.cancel_event = self.cancelled
        self.lock = threading.Lock()
        self.phase = "new"
        self.ready = self.task = self.slot = self.placed = None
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
            x, y, z, r = cylinder(cfg, pose)
            c["scene"]["cylinder_xy_rim_radius_m"] = [x,y,z,r]
            c["scene"]["obstacles_xyr_top_m"].append([x,y,r,z])
            for station in ("source", "destination"):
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
            else:
                commands.extend(["transport", "survey", "lift", "plan_exit", "drive", "open"])
        return commands

    def decide(self, folder, c):
        req = dict(request_id=secrets.token_hex(16), tag=folder.name, phase=self.phase,
                   allowed=self.allowed(), progress=dict(grasps=self.grasps, released=self.released,
                   retreated=self.retreated, set_down=self.placed is not None),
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
            center = xyz_world([*bottle["center_xy_m"], bottle["support_z_m"]], pose)
            if not self.grasps:
                slot = center.tolist()
                along, depth = tray_coordinates(cfg, np.array(slot[:2]))
                width, length = cfg["source_size_m"]
                if abs(along) >= width/2 or not 0 < depth < length:
                    raise Blocked("Target outside measured source tray")
            elif (self.grasps != 1 or self.staging_slot is None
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
            placement = verify_placement(g, c, xy, returning, self.slot)
        if cmd == "drive" and (payload or self.grasps) and not returning and self.grasps < 2:
            raise Blocked("Horizontal regrasp required before transport")
        if cmd == "hold":
            if self.grasps != 2 or self.staging_slot is None:
                raise Blocked("Staging release and second trial lift required")
            verify_handoff(g, c)
        if cmd == "finish":
            self.verify_return(c)
            return dict(status="return_verified")
        self.check()
        result = self.backend.apply(c, a)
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
            if cmd in ("pose", "lift", "drive", "close", "open"):
                self.placed = placement if a.get("set_down") else None
            if dropping:
                if g.payload is not None:
                    raise RuntimeError("Missing release feedback")
                if returning:
                    self.released = True
                else:
                    self.staging_slot = placement
            if returning and self.released and cmd == "pose" and a["arm"] == self.ready.arm:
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
                abs(obs["height_m"]-self.ready.bottle.height_m) > tol or
                b["grip_"+self.ready.arm+"_rad"] <= .14):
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
                return folder, c, verify_handoff(g, c)
            except ObservationMissing as exc:
                self.log("rim_missing", attempt=attempt+1, reason=str(exc))
                if attempt == 2:
                    raise

    def handoff(self):
        folder, c, (mouth, rim, radius) = self.verify_held_frame()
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
        for _ in range(self.max_steps):
            if self.cancelled.is_set():
                raise RuntimeError("Session stopped")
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
            record = dict(command=a, result=result, executed=self.mode == "live" and
                          result["status"] == "feedback_verified")
            save(folder/"result.json", record)
            self.log("feedback", **record)
            # Send only bounded, selected feedback. No local paths or raw SDK logs.
            reason = result.get("reason") or result.get("check", {}).get("reason")
            feedback = result.get("feedback", {})
            summary = {k: feedback[k] for k in ("contact_candidate","found","route","travel","yaw")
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

    def dispatch(self, task, ready=None):
        kind = GraspResult if ready is None else ReturnResult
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
            else:
                if (self.ready is not ready or task != self.task or ready.robot.mode != self.mode
                        or ready.robot.session_id != self.session_id):
                    return kind(False, error="Return requires this exact session handoff")
                self.verify_held_frame()
                self.check()
                self.guard.begin_return(ready.arm)
                self.placed = None
                result = self.run_phase("return")
            save(self.out/"result.json", asdict(result))
            self.log("completed", result=asdict(result))
            return result
        except Exception as exc:
            self.phase = "failed"
            self.stop()
            result = kind(False, error=f"{type(exc).__name__}: {exc}")
            self.log("failed", error=result.error)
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
    if not guard.payload:
        return
    print("Payload held or release unknown. Take over locally before exiting.", flush=True)
    feedback_lost = False
    while guard.payload:
        try:
            guard.read()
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
    if replay is not None:
        out = args.output or new_run(base["target"])
        print(dump(dict(mode="replay", directory=str(out))), flush=True)
        session = PythonSession(replay, out, prompt, planner)
        session.run_phase("replay")
        return 0

    if not args.live or not args.execute or not args.site:
        raise ValueError("Missing explicit X1 execution configuration")
    from execution.live import launch, site_config
    task = Task(base["target"], args.target_ml)
    validate_transfer(site_config(args.site, args.live))

    def run(backend, out, instructions):
        robot = PythonSession(backend, out, instructions, planner)
        try:
            if workflow is not None:
                return workflow(task, robot)
            result = GraspController().run(task, robot)
            print(dump(asdict(result)), flush=True)
            if result.success and args.return_after_hold:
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
