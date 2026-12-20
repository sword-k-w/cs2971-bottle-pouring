"""A turn-based local JSONL bridge. The caller, not this process, is Codex."""
from datetime import datetime
from itertools import count
import json
from pathlib import Path
import secrets
import select
import sys
import shutil
from zoneinfo import ZoneInfo
import time

from navigation.station_motion import Blocked, ObservationMissing
from planners.codex import FIELDS, action, pose_context, pose_plan
from .checks import check_real, check_sim
from .live import move_segment
from .observations import load_real


EXPERIMENTS = Path(__file__).resolve().parents[1] / "data" / "experiments"
OBSERVATION_FILES = ("head_rgb.jpg", "head_depth.png", "body_state.json", "left_wrist.jpg",
                     "right_wrist.jpg", "head_overlay.jpg", "left_wrist_guide.jpg")


def new_run(target):
    """Reserve a unique run directory even when sessions start in the same second."""
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    for index in count():
        suffix = f"-{index:02d}" if index else ""
        path = EXPERIMENTS / f"{stamp}-{target}{suffix}"
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def save(path, value):
    path.write_text(dump(value) + "\n", encoding="utf8")


def observe(folder, base, scene, bbox=None, calibration=None):
    c = dict(base, stage="agent", scene=scene)
    jpeg = load_real(folder, c, bbox, calibration)
    c["files"] = {name: str((folder/name).resolve()) for name in OBSERVATION_FILES
                  if (folder/name).is_file()}
    return c, jpeg


class Replay:
    mode = "replay"

    def __init__(self, frames, base, scene, bbox=None, calibration=None):
        self.frames = iter(frames)
        self.base, self.scene = base, scene
        self.bbox, self.calibration = bbox, calibration

    def capture(self, turn):
        folder = next(self.frames, None)
        if folder is None:
            return None
        bbox, self.bbox = self.bbox, None
        # Only a frame-specific scene file may override the initial measurements.
        scene_file = folder/"scene.json"
        scene = json.loads(scene_file.read_text()) if scene_file.is_file() else self.scene
        snapshot = turn / "observation"
        snapshot.mkdir(parents=True)
        for name in OBSERVATION_FILES:
            if (folder/name).is_file():
                shutil.copyfile(folder/name, snapshot/name)
        save(snapshot/"scene.json", scene)
        context, image = observe(snapshot, self.base, scene, bbox, self.calibration)
        context["replay_source"] = str(folder.resolve())
        return context, image

    def apply(self, context, a):
        if a["cmd"] == "observe":
            self.bbox = a.get("bbox")
        if a["cmd"] == "pose":
            check = check_real(pose_context(context, a), pose_plan(a, context))
            return dict(status="preview_passed" if check["passed"] else "rejected", check=check)
        return dict(status="recorded_only")


class Simulation:
    mode = "simulation"

    def __init__(self, context, geometry):
        self.base, self.geometry = context, geometry

    def capture(self, turn):
        turn.mkdir()
        save(turn/"geometry.json", self.geometry)
        return self.base, None

    def apply(self, context, a):
        if a["cmd"] != "pose":
            return dict(status="unsupported")
        if a["obstacles"]:
            return dict(status="rejected", reason="MuJoCo uses the scene geometry; extra obstacles unsupported")
        check = check_sim(context, pose_plan(a, context), self.geometry)
        return dict(status="simulation_passed" if check.get("passed") else "rejected", check=check)


class Supervised:
    """For embedding in an onsite host only. Never constructed from CLI input."""
    mode = "live"

    def __init__(self, controller, supervisor, base, bbox=None):
        self.bbox = bbox
        self.controller, self.supervisor, self.base = controller, supervisor, base
        for method in ("measure_scene", "approve_action", "stop", "verify_action"):
            if not callable(getattr(supervisor, method, None)):
                raise ValueError(f"Missing live interlock: {method}")

    def capture(self, turn):
        for attempt in range(3):
            self.supervisor.check_cancelled()
            status = self.supervisor.require_stationary(self.supervisor.health())
            try:
                obs = self.controller.capture_step_observation("observation", output_root=turn)
                scene = self.supervisor.measure_scene(obs, status)
                break
            except ObservationMissing as exc:
                self.supervisor.record("observation_missing", attempt=attempt+1, reason=str(exc))
                if attempt == 2:
                    raise
                source = turn/"observation"
                if source.exists():
                    source.rename(turn/f"missing-{attempt}")
        if not isinstance(scene.get("obstacles_xyr_top_m"), list):
            raise RuntimeError("Missing measured obstacle list")
        save(Path(obs["step_dir"])/"scene.json", scene)
        context, image = observe(Path(obs["step_dir"]), self.base, scene, self.bbox,
                                 calibration=self.controller.mapper.calib_dir)
        self.bbox = None
        context["robot_status"] = status
        return context, image

    def apply(self, context, a):
        cmd = a["cmd"]
        if cmd == "stop":
            return dict(status="stop_requested")
        if cmd == "observe":
            self.bbox = a.get("bbox")
            return dict(status="refresh")
        self.supervisor.require_stationary(self.supervisor.health())
        if self.supervisor.approve_action(context, a) is not True:
            return dict(status="rejected", reason="Live interlock denied action")
        if cmd == "pose":
            updated = pose_context(context, a)
            plan = pose_plan(a, context)
            if not updated.get("carried"):
                check = check_real(updated, plan)
                if not check["passed"]:
                    return dict(status="rejected", check=check)
            result = move_segment(self.controller, updated, plan, supervisor=self.supervisor)
        else:
            result = self.supervisor.execute_auxiliary(context, a)
        if self.supervisor.verify_action(context, a, result) is not True:
            raise RuntimeError("Action feedback not verified")
        if cmd in ("drive", "open", "pose") and isinstance(result.get("replan_reason"), str):
            self.supervisor.require_resolved_release()
            self.supervisor.stop()
            self.supervisor.invalidate_survey()
            self.supervisor.bottle = None
            self.supervisor.record("endpoint_replan", level="warning", action=a, feedback=result)
            return dict(status="replan_required", reason=result["replan_reason"], feedback=result)
        return dict(status="feedback_verified", feedback=result)


def serve(backend, out, prompt, input_stream, output_stream):
    """One observation per turn. Never replay an accepted request or infer success from EOF."""
    live = backend.mode == "live"
    tags = set()
    last = None

    def emit(event, **fields):
        row = dict(time=time.time(), event=event, mode=backend.mode, **fields)
        with (out/"execution.jsonl").open("a", encoding="utf8") as log:
            log.write(dump(row)+"\n")
        print(dump(row), file=output_stream, flush=True)

    try:
        if out is None:
            out = new_run(backend.base["target"])
        if not live:
            prompt = "当前仅做离线验证。禁止连接真机、向真机下发动作或把历史图片当作实时反馈。\n\n" + prompt
        (out/"task.md").write_text(prompt, encoding="utf8")
        while True:
            folder = out/f"turn-{len(tags):04d}"
            if folder.exists():
                raise FileExistsError(folder)
            captured = backend.capture(folder)
            if captured is None:
                emit("end_of_replay")
                return 0
            c, jpeg = captured
            folder.mkdir(exist_ok=True)
            if jpeg:
                (folder/"target.jpg").write_bytes(jpeg)
            req = dict(provider="gpt", mode="agent", request_id=secrets.token_hex(16),
                       environment=backend.mode, context=c, previous=last,
                       task_file=str((out/"task.md").resolve()), commands=FIELDS,
                       instruction="Read task.md and the latest observation. Return ONE JSON line with request_id, cmd, tag and command fields. Never infer motion from replay.")
            save(folder/"request.json", req)
            emit("ready", request_id=req["request_id"], request=str((folder/"request.json").resolve()))
            while True:
                if live and input_stream is sys.stdin and input_stream.isatty():
                    while not select.select([input_stream], [], [], .5)[0]:
                        backend.supervisor.read()
                line = input_stream.readline()
                if not line:
                    emit("disconnected")
                    return 0
                try:
                    a = action(json.loads(line), req, tags)
                    if live and a["cmd"] == "finish" and backend.supervisor.payload:
                        raise ValueError("Still holding bottle. Use hold and keep the session open.")
                    break
                except (ValueError, OverflowError) as exc:
                    emit("invalid", reason=str(exc), request_id=req["request_id"])
            tags.add(a["tag"])
            emit("request", command=a)
            if a["cmd"] == "finish":
                result = dict(status="session_ended")
            else:
                try:
                    result = backend.apply(c, a)
                except Blocked as exc:
                    if live:
                        backend.supervisor.stop()
                    result = dict(status="rejected", reason=str(exc))
            last = dict(command=a, result=result, executed=live and result["status"] in
                        ("feedback_verified", "replan_required"))
            save(folder/"result.json", last)
            save(out/"result.json", last)
            emit("feedback", **last)
            if a["cmd"] in ("stop", "finish") or backend.mode == "simulation":
                return int(result["status"] in ("unsupported", "rejected"))
    except BaseException as exc:
        if out is not None:
            emit("error", reason=str(exc))
        raise
    finally:
        if live:
            backend.supervisor.stop()
