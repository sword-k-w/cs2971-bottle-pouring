"""X1 execution and replay. Use --gpt for Python-managed Responses API planning."""
import argparse
import json
from pathlib import Path
import sys

import yaml

from perception.target_selector import HUES
from planners.base import vector
from .observations import load_sim
from .session import Replay, Simulation, serve

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/"configs/experiment.yaml"


def settings(config=DEFAULT, target=None):
    cfg = yaml.safe_load(config.read_text())
    expected = {"target": {"color"}, "grasp": {"arm", "regrasp_ratio"},
                "task": {"prompt_file", "placement_clearance_m", "cylinder_gap_m", "mouth_height_diff_m"}}
    if not isinstance(cfg, dict) or set(cfg) != expected.keys() or any(
            not isinstance(cfg[k], dict) or set(cfg[k]) != keys for k, keys in expected.items()):
        raise ValueError("Use the GPT-only schema in configs/experiment.yaml")
    color = target or cfg["target"]["color"]
    arm = cfg["grasp"]["arm"]
    ratio, = vector([cfg["grasp"]["regrasp_ratio"]], 1)
    task = cfg["task"]
    if color not in (*HUES, "manual") or arm not in ("left", "right", "auto"):
        raise ValueError("Invalid target or arm")
    if not 0 < ratio < 1 or min(vector([task[k] for k in (
            "placement_clearance_m", "cylinder_gap_m", "mouth_height_diff_m")], 3)) < 0:
        raise ValueError("Invalid task constraints")
    text = (ROOT/task["prompt_file"]).read_text()
    if not text.strip():
        raise ValueError("Empty prompt")
    base = dict(target=color, arm=arm, task=task, regrasp_ratio=ratio)
    return base, "本轮目标和约束（优先于文中默认示例）\n"+json.dumps(base, ensure_ascii=False)+"\n\n"+text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--target", choices=[*HUES, "manual"])
    p.add_argument("--output", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", metavar="HOST:PORT", help="Read-only X1 preflight unless --execute")
    p.add_argument("--execute", action="store_true", help="Enable supervised X1 actions with a checked site")
    p.add_argument("--site", type=Path, help="Current onsite conditions and measured limits")
    p.add_argument("--console-port", type=int, default=8088)
    p.add_argument("--wrist-audit", type=Path, help="Compare wrist candidates during read-only live preflight")
    source.add_argument("--observation", type=Path, nargs="+", help="ordered replay frames")
    source.add_argument("--geometry", type=Path, help="MuJoCo one-grasp check")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--scene", type=Path)
    p.add_argument("--table-z", type=float)
    p.add_argument("--support-z", type=float)
    p.add_argument("--bbox", nargs=4, type=int)
    p.add_argument("--gpt", action="store_true", help="Send task, observations and camera JPEGs to OpenAI for planning")
    p.add_argument("--target-ml", type=float, help="Shared Task target volume, no pouring")
    p.add_argument("--return-after-hold", action="store_true", help="Supervised round trip without pouring")
    a = p.parse_args(argv)
    if a.gpt and (a.geometry or (a.live and not (a.execute and a.site and a.target_ml is not None))):
        p.error("--gpt requires --observation or --live --execute --site --target-ml")
    if (a.return_after_hold or a.target_ml is not None) and not (a.gpt and a.live):
        p.error("--return-after-hold and --target-ml require --gpt --live")
    if a.wrist_audit and (not a.live or a.execute):
        p.error("--wrist-audit requires read-only --live")
    try:
        base, prompt = settings(a.config, a.target)
        if (base["target"] == "manual") != bool(a.bbox):
            p.error("Manual target requires --bbox and vice versa")
        if a.live:
            if a.output or a.scene or a.table_z is not None or a.support_z is not None:
                p.error("Live measurements come from --site and this session only")
            if a.gpt:
                from .gpt_control import run_gpt
                return run_gpt(a, base, prompt)
            from execution.live import launch
            return launch(a, base, prompt)
        if a.execute or a.site:
            p.error("--execute and --site are for --live only")
        if a.geometry:
            if any(x is not None for x in (a.scene, a.calibration, a.bbox, a.table_z, a.support_z)):
                p.error("Do not mix replay parameters and simulation")
            context = dict(base, stage="grasp", scene={})
            geometry = load_sim(a.geometry, context)
            backend = Simulation(context, geometry)
        else:
            scene = json.loads(a.scene.read_text()) if a.scene else {}
            if a.table_z is not None:
                scene["table_z_m"] = a.table_z
            if a.support_z is not None:
                scene["support_z_m"] = a.support_z
            backend = Replay(a.observation, base, scene, a.bbox, a.calibration)
        if a.output:
            a.output.mkdir(parents=True, exist_ok=False)
        if a.gpt:
            from .gpt_control import run_gpt
            return run_gpt(a, base, prompt, replay=backend)
        return serve(backend, a.output, prompt, sys.stdin, sys.stdout)
    except (ValueError, KeyError, OSError, ImportError, yaml.YAMLError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
