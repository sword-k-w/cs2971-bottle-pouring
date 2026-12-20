"""Offline acceptance tests. Run from the repository root."""
from dataclasses import replace
from itertools import repeat
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from controller.adapters.stage import StageSession
from controller.examples.module_fixtures import TASK, action, prepare_reset
from controller.models import MockProvider, ModelTimeout
from robot.mock import MockRobot
from robot.trajectory import CartesianPoint, CartesianTrajectory

from ..navigation.navigation import DepthView
from .cycle import GraspBackend, ReturnPlan
from .demo import build_controller, mock_transfer, propose


class StagedTests(unittest.TestCase):
    def test_task(self):
        actions = []
        runtime = MockRobot(on_dispatch=actions.append)
        t = mock_transfer()
        result = build_controller(runtime, t).run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.reset.success)
        self.assertEqual(runtime.phase, "finished")
        self.assertEqual(t.plan.hold_frame, result.ready.robot.observation_id)
        self.assertEqual(len({c.request_id for c in actions}), len(actions))
        self.assertEqual({c.phase for c in actions}, {"grasp", "pour", "reset"})
        self.assertTrue(all(c.handoff_id == result.ready.robot.handoff_id for c in actions
                            if c.phase == "reset"))
        requests = t.model.requests
        turns = [json.loads(r.prompt) for r in requests]
        self.assertEqual(len({r.session_id for r in requests}), 2)
        for phase in ("grasp", "reset"):
            selected = [r for r, req in zip(requests, turns) if req["phase"] == phase]
            self.assertEqual(len({r.session_id for r in selected}), 1)
        self.assertEqual(len({r["observation_id"] for r in turns}), len(turns))
        self.assertEqual([r["request_id"] for r in turns if r["allowed"][0] in
                          ("pose", "close", "open", "lift", "drive")],
                         [a.request_id for a in actions if a.phase != "pour"])
        self.assertEqual([r["step"] for r in turns].count("confirm_grip"), 2)
        for step in ("drive_destination", "drive_source"):
            drive = next(r for r in turns if r["step"] == step)
            state = drive["state"]
            self.assertAlmostEqual(state["lift_m"], .50)
            np.testing.assert_allclose(state["arms"][drive["arm"]]["xyz_m"], [.35, .15, 1.10])
        self.assertEqual(turns[-1]["step"], "verify_return")
        self.assertTrue(all(r.images for r in requests))
        np.testing.assert_allclose(t.perceive.at, t.plan.slot)

    def test_right_arm_with_adaptive_pour(self):
        def right(req):
            reply = propose(req)
            if reply["action"]["cmd"] == "pose":
                reply["action"]["arm"] = "right"
            return reply
        t = mock_transfer(model=MockProvider(repeat(right)), color="green")
        result = build_controller(MockRobot(), t).run(replace(TASK, color="green"), initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.ready.arm, "right")
        self.assertEqual(result.pour.attempts, 2)

    def test_transport_drift_prevents_drive_on_either_leg(self):
        for phase in ("grasp", "reset"):
            with self.subTest(phase=phase):
                class DriftRobot(MockRobot):
                    def _sample(self, grant, timeout_s):
                        state = super()._sample(grant, timeout_s)
                        if grant.phase == phase and state.lift.height_m == .50:
                            arm = state.arms["left"]
                            x, y, z = arm.tcp_pose.position_m
                            tcp = replace(arm.tcp_pose, position_m=(x, y, z+.02))
                            return replace(state, arms={**state.arms, "left": replace(arm, tcp_pose=tcp)})
                        return state

                transfer = mock_transfer()
                result = build_controller(DriftRobot(), transfer).run(TASK, initial_volume_ml=0)
                self.assertEqual(result.error, "transport_pose_changed")
                self.assertEqual(result.ready is not None, phase == "reset")
                turns = [json.loads(req.prompt) for req in transfer.model.requests]
                self.assertFalse(any(t["phase"] == phase and t["allowed"][0] == "drive" for t in turns))

    def test_invalid_first_request_no_dispatch(self):
        for reply in (ModelTimeout("timeout"), "{}", dict(request_id="old", action=dict(cmd="lift", height=.4))):
            with self.subTest(reply=reply):
                actions = []
                t = mock_transfer(model=MockProvider([reply]))
                runtime = MockRobot(on_dispatch=actions.append)
                result = build_controller(runtime, t).run(TASK, initial_volume_ml=0)
                self.assertIsNone(result.ready)
                self.assertEqual(actions, [])
                self.assertEqual(runtime.phase, "stopped")
                self.assertEqual(len(t.model.requests), 1)

    def test_wrong_arm_or_color_before_close(self):
        def wrong_arm(req):
            reply = propose(req)
            reply["action"]["arm"] = "right"
            return reply
        for color in ("red", "blue"):
            t = mock_transfer(model=MockProvider([propose, wrong_arm]), color=color)
            t.settings["grasp"]["arm"] = "left"
            d = MockRobot().grasp()
            with patch.object(d.gripper, "close") as close:
                result = t.grasp_factory(d).run(TASK, StageSession(d))
                self.assertFalse(result.success)
                close.assert_not_called()

    def test_failed_trial_no_handoff_or_open(self):
        def slip(req):
            reply = propose(req)
            if reply["action"]["cmd"] == "confirm_grip":
                reply["action"]["stable"] = False
            return reply
        t = mock_transfer(model=MockProvider(repeat(slip)))
        d = MockRobot().grasp()
        with patch.object(d.gripper, "open") as opened:
            result = t.grasp_factory(d).run(TASK, StageSession(d))
            self.assertFalse(result.success)
            self.assertIsNone(t.plan)
            opened.assert_not_called()
        self.assertEqual(d.gripper.get_state("left").contact, "CANDIDATE")

    def test_fingers_lift_without_bottle(self):
        t = mock_transfer()
        perceive = t.perceive
        def read(obs, color, support, payload, **kwargs):
            scene = perceive(obs, color, support, payload, **kwargs)
            if payload:
                return replace(scene, bottle=dict(scene.bottle, top_z_m=.88))
            return scene
        t.perceive = read
        d = MockRobot().grasp()
        result = t.grasp_factory(d).run(TASK, StageSession(d))
        self.assertEqual(result.error, "trial_lift_unconfirmed")
        self.assertEqual(json.loads(t.model.requests[-1].prompt)["step"], "trial_lift")

    def test_replaced_capture_while_planning(self):
        actions = []
        d = MockRobot(on_dispatch=actions.append).grasp()
        def respond(req):
            d.get_observation(required=(), timeout_s=1)
            return propose(req)
        t = mock_transfer(model=MockProvider([respond]))
        result = t.grasp_factory(d).run(TASK, StageSession(d))
        self.assertFalse(result.success)
        self.assertEqual(actions, [])

    def test_post_hold_evidence(self):
        for fault in ("missing_once", "missing", "wrong_frame", "wrong_color"):
            with self.subTest(fault=fault):
                t = mock_transfer()
                perceive = t.perceive
                attempts = []
                def read(obs, *args, **kwargs):
                    scene = perceive(obs, *args, **kwargs)
                    if t.model.requests and json.loads(t.model.requests[-1].prompt)["step"] == "hold":
                        attempts.append(obs.observation_id)
                        if fault == "wrong_frame":
                            return replace(scene, observation_id="other")
                        if fault == "wrong_color":
                            return replace(scene, bottle=dict(scene.bottle, color="yellow"))
                        if fault == "missing" or len(attempts) == 1:
                            return replace(scene, points=scene.points[:-3])
                    return scene
                t.perceive = read
                d = MockRobot().grasp()
                with patch.object(d.base, "stop", wraps=d.base.stop) as stop:
                    report = GraspBackend(d, t).grasp_and_transfer(TASK.color, StageSession(d))
                    stop.assert_called_once()
                if fault == "missing_once":
                    self.assertEqual(len(attempts), 2)
                    self.assertEqual(report["measurements"]["observation_id"], attempts[-1])
                    self.assertNotIn(report["hold_observation_id"], attempts)
                else:
                    self.assertIn("error", report)
                    self.assertEqual(len(attempts), 3 if fault == "missing" else 1)
                self.assertEqual(sum(json.loads(r.prompt)["step"] == "hold" for r in t.model.requests), 1)

    def reset_case(self):
        runtime, devices, ready = prepare_reset()
        t = mock_transfer(destination=0.)
        t.plan = ReturnPlan(runtime.session_id, ready.robot.observation_id, (.55, .08, .76), .2)
        return runtime, devices, ready, t

    def test_independent_reset(self):
        runtime, d, ready, t = self.reset_case()
        result = t.reset_factory(d, ready).run(StageSession(d))
        self.assertTrue(result.success, result.error)
        runtime.finish()
        self.assertEqual(runtime.phase, "finished")

    def test_reject_reset_without_release(self):
        for fault in ("wrong_hand", "moved", "tilted", "lost", "outside", "occupied", "no_support",
                      "old_frame", "bad_binding"):
            with self.subTest(fault=fault):
                runtime, d, ready, t = self.reset_case()
                if fault in ("tilted", "moved"):
                    start = d.arm.get_state("left").tcp_pose
                    goal = (replace(start, quaternion_xyzw=(.6, 0., 0., .8)) if fault == "tilted"
                            else replace(start, position_m=(.6, .1, .92)))
                    path = CartesianTrajectory("left", (CartesianPoint(0, start), CartesianPoint(1, goal)))
                    self.assertEqual(d.arm.execute_trajectory(path, context=action(d)).status, "SUCCEEDED")
                if fault == "lost":
                    d.gripper.open("left", .8, context=action(d))
                if fault == "wrong_hand":
                    ready = replace(ready, arm="right")
                if fault == "outside":
                    t.plan = replace(t.plan, slot=(.8, .08, .76))
                if fault == "occupied":
                    t.perceive.points = np.vstack([t.perceive.points, [.55, .08, .82]])
                if fault == "no_support":
                    t.perceive.points = t.perceive.points[4:]
                if fault == "old_frame":
                    t.plan = replace(t.plan, hold_frame="old")
                if fault == "bad_binding":
                    ready = replace(ready, robot=replace(ready.robot, handoff_id="other"))
                with patch.object(d.gripper, "open") as opened:
                    result = t.reset_factory(d, ready).run(StageSession(d))
                    self.assertFalse(result.success)
                    opened.assert_not_called()

    def test_sparse_depth_requires_two_distinct_background_frames(self):
        for third in (900, 901):
            with self.subTest(third=third):
                _, d, ready, t = self.reset_case()
                perceive = t.perceive
                depths = iter([820, 900, third])
                camera = np.eye(4)
                camera[:2, 3] = [.55, .08]
                mapper = SimpleNamespace(K_depth=np.array([[100., 0, 3], [0, 100., 3], [0, 0, 1]]),
                                         D_depth=np.zeros(5))
                def read(obs, color, support, payload, **kwargs):
                    scene = perceive(obs, color, support, payload, **kwargs)
                    if support is not None:
                        return scene
                    z = next(depths, None)
                    if z is None:
                        return scene
                    points = scene.points
                    if z == 820:
                        points = np.vstack([points, [.55, .08, .82]])
                    view = DepthView(points, np.full((7, 7), z, np.uint16), camera)
                    return replace(scene, view=view, points=points, mapper=mapper)
                t.perceive = read
                with patch.object(d.gripper, "open", wraps=d.gripper.open) as opened:
                    result = t.reset_factory(d, ready).run(StageSession(d))
                    self.assertEqual(result.success, third == 901, result.error)
                    self.assertEqual(opened.call_count, int(third == 901))

    def test_final_observation_required_after_release(self):
        _, d, ready, t = self.reset_case()
        perceive = t.perceive
        def read(obs, color, support, payload, **kwargs):
            scene = perceive(obs, color, support, payload, **kwargs)
            return scene if payload else replace(scene, bottle=None)
        t.perceive = read
        with patch.object(d.gripper, "open", wraps=d.gripper.open) as opened:
            result = t.reset_factory(d, ready).run(StageSession(d))
            self.assertFalse(result.success)
            opened.assert_called_once()
