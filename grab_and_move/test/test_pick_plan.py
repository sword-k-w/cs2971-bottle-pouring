"""只使用合成几何和本地回复，不需要相机、密钥或机器人。"""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from grab_and_move.pick_plan import Bottle, PlanError, Scene, plan_regrasp, plan_transfer
from grab_and_move.tools.preview_pick import mock_pose_planner, preview


def first(data):
    return {"choice": next(iter(data["choices"]))}


class PickPlanTest(TestCase):
    def setUp(self):
        self.bottle = Bottle("red", (0., .07, .015), .03, .18)
        self.scene = Scene(5, self.bottle, (), .18, .16, .05, (-.4, .4, -.4, .5))

    def test_two_stage_choices_and_absolute_heights(self):
        choose = Mock(side_effect=first)
        result = preview(choose, planner=mock_pose_planner)
        self.assertEqual(choose.call_count, 2)
        first_plan, second = result["transfer"], result["regrasp"]
        for plan in (first_plan, second):
            points = {s["action"]: s["tcp_m"] for s in plan["steps"]}
            x, y, h = points["approach"]
            self.assertEqual(points["trial"], (x, y, h+.02))
            self.assertEqual(points["lift"], (x, y, h+.10))
        actions = [s["action"] for s in first_plan["steps"]]
        self.assertEqual(actions[-4:], ["verify_support", "open", "retreat", "reobserve"])
        self.assertGreater(first_plan["option"]["pitch_down_deg"], 0)
        self.assertEqual(second["option"]["pitch_down_deg"], 0)
        self.assertEqual(points["pregrasp"][2], h)
        self.assertEqual(h, .06)
        self.assertEqual(x, first_plan["option"]["landing_m"][0]+.003)
        self.assertEqual(y, first_plan["option"]["landing_m"][1])

    def test_rim_and_table_are_different_heights(self):
        plan = plan_transfer(self.scene, first, side="left")
        points = {s.action: s.tcp_m for s in plan.steps}
        self.assertAlmostEqual(points["translate"][2], .015+.09+.10)
        self.assertAlmostEqual(points["lower"][2], .09)
        self.assertGreater(points["retreat"][2], points["lower"][2])

    def test_clearance_to_surface_and_actual_landing(self):
        scene = replace(self.scene, table_bounds_m=(-.4, .4, -.4, .295))
        plan = plan_transfer(scene, first, side="left")
        x, y, z = plan.option.landing_m
        self.assertAlmostEqual(y-.16-.03, .07)
        measured = replace(self.bottle, bottom_m=(x, y-.001, z))
        with self.assertRaises(PlanError):
            plan_regrasp(plan, replace(scene, capture_seq=6, target=measured), first)

    def test_no_path_no_model_call(self):
        choose = Mock()
        for scene in (
            replace(self.scene, table_bounds_m=(-.4, .4, -.4, .28)),
            replace(self.scene, rim_z_m=.12),
            replace(self.scene, target=replace(self.bottle, bottom_m=(0., -.27, .015))),
            replace(self.scene, others=(Bottle("blue", (0., .14, .015), .03, .18),)),
        ):
            with self.subTest(scene=scene), self.assertRaises(PlanError):
                plan_transfer(scene, choose, side="left")
        choose.assert_not_called()

    def test_invalid_response(self):
        for reply in (None, {"choice": "none"}, {"choice": "4-0"}, {"choice": "5-0", "open": True}):
            with self.subTest(reply=reply), self.assertRaises(PlanError):
                plan_transfer(self.scene, lambda data: reply, side="left")

    def test_stale_frame_or_wrong_bottle(self):
        plan = plan_transfer(self.scene, first, side="left")
        measured = replace(self.bottle, bottom_m=plan.option.landing_m)
        for seq, target in ((5, measured), (6, replace(measured, color="blue")), (6, self.bottle)):
            with self.assertRaises(PlanError):
                plan_regrasp(plan, replace(self.scene, capture_seq=seq, target=target), first)
