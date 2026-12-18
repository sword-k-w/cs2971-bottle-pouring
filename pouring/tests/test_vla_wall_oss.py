import unittest
from dataclasses import replace
from unittest.mock import Mock

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.types import Task
from pouring.integration import AlignmentRequest
from pouring.vla_wall_oss import WallOssError, WallOssVlaBackend


class FakePredictor:
    def __init__(self, response):
        self.response = response
        self.payloads = []

    def predict(self, payload):
        self.payloads.append(payload)
        return self.response


def observation():
    return {
        "observation": {
            "images": {"front": b"jpg", "left_wrist": b"jpg", "right_wrist": b"jpg"},
            "state": {
                "left_ee": {
                    "position": [0.3, 0.2, 0.4],
                    "rotation_rpy": [0.1, 0.2, 0.3],
                    "gripper": 0.4,
                },
                "right_ee": {
                    "position": [0.3, -0.2, 0.4],
                    "rotation_rpy": [-0.1, 0.2, -0.3],
                    "gripper": 0.5,
                },
            },
        }
    }


def response():
    actions = {}
    for arm, y in (("left_ee", 0.2), ("right_ee", -0.2)):
        actions[arm] = {
            "position": [[0.4, y, 0.4] for _ in range(32)],
            "rotation_rpy": [[1.0, 1.0, 1.0] for _ in range(32)],
            "gripper": [1.0] * 32,
        }
    return {"embodiment": "quanta_x1_pro/gripper-g", "actions": actions}


class WallOssBackendTests(unittest.TestCase):
    def setUp(self):
        task = Task("blue", 40.0)
        session = DemoSession()
        result = DemoGrasp().run(task, session)
        self.ready = result.ready
        assert self.ready is not None
        self.request = AlignmentRequest(self.ready, 3.0, -1.0, 3.0, "Do not pour")

    def test_builds_official_payload_and_constrains_execution(self):
        predictor = FakePredictor(response())
        executed = []
        backend = WallOssVlaBackend(
            predictor, observation, lambda chunk: executed.append(chunk) or True,
            execute_steps=2,
        )

        self.assertTrue(backend.adjust_pour_pose(request=self.request))

        payload = predictor.payloads[0]
        self.assertEqual(payload["instruction"], "Do not pour")
        self.assertEqual(payload["normalization"], "provided")
        self.assertEqual(
            payload["return_body"],
            {"car_pose": False, "head_pose": False, "lift": False},
        )
        chunk = executed[0]["actions"]
        self.assertAlmostEqual(chunk["left_ee"]["position"][0][0], 0.303)
        self.assertEqual(chunk["left_ee"]["gripper"], [0.4, 0.4])
        self.assertEqual(chunk["right_ee"]["rotation_rpy"], [[-0.1, 0.2, -0.3]] * 2)
        self.assertEqual(chunk["right_ee"]["position"], [[0.3, -0.2, 0.4]] * 2)

    def test_dynamically_selects_right_holding_arm(self):
        predictor = FakePredictor(response())
        executed = []
        backend = WallOssVlaBackend(
            predictor, observation, lambda chunk: executed.append(chunk) or True,
            execute_steps=2,
        )
        right_request = replace(self.request, ready=replace(self.ready, arm="right"))

        self.assertTrue(backend.adjust_pour_pose(request=right_request))

        chunk = executed[0]["actions"]
        self.assertEqual(chunk["left_ee"]["position"], [[0.3, 0.2, 0.4]] * 2)
        self.assertAlmostEqual(chunk["right_ee"]["position"][0][0], 0.303)
        self.assertEqual(chunk["right_ee"]["gripper"], [0.5, 0.5])

    def test_invalid_observation_never_calls_model(self):
        predictor = FakePredictor(response())
        bad = observation()
        del bad["observation"]["images"]["front"]
        backend = WallOssVlaBackend(predictor, lambda: bad, lambda _: True)
        with self.assertRaises(WallOssError):
            backend.adjust_pour_pose(request=self.request)
        self.assertEqual(predictor.payloads, [])

    def test_model_failure_never_executes(self):
        predictor = FakePredictor({"embodiment": "wrong", "actions": {}})
        execute = Mock()
        backend = WallOssVlaBackend(predictor, observation, execute)
        with self.assertRaises(WallOssError):
            backend.adjust_pour_pose(request=self.request)
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
