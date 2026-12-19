"""Verify observation-only inverse dynamics pairs and the reset boundary."""
import unittest

import torch

from hw2_dexhand.student.bco import inverse_observations, state_pairs


class BehavioralCloningFromObservationTests(unittest.TestCase):
    def test_pairs_match_the_same_environment_and_exclude_resets(self):
        x = torch.arange(6).view(6, 1).expand(6, 115)
        actions = torch.arange(6).view(6, 1).expand(6, 16)
        current, following, labels, ids = state_pairs({
            "metadata": {"cell": "so3_absolute/ball", "expert_probability": 1.0, "steps": 3, "num_envs": 2},
            "observations": x, "actions": actions, "episode_ids": torch.tensor([0, 1, 0, 2, 0, 2]),
        })
        self.assertEqual(current[:, 0].tolist(), [0, 2, 3])
        self.assertEqual(following[:, 0].tolist(), [2, 4, 5])
        self.assertEqual(labels[:, 0].tolist(), [0, 2, 3])
        self.assertEqual(ids.tolist(), [0, 0, 2])

    def test_inverse_excludes_joint_commands_and_goal(self):
        original = torch.zeros(2, 115)
        modified = original.clone()
        modified[:, 48:96] = 50
        modified[:, 105:109] = 100
        baseline = inverse_observations(original, original)
        self.assertEqual(baseline.shape, (2, 126))
        self.assertTrue(torch.equal(inverse_observations(original, modified), baseline))
        modified[:, 0] = 1
        self.assertFalse(torch.equal(inverse_observations(original, modified), baseline))
