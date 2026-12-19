"""Check that demonstration gradients join PPO before optimizer clipping."""
import unittest

import torch
from torch.nn import functional as F

from hw2_dexhand.student.demo_ppo import _AddDemonstrationLoss, demonstration_weight


class DemonstrationPPOTests(unittest.TestCase):
    def test_auxiliary_gradient_matches_an_explicit_joint_loss(self):
        network = torch.nn.Linear(2, 2)
        ppo_obs = torch.tensor([[.2, 1.0], [1.0, -.4]])
        demo_obs = torch.tensor([[1.0, .2], [-.5, 1.0]])
        target = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
        weight = .63
        params = tuple(network.parameters())

        def demo_loss():
            return F.mse_loss(network(demo_obs), target)

        ppo_mean = network(ppo_obs)
        combined = _AddDemonstrationLoss.apply(ppo_mean, demo_loss(), weight)
        self.assertTrue(torch.equal(combined, ppo_mean))
        actual = torch.autograd.grad(combined.square().sum(), params)
        expected = torch.autograd.grad(network(ppo_obs).square().sum() + weight * demo_loss(), params)
        ppo_only = torch.autograd.grad(network(ppo_obs).square().sum(), params)
        for observed, explicit, original in zip(actual, expected, ppo_only, strict=True):
            torch.testing.assert_close(observed, explicit)
            self.assertFalse(torch.allclose(observed, original))

    def test_schedule_starts_on_first_actor_update(self):
        for index, expected in [(0, 0.0), (9, 0.0), (10, 1.0), (11, .99), (12, .9801), (299, .99**289)]:
            self.assertAlmostEqual(demonstration_weight(index, 10, 1.0, .99), expected)
