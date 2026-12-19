import unittest

import torch

from hw2_dexhand.student.object_balanced_ppo import ObjectBalancedPPO, object_weights


class ObjectBalancedPPOTests(unittest.TestCase):
    def test_weights_are_uniform_for_equal_rewards(self):
        torch.testing.assert_close(object_weights(torch.ones(3)), torch.ones(3))
        torch.testing.assert_close(object_weights(torch.zeros(3)), torch.ones(3))

    def test_weaker_objects_receive_more_weight_and_extremes_are_bounded(self):
        weights = object_weights(torch.tensor([3., 1., 2.]))
        self.assertLess(weights[0], weights[2])
        self.assertLess(weights[2], weights[1])
        self.assertTrue(((weights >= .5) & (weights <= 2.)).all())

    def test_weighting_changes_advantages_and_preserves_value_targets(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        class Storage:
            observations = {"critic": torch.zeros(2, 3, 116)}
            observations["critic"][..., -7:-4] = torch.eye(3)
            returns = torch.ones(2, 3, 1)
            advantages = torch.tensor([[[1.], [-1.], [.5]], [[.5], [.4], [-.3]]])

        class Instance(ObjectBalancedPPO):
            def __init__(self):
                self.storage = Storage()
                self.raw_rewards = torch.tensor([[[3.], [1.], [2.]], [[3.], [1.], [2.]]])
                self.object_reward_ema = None

        algo = Instance()
        baseline_adv = algo.storage.advantages.clone()
        baseline_return = algo.storage.returns.clone()
        with patch("rsl_rl.algorithms.PPO.compute_returns"):
            algo.compute_returns(SimpleNamespace())
        torch.testing.assert_close(algo.storage.returns, baseline_return)
        torch.testing.assert_close(algo.storage.advantages, baseline_adv * algo.weights.reshape(1, 3, 1))


if __name__ == "__main__":
    unittest.main()
