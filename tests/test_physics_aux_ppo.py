import unittest

import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from hw2_dexhand.student.physics_aux_ppo import PhysicsAuxPPO, STATE_KEY, physics_targets, validate_training_observations


class PhysicsAuxPPOTests(unittest.TestCase):
    def setUp(self):
        self.obs = TensorDict({"actor": torch.randn(4, 354), "critic": torch.randn(4, 360)}, [4])
        self.obs["critic"][:, -6:] = torch.tensor([1.2, .7, -.005, .002, .004, 1.1])
        self.groups = {"actor": ["actor"], "critic": ["critic"]}

    def build(self, cls):
        actor = MLPModel(self.obs, self.groups, "actor", 16, hidden_dims=[256, 128], activation="elu",
                         distribution_cfg={"class_name": "rsl_rl.modules.distribution.GaussianDistribution",
                                           "init_std": 1.0, "std_type": "scalar"})
        critic = MLPModel(self.obs, self.groups, "critic", 1, hidden_dims=[256, 128], activation="elu")
        storage = RolloutStorage("rl", 4, 2, self.obs, [16], "cpu")
        return cls(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, device="cpu")

    def update(self, algorithm):
        for _ in range(2):
            algorithm.act(self.obs)
            algorithm.process_env_step(self.obs, torch.ones(4), torch.zeros(4), {})
        algorithm.compute_returns(self.obs)
        return algorithm.update()

    def test_nominal_center_and_range_guard(self):
        validate_training_observations(self.obs)
        centered = physics_targets(torch.tensor([[1., 1., 0., 0., 0., 1.]]))
        torch.testing.assert_close(centered, torch.zeros_like(centered))
        self.obs["critic"][0, -6] = 1.75
        with self.assertRaisesRegex(ValueError, "training range"):
            validate_training_observations(self.obs)

    def test_resume_stock_update_and_load_actor_without_auxiliary(self):
        stock = self.build(PPO)
        self.update(stock)
        before = stock.save()
        aux = self.build(PhysicsAuxPPO)
        aux.load(before, None, True)
        self.assertEqual(torch.count_nonzero(aux.physics_head.weight), 0)
        torch.testing.assert_close(aux.actor(self.obs), stock.actor(self.obs))
        stats = self.update(aux)
        self.assertEqual(stats["physics_aux_batches"], 2)
        self.assertGreater(stats["physics_aux_mse"], 0)
        self.assertGreater(torch.count_nonzero(aux.physics_head.weight), 0)
        payload = aux.save()
        self.assertEqual(list(payload["actor_state_dict"]), list(before["actor_state_dict"]))
        self.assertNotIn(STATE_KEY, payload["actor_state_dict"])
        plain = self.build(PPO)
        plain.load(payload, {"actor": True}, True)
        torch.testing.assert_close(plain.actor(self.obs), aux.actor(self.obs))
        resumed = self.build(PhysicsAuxPPO)
        resumed.load(payload, None, True)
        torch.testing.assert_close(resumed.physics_head.weight, aux.physics_head.weight)


if __name__ == "__main__":
    unittest.main()
