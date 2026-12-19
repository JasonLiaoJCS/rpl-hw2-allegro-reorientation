"""Verify the frozen DAgger actor transfer and the exploration reset."""
from pathlib import Path
import unittest

from rsl_rl.algorithms import PPO
from tensordict import TensorDict
import torch

from hw2_dexhand.eval.config import compose_student
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import make_actor
from hw2_dexhand.student.warm_ppo import WarmStartPPO, load_imitation_actor, set_exploration_std

ROOT = Path(__file__).resolve().parents[1]


class WarmPPOTests(unittest.TestCase):
    def test_actor_transfer_preserves_every_tensor_before_noise_reset(self):
        config = compose_student(parse_cell("so3_absolute/ball"), ROOT / "configs/selected/il_ball_v2_dagger_raw.yaml")
        payload = torch.load(ROOT / "models/il_ball_v2_dagger_raw_s1.pt", map_location="cpu", weights_only=True)
        learner = PPO.__new__(PPO)
        obs = TensorDict({"policy": torch.zeros(2, 115)}, batch_size=[2])
        learner.actor = make_actor(config, obs, "cpu")
        load_imitation_actor(learner, payload)
        before = {key: value.clone() for key,value in learner.actor.state_dict().items()}
        for key, value in payload["actor_state_dict"].items():
            self.assertTrue(torch.equal(value, before[key]), key)
        set_exploration_std(learner.actor, .25)
        after = learner.actor.state_dict()
        for key, value in before.items():
            if key == "distribution.std_param":
                self.assertTrue(torch.equal(after[key], torch.full_like(value, .25)))
            else:
                self.assertTrue(torch.equal(after[key], value), key)

    def test_frozen_imitation_normalizer_does_not_freeze_ppo_actor(self):
        cfg = compose_student(parse_cell("so3_absolute/ball"), ROOT / "configs/selected/il_ball_v2_dagger_raw.yaml")
        obs = TensorDict({"policy": torch.zeros(2, 115)}, batch_size=[2])
        learner = WarmStartPPO.__new__(WarmStartPPO)
        learner.actor = make_actor(cfg, obs, "cpu")
        learner.actor_trainable = [param.requires_grad for param in learner.actor.parameters()]
        learner.warmup_iterations = 10
        learner.original_schedule = "adaptive"
        learner.freeze_imitation_normalizer = True
        learner.completed_updates = 9
        learner._apply_warmup()
        self.assertFalse(any(param.requires_grad for param in learner.actor.parameters()))
        learner.completed_updates = 10
        learner._apply_warmup()
        self.assertTrue(learner.actor.training)
        self.assertFalse(learner.actor.obs_normalizer.training)
        self.assertTrue(all(param.requires_grad for param in learner.actor.parameters()))
        self.assertEqual(learner.schedule, "adaptive")

    def test_learning_rate_cap_preserves_critic_rate_after_adaptive_reset(self):
        learner = WarmStartPPO.__new__(WarmStartPPO)
        learner.actor = torch.nn.Linear(2, 1)
        learner.critic = torch.nn.Linear(2, 1)
        learner.optimizer = torch.optim.Adam(
            [*learner.actor.parameters(), *learner.critic.parameters()], lr=5e-4
        )
        learner.actor_learning_rate_cap = 3e-6
        learner._configure_actor_rate_cap()
        for group in learner.optimizer.param_groups:
            group["lr"] = 2e-4
        x = torch.ones(1, 2)
        (learner.actor(x).sum() + learner.critic(x).sum()).backward()
        learner.optimizer.step()
        self.assertEqual(learner.optimizer.param_groups[0]["lr"], 2e-4)
        self.assertEqual(learner.optimizer.param_groups[1]["lr"], 3e-6)
