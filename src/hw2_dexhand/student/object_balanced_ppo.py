"""Weight normalized PPO advantages by mixed-pool training reward."""
import torch
from rsl_rl.algorithms import PPO

EMA_DECAY = .9
STATE_KEY = "hw2_multi_object_reward_ema"


def object_weights(performance):
    mean = performance.mean()
    deficit = (mean - performance) / mean.abs().clamp_min(1e-6)
    return (3 * torch.softmax(3 * deficit, dim=0)).clamp(.5, 2.)


class ObjectBalancedPPO(PPO):
    """The value targets, actor inputs, and grading interface remain standard."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.normalize_advantage_per_mini_batch or self.is_multi_gpu
                or list(self.actor.obs_groups) != ["policy"]):
            raise ValueError("Expected a single-device P2 policy with rollout-level advantage normalization")
        self.raw_rewards = torch.empty_like(self.storage.rewards)
        self.object_reward_ema = None
        self.weights = None

    def process_env_step(self, obs, rewards, dones, extras):
        # Stock PPO bootstraps rewards at timeouts. Log the environment reward
        # before that adjustment so the EMA describes actual training feedback.
        self.raw_rewards[self.storage.step].copy_(rewards.reshape(-1, 1))
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        super().compute_returns(obs)
        critic = self.storage.observations["critic"]
        if critic.shape[-1] != 116:
            raise ValueError("Expected the P2 critic with 109 public values, 3 identity bits and 4 quaternion values")
        identity = critic[..., -7:-4]
        counts = identity.sum(dim=(0, 1))
        if not torch.all(counts > 0):
            raise ValueError("Training rollout must contain all three objects")
        performance = (identity * self.raw_rewards).sum(dim=(0, 1)) / counts
        if self.object_reward_ema is None:
            self.object_reward_ema = performance
        else:
            self.object_reward_ema = EMA_DECAY * self.object_reward_ema + (1 - EMA_DECAY) * performance
        self.weights = object_weights(self.object_reward_ema)
        sample_weight = (identity * self.weights).sum(dim=-1, keepdim=True)
        self.storage.advantages.mul_(sample_weight)

    def update(self):
        result = super().update()
        for i, name in enumerate(("ball", "cube", "cylinder")):
            result[f"object_weight_{name}"] = self.weights[i].item()
            result[f"object_reward_ema_{name}"] = self.object_reward_ema[i].item()
        return result

    def save(self):
        state = super().save()
        state[STATE_KEY] = self.object_reward_ema
        return state

    def load(self, loaded_dict, load_cfg, strict):
        if load_cfg is None or load_cfg.get("optimizer", False):
            ema = loaded_dict.get(STATE_KEY)
            self.object_reward_ema = ema.to(self.device) if ema is not None else None
        return super().load(loaded_dict, load_cfg, strict)
