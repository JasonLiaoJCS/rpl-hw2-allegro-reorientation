"""State-only motion-prior reward for the P1 ball training recipe."""

import hashlib
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules.normalization import EmpiricalNormalization
from torch import nn
from torch.nn import functional as F

from hw2_dexhand.tasks.allegro_inhand.quaternion import (
    quat_canonicalize, quat_inv, quat_mul, quat_normalize,
)


FEATURE_WIDTH = 25
RELATIVE_PAIR_WIDTH = 41
RELATIVE_FORMAT = "hw2_motion_relative_pairs_v1"
GRADIENT_PENALTY_WEIGHT = 5.0
REWARD_WEIGHT = 0.1
STATE_KEY = "hw2_motion_prior"


def motion_features(q_normalized, pos_palm, quat_palm):
    """Hand pose, ball translation and the first two rotation matrix columns."""
    w, x, y, z = quat_normalize(quat_palm).unbind(-1)
    rotation = torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y),
        2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x),
    ), dim=-1)
    return torch.cat((q_normalized, pos_palm * 10, rotation), dim=-1)


def p1_critic_state(critic, palm_origin, world_from_palm, palm_quat):
    # P1 ball v3 critic: 48 q, 48 targets, 9 object pos, 4 goal quat,
    # 4 world object quat, 3 linear and 3 angular velocity. Histories are oldest first.
    if critic.shape[-1] != 119:
        raise ValueError("Motion prior requires the 119-column P1 ball v3 critic")
    pos_palm = (critic[..., 102:105] - palm_origin) @ world_from_palm
    quat_palm = quat_mul(quat_inv(palm_quat), critic[..., 109:113])
    return critic[..., 32:48], pos_palm, quat_palm


def p1_critic_features(critic, palm_origin, world_from_palm, palm_quat):
    return motion_features(*p1_critic_state(critic, palm_origin, world_from_palm, palm_quat))


def relative_motion_pair(before, after):
    """Use hand pose/change, palm-relative ball positions and the ball's local motion."""
    q0, pos0, rot0 = before
    q1, pos1, rot1 = after
    delta = quat_canonicalize(quat_normalize(quat_mul(rot1, quat_inv(rot0))))
    axis_sine = delta[..., 1:]
    # At exactly pi, either axis describes the same rotation. Fix its sign.
    dominant = axis_sine.gather(-1, axis_sine.abs().argmax(dim=-1, keepdim=True))
    axis_sine = torch.where((delta[..., :1] == 0) & (dominant < 0), -axis_sine, axis_sine)
    length = torch.linalg.vector_norm(axis_sine, dim=-1, keepdim=True)
    rotation = axis_sine * (2 * torch.atan2(length, delta[..., :1]) / length.clamp_min(1e-8))
    return torch.cat((q0, q1 - q0, pos0 * 10, pos1 * 10, rotation), dim=-1)


def expert_gradient_penalty(logits, expert_features):
    gradient, = torch.autograd.grad(logits.sum(), expert_features, create_graph=True)
    return gradient.square().sum(dim=-1).mean()


def motion_bonus(logits, task_rewards, done):
    """Bound each bonus by 10% of this batch's mean absolute task reward."""
    scale = task_rewards.detach().abs().mean()
    return REWARD_WEIGHT * scale * logits.sigmoid().masked_fill(done, 0)


class MotionPriorPPO(PPO):
    """Fit a discriminator to valid rollout and demonstration state pairs."""

    def __init__(self, *args, motion_dataset, motion_seed=1, motion_relative=False, **kwargs):
        super().__init__(*args, **kwargs)
        if (list(self.actor.obs_groups) != ["policy"] or list(self.critic.obs_groups) != ["critic"]
                or self.is_multi_gpu or self.rnd or self.symmetry):
            raise ValueError("Expected the single-device P1 ball v3 PPO recipe")
        self.motion_contract = {"sha256": hashlib.sha256(Path(motion_dataset).read_bytes()).hexdigest(),
                                "seed": motion_seed}
        self.motion_relative = motion_relative
        if motion_relative:
            self.motion_contract["relative"] = True
        width = RELATIVE_PAIR_WIDTH if motion_relative else 2 * FEATURE_WIDTH
        dataset = torch.load(motion_dataset, map_location="cpu", weights_only=True)
        expected_format = RELATIVE_FORMAT if motion_relative else "hw2_motion_pairs_v1"
        if dataset["format"] != expected_format:
            raise ValueError("Expected a prepared state-only motion dataset")
        pairs = dataset["pairs"]
        self.frame = tuple(dataset[key].float().to(self.device) for key in
                           ("palm_origin", "world_from_palm", "palm_quat"))
        if (pairs.ndim != 2 or pairs.shape[1] != width or not len(pairs)
                or tuple(x.shape for x in self.frame) != ((3,), (3, 3), (4,))
                or not all(torch.isfinite(x).all() for x in (pairs, *self.frame))):
            raise ValueError("Expected finite paired motion features and palm transform")
        self.expert_pairs = pairs.float().to(self.device)
        self.motion_normalizer = EmpiricalNormalization(width, eps=1e-3).to(self.device) if motion_relative else None
        with torch.random.fork_rng(devices=[]):
            self.discriminator = nn.Sequential(nn.Linear(width, 128), nn.ELU(),
                                               nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.discriminator[-1].weight)
        nn.init.zeros_(self.discriminator[-1].bias)
        self.discriminator.to(self.device)
        self.motion_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)
        self.motion_rng = torch.Generator(device=self.device).manual_seed(motion_seed)
        shape = self.storage.rewards.shape[:2]
        self.rollout_pairs = torch.empty((*shape, width), device=self.device)
        self.pair_valid = torch.empty(shape, dtype=torch.bool, device=self.device)
        self.bonus_mean = torch.empty(shape[0], device=self.device)
        self.previous_features = None
        print(f"Motion prior: {len(pairs)} state pairs, sha256={self.motion_contract['sha256']}", flush=True)

    def act(self, obs):
        if self.motion_relative:
            # The vec-env may reuse its backing observation buffers on step().
            self.previous_features = tuple(x.clone() for x in p1_critic_state(obs["critic"], *self.frame))
        else:
            self.previous_features = p1_critic_features(obs["critic"], *self.frame)
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras):
        if self.previous_features is None:
            raise RuntimeError("Motion prior needs the pre-step state from act()")
        index = self.storage.step
        valid = ~dones.reshape(-1).bool()
        # Done rows contain observations after automatic reset; never learn from that jump.
        if self.motion_relative:
            pairs = relative_motion_pair(self.previous_features, p1_critic_state(obs["critic"], *self.frame))
        else:
            after = p1_critic_features(obs["critic"], *self.frame)
            pairs = torch.cat((self.previous_features, after), dim=-1)
        self.previous_features = None
        self.rollout_pairs[index].copy_(pairs)
        self.pair_valid[index].copy_(valid)
        features = self.motion_normalizer(pairs) if self.motion_normalizer is not None else pairs
        logits = self.discriminator(features).squeeze(-1)
        bonus = motion_bonus(logits, rewards.reshape(-1), ~valid).view_as(rewards)
        self.bonus_mean[index] = bonus.mean()
        super().process_env_step(obs, rewards + bonus, dones, extras)

    def update(self):
        n = self.storage.step
        simulated = self.rollout_pairs[:n][self.pair_valid[:n]]
        result = super().update()
        losses, penalties = [], []
        if len(simulated):
            for _ in range(4):
                demo_ids = torch.randint(len(self.expert_pairs), (512,), device=self.device,
                                         generator=self.motion_rng)
                rollout_ids = torch.randint(len(simulated), (512,), device=self.device,
                                            generator=self.motion_rng)
                expert_features, rollout_features = self.expert_pairs[demo_ids], simulated[rollout_ids]
                if self.motion_normalizer is not None:
                    # Fit common moments on balanced expert and rollout minibatches.
                    with torch.no_grad():
                        self.motion_normalizer.update(torch.cat((expert_features, rollout_features)))
                    expert_features = self.motion_normalizer(expert_features).requires_grad_(True)
                    rollout_features = self.motion_normalizer(rollout_features)
                expert_logits = self.discriminator(expert_features)
                rollout_logits = self.discriminator(rollout_features)
                loss = (F.softplus(-expert_logits).mean() + F.softplus(rollout_logits).mean()) / 2
                losses.append(loss.detach())
                if self.motion_relative:
                    penalty = expert_gradient_penalty(expert_logits, expert_features)
                    penalties.append(penalty.detach())
                    loss = loss + GRADIENT_PENALTY_WEIGHT * penalty
                self.motion_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
                self.motion_optimizer.step()
        result |= {
            "motion_loss": torch.stack(losses).mean().item() if losses else 0.0,
            "motion_bonus": self.bonus_mean[:n].mean().item(),
            "motion_pairs": float(len(simulated)),
        }
        if self.motion_relative:
            result["motion_gradient_penalty"] = torch.stack(penalties).mean().item() if penalties else 0.0
        return result

    def save(self):
        state = super().save()
        state[STATE_KEY] = {"contract": self.motion_contract,
                            "discriminator": self.discriminator.state_dict(),
                            "optimizer": self.motion_optimizer.state_dict(),
                            "rng": self.motion_rng.get_state()}
        if self.motion_normalizer is not None:
            state[STATE_KEY]["normalizer"] = self.motion_normalizer.state_dict()
        return state

    def load(self, loaded_dict, load_cfg, strict):
        restore = load_cfg is None or load_cfg.get("optimizer", False)
        if restore:
            state = loaded_dict.get(STATE_KEY)
            if state is None or state["contract"] != self.motion_contract:
                raise ValueError("Motion prior resume requires the same prepared dataset and seed")
        iteration = super().load(loaded_dict, load_cfg, strict)
        if restore:
            self.discriminator.load_state_dict(state["discriminator"])
            self.motion_optimizer.load_state_dict(state["optimizer"])
            self.motion_rng.set_state(state["rng"].cpu())
            if self.motion_normalizer is not None:
                self.motion_normalizer.load_state_dict(state["normalizer"])
        return iteration
