"""PPO with optional actor-only initialization and a matched critic warmup."""
import hashlib
import math
from pathlib import Path

from rsl_rl.algorithms import PPO
import torch


def load_imitation_actor(algorithm, payload):
    """Load the imitation actor and its normalizer without carrying its counters."""
    PPO.load(algorithm, payload, {"actor": True}, strict=True)
    loaded = algorithm.actor.state_dict()
    expected = payload["actor_state_dict"]
    if loaded.keys() != expected.keys() or any(
        not torch.equal(value.detach().cpu(), expected[key].detach().cpu())
        for key, value in loaded.items()
    ):
        raise ValueError("The imitation actor did not load exactly")


def set_exploration_std(actor, std):
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Exploration std must be positive and finite")
    distribution = actor.distribution
    with torch.no_grad():
        if hasattr(distribution, "log_std_param"):
            distribution.log_std_param.fill_(math.log(std))
        elif hasattr(distribution, "std_param"):
            distribution.std_param.fill_(std)
        else:
            raise ValueError("Expected the RSL-RL Gaussian distribution")


class WarmStartPPO(PPO):
    """Run normal PPO after a fixed number of critic-only updates."""

    def __init__(self, *args, imitation_checkpoint=None, warmup_iterations=10, initial_std=.25,
                 freeze_imitation_normalizer=False, actor_learning_rate_cap=None, **kwargs):
        if not isinstance(warmup_iterations, int) or warmup_iterations < 0:
            raise ValueError("warmup_iterations must be a nonnegative integer")
        super().__init__(*args, **kwargs)
        self.warmup_iterations = warmup_iterations
        self.completed_updates = 0
        self.original_schedule = self.schedule
        self.actor_trainable = [param.requires_grad for param in self.actor.parameters()]
        if freeze_imitation_normalizer and not imitation_checkpoint:
            raise ValueError("Freezing the imitation normalizer requires an imitation checkpoint")
        self.freeze_imitation_normalizer = freeze_imitation_normalizer
        self.actor_learning_rate_cap = actor_learning_rate_cap
        if actor_learning_rate_cap is not None:
            if not math.isfinite(actor_learning_rate_cap) or actor_learning_rate_cap <= 0:
                raise ValueError("Actor learning-rate cap must be positive and finite")
            self._configure_actor_rate_cap()
        if imitation_checkpoint:
            path = Path(imitation_checkpoint)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            load_imitation_actor(self, payload)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"Imitation actor loaded exactly before exploration reset: {path} sha256={digest}", flush=True)
        set_exploration_std(self.actor, initial_std)
        self._apply_warmup()

    def _configure_actor_rate_cap(self):
        actor_params = list(self.actor.parameters())
        actor_ids = {id(param) for param in actor_params}
        if actor_ids.intersection(id(param) for param in self.critic.parameters()):
            raise ValueError("Separate actor learning rate requires unshared parameters")
        if len(self.optimizer.param_groups) != 1:
            raise ValueError("Expected one initial PPO optimizer group")
        group = self.optimizer.param_groups[0]
        group["params"] = [param for param in group["params"] if id(param) not in actor_ids]
        self.optimizer.add_param_group({"params": actor_params, "hw2_actor": True})
        self.optimizer.register_step_pre_hook(self._cap_actor_step)

    def _cap_actor_step(self, optimizer, args, kwargs):
        # RSL-RL sets every group's adaptive rate before optimizer.step().
        for group in optimizer.param_groups:
            if group.get("hw2_actor"):
                group["lr"] = min(group["lr"], self.actor_learning_rate_cap)

    def _apply_warmup(self):
        frozen = self.completed_updates < self.warmup_iterations
        for param, originally_trainable in zip(self.actor.parameters(), self.actor_trainable, strict=True):
            param.requires_grad_(originally_trainable and not frozen)
        # EmpiricalNormalization does not update in evaluation mode. Stochastic
        # actions are still requested explicitly by PPO during rollout.
        self.actor.train(not frozen)
        if self.freeze_imitation_normalizer:
            self.actor.obs_normalizer.eval()
        self.schedule = "fixed" if frozen else self.original_schedule

    def train_mode(self):
        super().train_mode()
        self._apply_warmup()

    def update(self):
        result = super().update()
        if self.actor_learning_rate_cap is not None:
            result["actor_learning_rate"] = next(group["lr"] for group in self.optimizer.param_groups
                                                 if group.get("hw2_actor"))
        self.completed_updates += 1
        if self.completed_updates == self.warmup_iterations:
            self._apply_warmup()
        return result

    def save(self):
        payload = super().save()
        payload["hw2_critic_warmup"] = {
            "iterations": self.warmup_iterations,
            "completed_updates": self.completed_updates,
            "freeze_imitation_normalizer": self.freeze_imitation_normalizer,
            "actor_learning_rate_cap": self.actor_learning_rate_cap,
        }
        return payload

    def load(self, loaded_dict, load_cfg, strict):
        restore_iteration = load_cfg is None or load_cfg.get("iteration", False)
        if restore_iteration:
            state = loaded_dict.get("hw2_critic_warmup")
            if not state or state["iterations"] != self.warmup_iterations or state["completed_updates"] < 0:
                raise ValueError("Expected a PPO checkpoint with matching critic warmup state")
            if (state.get("freeze_imitation_normalizer", False) != self.freeze_imitation_normalizer
                    or state.get("actor_learning_rate_cap") != self.actor_learning_rate_cap):
                raise ValueError("Expected matching PPO actor preservation settings")
        loaded_iteration = super().load(loaded_dict, load_cfg, strict)
        if restore_iteration:
            self.completed_updates = state["completed_updates"]
            self._apply_warmup()
        return loaded_iteration
