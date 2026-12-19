"""Training-only physics prediction on the final P3 actor representation."""
from contextlib import ExitStack
from copy import deepcopy
from math import sqrt

import torch
from rsl_rl.algorithms import PPO
from torch import nn

from hw2_dexhand.student.demo_ppo import _AddDemonstrationLoss as _AddLoss


LOW = (.5, .6, -.01, -.01, -.01, .7)
HIGH = (1.5, 1.4, .01, .01, .01, 1.3)
AUX_WEIGHT = .1
STATE_KEY = "hw2_physics_aux_head"


def physics_targets(critic):
    """Detach the last six values and standardize by official uniform ranges."""
    labels = critic[..., -6:].detach()
    low, high = labels.new_tensor(LOW), labels.new_tensor(HIGH)
    return (labels - (low + high) / 2) / ((high - low) / sqrt(12))


def validate_training_observations(observations):
    actor = observations["actor"]
    critic = observations["critic"]
    if actor.shape[-1] != 354 or critic.shape[-1] != 360:
        raise ValueError("Physics auxiliary PPO requires the packaged P3 actor/critic layout")
    values = critic[..., -6:]
    low, high = values.new_tensor(LOW), values.new_tensor(HIGH)
    if not torch.all((values >= low - 1e-6) & (values <= high + 1e-6)):
        raise ValueError("Physics auxiliary targets must be finite and in the official training range")


class PhysicsAuxPPO(PPO):
    """Attach 0.1 × physics MSE to each PPO minibatch, preserving actor format."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.actor.is_recurrent or self.critic.is_recurrent or self.symmetry or self.is_multi_gpu
                or list(self.actor.obs_groups) != ["actor"] or list(self.critic.obs_groups) != ["critic"]):
            raise ValueError("Expected a single-device feedforward P3 actor and separate critic")
        output = self.actor.mlp[-1]
        if not isinstance(output, nn.Linear) or output.in_features != 128:
            raise ValueError("Expected the 128-dimensional final hidden layer of P3 v3")
        # Keep the parent's random stream and start from the nominal prediction.
        with torch.random.fork_rng(devices=[]):
            self.physics_head = nn.Linear(output.in_features, 6, device="cpu")
        nn.init.zeros_(self.physics_head.weight)
        nn.init.zeros_(self.physics_head.bias)
        self.physics_head.to(self.device)
        self.optimizer.add_param_group({"params": self.physics_head.parameters()})

    def update(self):
        validate_training_observations(self.storage.observations)
        losses = []
        target = hidden = None

        def get_targets(_module, args):
            nonlocal target
            target = physics_targets(args[0]["critic"])

        def get_hidden(_module, args):
            nonlocal hidden
            hidden = args[0]

        def add_loss(_module, _args, mean):
            loss = nn.functional.mse_loss(self.physics_head(hidden), target)
            losses.append(loss.detach())
            # The same loss attachment used by demonstration-regularized PPO.
            # Gradients join PPO before its actor gradient clipping.
            return _AddLoss.apply(mean, loss, AUX_WEIGHT)

        with ExitStack() as hooks:
            hooks.enter_context(self.actor.register_forward_pre_hook(get_targets))
            hooks.enter_context(self.actor.mlp[-1].register_forward_pre_hook(get_hidden))
            hooks.enter_context(self.actor.mlp.register_forward_hook(add_loss))
            result = super().update()
        if len(losses) != self.num_learning_epochs * self.num_mini_batches:
            raise RuntimeError("Expected one physics loss for every PPO minibatch")
        return result | {"physics_aux_mse": torch.stack(losses).mean().item(),
                         "physics_aux_batches": float(len(losses)),
                         "physics_aux_weight": AUX_WEIGHT}

    def save(self):
        payload = super().save()
        payload[STATE_KEY] = self.physics_head.state_dict()
        return payload

    def load(self, loaded_dict, load_cfg, strict):
        restore_optimizer = load_cfg is None or load_cfg.get("optimizer", False)
        if restore_optimizer and STATE_KEY in loaded_dict:
            self.physics_head.load_state_dict(loaded_dict[STATE_KEY], strict=True)
        elif restore_optimizer:
            # Warm start from stock v3: preserve its actor/critic optimizer
            # moments and give the new head an empty optimizer group.
            old = deepcopy(loaded_dict["optimizer_state_dict"])
            current_groups = self.optimizer.state_dict()["param_groups"]
            if len(old["param_groups"]) != len(current_groups) - 1:
                raise ValueError("Expected an unmodified stock PPO optimizer in the parent checkpoint")
            old["param_groups"].append(dict(current_groups[-1], lr=old["param_groups"][0]["lr"]))
            loaded_dict = dict(loaded_dict, optimizer_state_dict=old)
        return super().load(loaded_dict, load_cfg, strict)
