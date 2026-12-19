"""Stateless, CPU-loadable actors for generalization and RMA.

History lives in the official observation manager, so no hidden state leaks
across the evaluator's independently reset episodes. All parameters needed
at deployment are part of the normal rsl_rl actor state_dict.
"""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from torch import nn


def encoder(input_dim: int, hidden_dim: int, latent_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.ELU(),
        nn.Linear(hidden_dim, latent_dim), nn.Tanh(),
    )


class HistoryLatentActor(MLPModel):
    """Infer a compact context from legal, history-stacked observations.

    This is a learned history bottleneck, not a claim that the context is a
    physical parameter estimate. The head sees the normalized input and the
    context. It supports PPO directly, or a frozen RMA teacher policy head.
    """

    def __init__(self, *args, latent_dim=8, encoder_hidden_dim=128, **kwargs):
        self.latent_dim = int(latent_dim)
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        # rsl_rl mutates distribution_cfg; do not mutate the caller's config.
        super().__init__(*args, **copy.deepcopy(kwargs))
        self.context_encoder = encoder(self.obs_dim, int(encoder_hidden_dim), self.latent_dim)

    def _get_latent_dim(self):
        return self.obs_dim + self.latent_dim

    def context(self, obs):
        normalized = super().get_latent(obs)
        return self.context_encoder(normalized)

    def get_latent(self, obs, masks=None, hidden_state=None):
        normalized = super().get_latent(obs, masks, hidden_state)
        return torch.cat((normalized, self.context_encoder(normalized)), dim=-1)

    def as_jit(self):
        raise NotImplementedError("Use the official actor checkpoint loader for this custom actor")

    def as_onnx(self, verbose=False):
        raise NotImplementedError("ONNX export is not implemented for the context actor")


class PrivilegedTeacherActor(MLPModel):
    """Training-only RMA teacher: the final six inputs are sampled physics.

    The official critic layout puts mass, friction, COM xyz and gain LAST.
    This actor must NEVER be submitted as the P3 evaluated actor. It is
    trained with PPO only on the official TRAINING parameter ranges.
    """

    def __init__(self, *args, latent_dim=8, encoder_hidden_dim=128, physics_dim=6, **kwargs):
        self.latent_dim = int(latent_dim)
        self.physics_dim = int(physics_dim)
        if self.physics_dim != 6 or self.latent_dim <= 0:
            raise ValueError("HW2 teacher expects six physics values and a positive latent_dim")
        super().__init__(*args, **copy.deepcopy(kwargs))
        if self.obs_dim <= self.physics_dim:
            raise ValueError("teacher input must include policy observations before physics")
        if self.obs_groups != ["critic"]:
            raise ValueError("Training-only teacher must read the official critic group")
        observations = args[0] if args else kwargs["obs"]
        if "actor" in observations and self.obs_dim != observations["actor"].shape[-1] + self.physics_dim:
            raise ValueError("Teacher critic must be the observable prefix plus exactly six physics values")
        self.context_encoder = encoder(self.physics_dim, int(encoder_hidden_dim), self.latent_dim)

    def _get_latent_dim(self):
        return self.obs_dim - self.physics_dim + self.latent_dim

    def context(self, obs):
        normalized = super().get_latent(obs)
        return self.context_encoder(normalized[..., -self.physics_dim:])

    def get_latent(self, obs, masks=None, hidden_state=None):
        normalized = super().get_latent(obs, masks, hidden_state)
        return torch.cat((normalized[..., :-self.physics_dim],
                          self.context_encoder(normalized[..., -self.physics_dim:])), dim=-1)

    def as_jit(self):
        raise NotImplementedError("Training-only privileged teacher is not a deployment artifact")

    def as_onnx(self, verbose=False):
        raise NotImplementedError("Training-only privileged teacher is not a deployment artifact")


class SoftMixtureHead(nn.Module):
    """Soft routing from inferred context, without object labels or hard IDs."""

    def __init__(self, input_dim, output_dim, hidden_dims, activation, experts, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.gate = nn.Linear(latent_dim, experts)
        self.experts = nn.ModuleList(MLP(input_dim, output_dim, hidden_dims, activation) for _ in range(experts))

    def forward(self, features):
        weights = self.gate(features[..., -self.latent_dim:]).softmax(dim=-1)
        values = torch.stack([expert(features) for expert in self.experts], dim=-2)
        return (weights.unsqueeze(-1) * values).sum(dim=-2)


class GatedHistoryActor(HistoryLatentActor):
    """P2 candidate: history-conditioned mixture of policies, no object identity input."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(256, 128),
                 activation="elu", experts=3, **kwargs):
        if not 2 <= int(experts) <= 8:
            raise ValueError("experts must be between 2 and 8")
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims,
                         activation=activation, **kwargs)
        width = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = SoftMixtureHead(self._get_latent_dim(), width, hidden_dims, activation,
                                  int(experts), self.latent_dim)
        if self.distribution is not None:
            for expert in self.mlp.experts:
                self.distribution.init_mlp_weights(expert)


def initialize_student(student: HistoryLatentActor, teacher: PrivilegedTeacherActor):
    """Copy the base policy and observable normalization, never privileged inputs."""
    if student.obs_dim != teacher.obs_dim - teacher.physics_dim:
        raise ValueError("Teacher policy prefix and student observation layouts differ")
    if student.latent_dim != teacher.latent_dim:
        raise ValueError("Teacher/student latent dimensions differ")
    if student.obs_normalization != teacher.obs_normalization:
        raise ValueError("Teacher/student normalization settings differ")
    student.mlp.load_state_dict(teacher.mlp.state_dict(), strict=True)
    if teacher.distribution is not None and student.distribution is not None:
        student.distribution.load_state_dict(teacher.distribution.state_dict(), strict=True)
    if student.obs_normalization:
        state = teacher.obs_normalizer.state_dict()
        student.obs_normalizer.load_state_dict({
            key: value[..., :student.obs_dim].clone() if value.ndim else value.clone()
            for key, value in state.items()
        }, strict=True)


def actor_checkpoint(actor, *, steps: int, elapsed: float, iteration: int, infos=None):
    """Actual installed rsl_rl actor format, plus UniLab's required logger state.

    This is an inference artifact, not a PPO optimizer-resume checkpoint.
    Do not invent optimizer or critic training state for supervised models.
    """
    return {
        "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        "iter": int(iteration), "infos": infos or {},
        "unilab_logger_state": {"tot_time": float(elapsed), "tot_timesteps": int(steps)},
    }
