"""Reward terms added for this homework (training only; graded scores never use rewards).

goal_progress
    The decrease of the orientation error since the previous step, in radians:
    ``error[t-1] - error[t]``. Within one goal, its sum equals the start error minus the final
    error, so this term pays for rotating the object toward the goal and charges for rotating it
    away; this term alone gives 0 for holding still. It is added to the packaged terms, which stay
    on: the dense ``1 / (error + eps)`` term still pays for staying near the goal, so the "hold the
    object" optimum the README warns about is made less attractive, not removed. Whether that is
    enough is an empirical question (research plan, stage 1).

    It follows the difference reward of OpenAI et al. (2018). It is NOT the policy-invariant
    potential-based shaping of Ng, Harada and Russell (1999): that needs
    ``gamma * Phi(s') - Phi(s)`` with the same discount as the learner (0.99 here) and a consistent
    treatment of terminations, and this term uses neither the discount nor the masking below. So
    it may change which policy is optimal; it is a heuristic to be judged by the graded score.

    When the goal changes (a new goal after a success, or an episode reset) the error jumps; that
    step is not a decrease the policy caused, so it is masked to 0 and the stored error restarts.
    Consequence: the step on which a goal is reached is the step whose goal is still the old one,
    so it is paid normally, but the step right after the new goal appears pays 0.
    Each environment row is handled independently, so the mixed object pool works the same way.
    Params: ``clip`` (default 0.25 rad per step, about 5 rad/s at 20 Hz, beyond anything the hand
    does; it only guards against simulation glitches), ``command_name``, and the object selection
    params of the packaged goal terms (``asset_cfg``, or ``entity_name`` + ``tensor_body_names``
    for the mixed pool).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from unilab.managers.manager_base import ManagerTermBaseCfg

from hw2_dexhand.tasks.allegro_inhand.terms.rewards import _GoalErrorTerm

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


class goal_progress(_GoalErrorTerm):
    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._clip = float(cfg.params.get("clip", 0.25))
        if self._clip <= 0.0:
            raise ValueError(f"{self.name} clip must be positive")
        self._previous_error: torch.Tensor | None = None
        self._previous_goal: torch.Tensor | None = None

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        del params
        error = self._error(env)
        if error is None:
            return torch.zeros((env.num_envs,), dtype=torch.float32, device=self._device)
        goal = self._goal_term(env).command
        if self._previous_error is None or self._previous_goal is None:
            progress = torch.zeros_like(error)
        else:
            # A different goal means a new target (success or reset): nothing to compare against.
            same_goal = (goal == self._previous_goal).all(dim=-1)
            progress = torch.where(same_goal, self._previous_error - error, torch.zeros_like(error))
        self._previous_error = error.detach().clone()
        self._previous_goal = goal.detach().clone()
        return progress.clamp(-self._clip, self._clip)
