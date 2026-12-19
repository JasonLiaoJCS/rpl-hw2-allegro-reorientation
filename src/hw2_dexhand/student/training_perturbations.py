"""Training-only command latency; does not change sampled physics ranges."""
import torch


class OneStepCommandDelay:
    def __init__(self, probability):
        if not 0 <= probability <= 1:
            raise ValueError('Delay probability must lie in [0,1]')
        self.probability = probability
        self.previous_requested = None

    def __call__(self, actions):
        if self.previous_requested is None:
            self.previous_requested = torch.zeros_like(actions)
        delayed = torch.rand(actions.shape[0], 1, device=actions.device) < self.probability
        executed = torch.where(delayed, self.previous_requested, actions)
        # Previous REQUEST, not previous execution: consecutive delays still
        # produce a one-step lag rather than freezing a command indefinitely.
        self.previous_requested = actions.detach().clone()
        return executed

    def reset(self, env_ids):
        if self.previous_requested is not None:
            self.previous_requested[env_ids] = 0
