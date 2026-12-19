"""Training-only evidence capture. Never replace or conceal nonfinite physics.

Finite velocity penalties use precisely the packaged expression. On corruption,
save recent active-object states for the offending rows and abort before PPO can
learn from them. This does not repair a simulator or change grading termination.
"""
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from hw2_dexhand.tasks.allegro_inhand.terms.rewards import object_lin_vel_l1


class diagnostic_object_lin_vel_l1(object_lin_vel_l1):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._diagnostic_output = Path(cfg.params.get('diagnostic_output', 'outputs/numerics'))
        self._recent = deque(maxlen=8)
        self._calls = 0

    def __call__(self, env, **params):
        del params
        velocity = self._value(env, 'lin_vel_w')
        if velocity is None:  # The manager's sizing probe has no read plan yet.
            return torch.zeros(env.num_envs, dtype=torch.float32, device=self._device)
        penalty = velocity.abs().sum(dim=1)
        values = {'lin_vel_w': velocity, 'penalty': penalty[:, None]}
        for name in ('pos_w', 'quat_w', 'ang_vel_w'):
            value = self._value(env, name)
            if value is not None:
                values[name] = value
        target = getattr(env.action_manager.get_term('hand'), 'target', None)
        if isinstance(target, torch.Tensor):
            values['joint_target'] = target
        # This is a small, bounded GPU ring; CPU transfer occurs only on failure.
        self._recent.append((self._calls, {k: v.detach().clone() for k, v in values.items()}))
        self._calls += 1
        valid = torch.ones(env.num_envs, dtype=torch.bool, device=velocity.device)
        for value in values.values():
            valid &= torch.isfinite(value).all(dim=-1)
        if not bool(valid.all()):
            rows = torch.nonzero(~valid, as_tuple=False).flatten()
            self._diagnostic_output.mkdir(parents=True, exist_ok=True)
            base = self._diagnostic_output / f'nonfinite_{time.time_ns()}'
            names = set.intersection(*(set(frame) for _, frame in self._recent))
            arrays = {name: torch.stack([frame[name][rows] for _, frame in self._recent]).cpu().numpy()
                      for name in sorted(names)}
            arrays['calls'] = np.array([call for call, _ in self._recent])
            arrays['env_indices'] = rows.cpu().numpy()
            np.savez_compressed(base.with_suffix('.npz'), **arrays)
            metadata = {'env_indices': rows.tolist(), 'frames': len(self._recent),
                        'active_objects': [self._object.body_names[int(self._object.active_ids[i])]
                                           for i in rows.tolist()],
                        'fields_nonfinite': [k for k, v in values.items() if not bool(torch.isfinite(v[rows]).all())],
                        'note': 'Training-only diagnostic. No sanitization/reset/termination change. Pre-reward states, not integration substeps.'}
            base.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
            raise ValueError(f'Nonfinite training physics in rows {rows.tolist()}; evidence: {base}')
        return penalty
