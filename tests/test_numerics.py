from collections import deque
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hw2_dexhand.student.numerics import diagnostic_object_lin_vel_l1


class DiagnosticTests(unittest.TestCase):
    def make_term(self, directory, velocity):
        term = object.__new__(diagnostic_object_lin_vel_l1)
        term._device = velocity.device
        term._diagnostic_output = Path(directory)
        term._recent, term._calls = deque(maxlen=8), 0
        term._object = SimpleNamespace(body_names=('ball', 'cube'), active_ids=torch.tensor([0, 1]))
        term._value = lambda env, name: velocity if name == 'lin_vel_w' else torch.zeros(2, 3, device=velocity.device)
        env = SimpleNamespace(num_envs=2, action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(target=torch.zeros(2, 16, device=velocity.device))))
        return term, env

    def test_finite_penalty_is_exact_and_ring_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            velocity = torch.tensor([[1.25, -2., .1], [-3., 4., -5.]])
            term, env = self.make_term(directory, velocity)
            for _ in range(12):
                self.assertTrue(torch.equal(term(env), velocity.abs().sum(dim=1)))
            self.assertEqual(len(term._recent), 8)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_nonfinite_aborts_and_preserves_bad_values(self):
        with tempfile.TemporaryDirectory() as directory:
            velocity = torch.ones(2, 3)
            term, env = self.make_term(directory, velocity)
            term(env)
            velocity[1, 0] = float('nan')
            with self.assertRaisesRegex(ValueError, 'Nonfinite training physics'):
                term(env)
            meta = json.loads(next(Path(directory).glob('*.json')).read_text())
            self.assertEqual(meta['env_indices'], [1])
            self.assertEqual(meta['active_objects'], ['cube'])
            with np.load(next(Path(directory).glob('*.npz'))) as trace:
                self.assertTrue(np.isfinite(trace['lin_vel_w'][0]).all())
                self.assertTrue(np.isnan(trace['lin_vel_w'][-1, 0, 0]))

    def test_finite_velocity_overflow_is_also_preserved_and_aborted(self):
        with tempfile.TemporaryDirectory() as directory:
            term, env = self.make_term(directory, torch.full((2, 3), 2e38))
            with self.assertRaisesRegex(ValueError, 'Nonfinite training physics'):
                term(env)
            meta = json.loads(next(Path(directory).glob('*.json')).read_text())
            self.assertIn('penalty', meta['fields_nonfinite'])
            self.assertNotIn('lin_vel_w', meta['fields_nonfinite'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_finite_parity_and_nonfinite_dump(self):
        with tempfile.TemporaryDirectory() as directory:
            velocity = torch.ones(2, 3, device='cuda')
            term, env = self.make_term(directory, velocity)
            self.assertTrue(torch.equal(term(env), velocity.abs().sum(dim=1)))
            velocity[1, 0] = float('inf')
            with self.assertRaisesRegex(ValueError, 'Nonfinite training physics'):
                term(env)
            self.assertEqual(json.loads(next(Path(directory).glob('*.json')).read_text())['env_indices'], [1])


if __name__ == '__main__':
    unittest.main()
