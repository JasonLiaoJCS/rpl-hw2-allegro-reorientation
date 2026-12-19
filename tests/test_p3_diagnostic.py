"""Verify that the P3 intervention changes only a copy of the six inputs."""
import unittest

from tensordict import TensorDict
import torch

from hw2_dexhand.student.p3_diagnostic import NOMINAL, replace_teacher_physics


class P3DiagnosticTests(unittest.TestCase):
    def test_nominal_input_replacement_preserves_source_and_actor(self):
        raw = torch.arange(20, dtype=torch.float32).reshape(2, 10)
        original = TensorDict({"critic": raw, "actor": raw[:, :4]}, batch_size=[2])
        counterfactual = replace_teacher_physics(original, NOMINAL)
        self.assertTrue(torch.equal(counterfactual["actor"], original["actor"]))
        self.assertTrue(torch.equal(counterfactual["critic"][:, :4], raw[:, :4]))
        self.assertTrue(torch.equal(counterfactual["critic"][:, 4:], torch.tensor(NOMINAL).expand(2, 6)))
        self.assertTrue(torch.equal(original["critic"], torch.arange(20, dtype=torch.float32).reshape(2, 10)))
