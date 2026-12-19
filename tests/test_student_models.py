"""Contract tests: no simulator, no teacher/held-out data leakage.

Run with the UniLab Python: python -m unittest discover -s tests -v
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from tensordict import TensorDict

from hw2_dexhand.student.distill import episode_split
from hw2_dexhand.student.models import (
    GatedHistoryActor,
    HistoryLatentActor,
    PrivilegedTeacherActor,
    actor_checkpoint,
    initialize_student,
)
from hw2_dexhand.student.validate import validate_submission


class StudentContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.obs = TensorDict({"actor": torch.randn(8, 39), "critic": torch.randn(8, 45)}, [8])
        self.obs["critic"][:, :39] = self.obs["actor"]
        self.kwargs = dict(hidden_dims=[32, 16], latent_dim=4, encoder_hidden_dim=16,
                           obs_normalization=True,
                           distribution_cfg={"class_name": "rsl_rl.modules.distribution.GaussianDistribution",
                                             "init_std": 1.0, "std_type": "scalar"})

    def student(self):
        return HistoryLatentActor(self.obs, {"actor": ["actor"]}, "actor", 16, **copy.deepcopy(self.kwargs))

    def teacher(self):
        return PrivilegedTeacherActor(self.obs, {"actor": ["critic"]}, "actor", 16,
                                      **copy.deepcopy(self.kwargs))

    def test_student_cannot_read_critic_and_has_no_hidden_state(self):
        actor = self.student().eval()
        before = actor(self.obs).detach()
        changed = self.obs.clone()
        changed["critic"] = 100 * torch.randn_like(changed["critic"])
        self.assertTrue(torch.equal(before, actor(changed)))
        actor.reset(torch.ones(8, dtype=torch.bool))
        self.assertTrue(torch.equal(before, actor(self.obs)))

    def test_teacher_transfer_uses_observable_normalizer_prefix(self):
        teacher, student = self.teacher(), self.student()
        teacher.update_normalization(self.obs)
        initialize_student(student, teacher)
        self.assertTrue(torch.equal(student.obs_normalizer.mean, teacher.obs_normalizer.mean[:39]))
        self.assertEqual(student.mlp[0].weight.shape, teacher.mlp[0].weight.shape)
        self.assertEqual(student(self.obs).shape, (8, 16))

    def test_distribution_config_is_not_mutated_and_roundtrip_is_exact(self):
        original = copy.deepcopy(self.kwargs)
        actor = self.student().eval()
        payload = actor_checkpoint(actor, steps=512, elapsed=1.0, iteration=2)
        restored = self.student().eval()
        restored.load_state_dict(payload["actor_state_dict"], strict=True)
        self.assertTrue(torch.equal(actor(self.obs), restored(self.obs)))
        self.assertEqual(self.kwargs, original)
        self.assertNotIn("critic_state_dict", payload)
        self.assertEqual(payload["unilab_logger_state"]["tot_timesteps"], 512)

    def test_episode_split_never_shares_a_trajectory(self):
        ids = torch.arange(8).repeat(30)
        train, validation = episode_split(ids, 7)
        self.assertFalse(set(ids[train].tolist()) & set(ids[validation].tolist()))
        self.assertEqual(len(train) + len(validation), len(ids))
        with self.assertRaises(ValueError):
            episode_split(torch.zeros(5, dtype=torch.long), 7)
        extended = torch.arange(16).repeat(30)
        train_more, validation_more = episode_split(extended, 7)
        self.assertEqual(set(ids[train].tolist()), set(extended[train_more].tolist()) & set(range(8)))
        self.assertEqual(set(ids[validation].tolist()), set(extended[validation_more].tolist()) & set(range(8)))

    def test_incompatible_teacher_is_rejected(self):
        student = self.student()
        obs = TensorDict({"critic": torch.randn(8, 46)}, [8])
        teacher = PrivilegedTeacherActor(obs, {"actor": ["critic"]}, "actor", 16,
                                        **copy.deepcopy(self.kwargs))
        with self.assertRaises(ValueError):
            initialize_student(student, teacher)

    def test_gated_policy_is_stateless_and_differentiable(self):
        actor = GatedHistoryActor(self.obs, {"actor": ["actor"]}, "actor", 16,
                                  **copy.deepcopy(self.kwargs))
        action = actor(self.obs)
        action.square().mean().backward()
        self.assertEqual(action.shape, (8, 16))
        self.assertIsNotNone(actor.mlp.gate.weight.grad)
        altered = self.obs.clone()
        altered["critic"].zero_()
        self.assertTrue(torch.equal(action, actor(altered)))

    def test_extra_critic_fields_cannot_silently_change_teacher_layout(self):
        observations = self.obs.clone()
        observations["critic"] = torch.zeros(8, 46)
        with self.assertRaises(ValueError):
            PrivilegedTeacherActor(observations, {"actor": ["critic"]}, "actor", 16,
                                   **copy.deepcopy(self.kwargs))

    def test_empty_manifest_never_looks_like_a_complete_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "submission.yaml"
            file.write_text(json.dumps({"student_id": "your_student_id", "cells": {}}), encoding="utf-8")
            results = validate_submission(file)
            self.assertEqual(sum("cell" in item for item in results), 5)
            self.assertTrue(all(not item["ok"] for item in results))


if __name__ == "__main__":
    unittest.main()
