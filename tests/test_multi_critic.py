import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from hw2_dexhand.eval.config import compose_evaluation, compose_student, graded_actor_violations
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.multi_critic import active_object_one_hot


class MultiCriticTests(unittest.TestCase):
    overlay = Path("configs/research/p2_v4_asymmetric.yaml")

    def test_identity_encoding_uses_the_current_active_object(self):
        event = SimpleNamespace(active_ids=torch.tensor([2, 0, 1, 1]))
        manager = SimpleNamespace(get_term_cfg=lambda _name: SimpleNamespace(func=event))
        features = active_object_one_hot(SimpleNamespace(event_manager=manager))
        torch.testing.assert_close(features, torch.eye(3)[event.active_ids])

    def test_privileged_terms_are_removed_before_evaluating_each_object(self):
        spec = parse_cell("multi/yaw_absolute")
        trained = compose_student(spec, self.overlay)
        self.assertEqual(list(trained.algo.obs_groups.actor), ["policy"])
        self.assertEqual(list(trained.algo.obs_groups.critic), ["critic"])
        self.assertFalse(graded_actor_violations(trained, "multi"))
        for cell in spec.per_object():
            evaluated, _ = compose_evaluation(cell, self.overlay)
            self.assertIsNone(evaluated.env.observations.critic)
            self.assertFalse(graded_actor_violations(evaluated, "multi"))

    def test_graded_actor_cannot_read_critic(self):
        config = compose_student(parse_cell("multi/yaw_absolute"), self.overlay)
        config.algo.obs_groups.actor = ["critic"]
        self.assertTrue(graded_actor_violations(config, "multi"))


if __name__ == "__main__":
    unittest.main()
