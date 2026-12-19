"""Loss weighting from sampled training-range physics (P3 distillation ablation)."""

import unittest

import torch

from hw2_dexhand.student.distill import aggregate_collections, physics_sample_weights


def physics(masses):
    rows = torch.zeros(len(masses), 6)
    rows[:, 0] = torch.tensor(masses)
    rows[:, 1] = 1.0
    rows[:, 5] = 1.0
    return rows


class SampleWeights(unittest.TestCase):
    def test_nonfinite_physics_and_gain_are_rejected(self):
        for gain in (float('nan'), float('inf'), -1.):
            with self.assertRaises(ValueError):
                physics_sample_weights(physics([1.]), 'heavy', gain)
        with self.assertRaises(ValueError):
            physics_sample_weights(physics([float('nan')]), 'heavy', 4.)

    def data(self, with_physics):
        result = {'observations': torch.ones(2,3), 'actions': torch.ones(2,16),
                  'episode_ids': torch.tensor([0,1]), 'latents': torch.zeros(2,8), 'metadata': {}}
        if with_physics:
            result['physics'] = physics([.75,1.5])
        return result

    def test_legacy_unweighted_resume_drops_incomplete_optional_column(self):
        for old, fresh in ((False, True), (True, False)):
            result = aggregate_collections(self.data(old), self.data(fresh))
            self.assertNotIn('physics', result)
            self.assertEqual(result['episode_ids'].tolist(), [0,1,2,3])
            self.assertEqual(len(result['observations']), 4)

    def test_weighted_aggregation_preserves_row_alignment(self):
        result = aggregate_collections(self.data(True), self.data(True), require_physics=True)
        self.assertEqual(result['physics'][:,0].tolist(), [.75,1.5,.75,1.5])
        self.assertEqual(result['episode_ids'].tolist(), [0,1,2,3])
        with self.assertRaisesRegex(ValueError, 'missing physics'):
            aggregate_collections(self.data(False), self.data(True), require_physics=True)

    def test_none_keeps_the_plain_loss(self):
        self.assertIsNone(physics_sample_weights(physics([1.0]), "none", 4.0))

    def test_heavy_only_raises_the_upper_mass_half(self):
        weights = physics_sample_weights(physics([0.5, 1.0, 1.25, 1.5]), "heavy", 4.0)
        self.assertTrue(torch.allclose(weights, torch.tensor([1.0, 1.0, 2.0, 5.0])))

    def test_refuses_mass_outside_the_training_range(self):
        with self.assertRaises(ValueError):
            physics_sample_weights(physics([1.0, 2.0]), "heavy", 4.0)
        with self.assertRaises(ValueError):
            physics_sample_weights(physics([0.3]), "heavy", 4.0)

    def test_refuses_unknown_mode_and_wrong_layout(self):
        with self.assertRaises(ValueError):
            physics_sample_weights(physics([1.0]), "edge", 4.0)
        with self.assertRaises(ValueError):
            physics_sample_weights(torch.ones(3, 5), "heavy", 4.0)


if __name__ == "__main__":
    unittest.main()
