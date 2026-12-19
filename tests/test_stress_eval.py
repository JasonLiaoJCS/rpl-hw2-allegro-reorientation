import json
import unittest
import json

import numpy as np

from hw2_dexhand.student.stress_eval import normalization, pinned_com_object_physics, scenarios


class StressProtocolTests(unittest.TestCase):
    def test_pinned_com_refuses_a_training_entry_before_any_mutation(self):
        with self.assertRaisesRegex(RuntimeError, 'evaluation-only'):
            pinned_com_object_physics(None, None)

    def test_prespecified_scenarios_cover_edges_and_four_distinct_corners(self):
        cases = scenarios()
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({case['name'] for case in cases}), 16)
        self.assertTrue(all(case['seed'] >= 1000 and case['episodes'] == 64 for case in cases))
        corners = [tuple(case['pins']['corner']) for case in cases if case['name'].startswith('com_corner_')]
        self.assertEqual(len(set(corners)), 4)
        self.assertTrue(all(set(np.abs(corner)) == {.02} for corner in corners))
        for case in cases:
            events = case['config']['env']['events']
            if 'mass' not in case['pins']:
                self.assertEqual(events['randomize_object_physics']['params']['mass_scale_range'], [.3, 2.])
            if 'gain' not in case['pins']:
                self.assertEqual(events['randomize_hand_gains']['params']['kp_scale_range'], [.5, 1.6])

    def test_reference_uncertainty_is_not_replaced_with_fixed_means(self):
        stable = normalization([[5, 0, 10]] * 4, repeats=1000)
        self.assertEqual(stable['proxy_normalized_point'], .5)
        self.assertEqual(stable['proxy_normalized_exploratory_95ci'], [.5, .5])
        uncertain = normalization([[5, 0, 0], [5, 0, 1], [5, 0, -1], [5, 0, 10]], repeats=1000)
        self.assertGreater(uncertain['nonpositive_reference_gap_bootstrap_fraction'], 0)
        self.assertEqual(uncertain['proxy_normalized_exploratory_95ci'], [0, 1])

    def test_inverted_reference_does_not_generate_a_favorable_score(self):
        result = normalization([[4, 5, 2]] * 4, repeats=1000)
        self.assertIsNone(result['proxy_normalized_point'])
        self.assertFalse(result['normalization_identifiable_in_bootstrap'])
        json.dumps(result)
        json.dumps(normalization([[4, 2, 2]] * 4, repeats=1000))
        json.dumps(result)  # summary.json must be writable in the inverted case too


if __name__ == '__main__':
    unittest.main()
