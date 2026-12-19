import unittest
from scripts.multi_seed_audit import summarize


def result(values):
    parts = []
    for obj, goals in zip(('ball', 'cube', 'cylinder'), values):
        episodes = [dict(round_index=r, env_index=i, goals_reached=goals, dropped=False)
                    for r in range(4) for i in range(16)]
        parts.append({'cell': f'multi/yaw_absolute/{obj}', 'metrics': {
            'summary': {'goals_per_episode': goals, 'max_steps': 400, 'success_tolerance_rad': .4},
            'episodes': episodes}})
    return {'cell': 'multi/yaw_absolute', 'parts': parts, 'score': {'value': min(values)}}


class MultiSeedAuditTests(unittest.TestCase):
    def test_changing_worst_object_is_not_stitched_into_one_policy_metric(self):
        audit = summarize([(0, result((1, 9, 10))), (100, result((9, 1, 10)))])
        self.assertEqual(audit['worst_pooled_mean'], 5)
        self.assertEqual([s['worst'] for s in audit['seeds']], [1, 1])
        self.assertEqual(audit['round_seed_clusters'], 8)

    def test_adjacent_base_seeds_deduplicate_within_each_object(self):
        audit = summarize([(0, result((4, 5, 6))), (1, result((4, 5, 6)))])
        for obj in audit['objects'].values():
            self.assertEqual(obj['unique_episodes'], 80)
            self.assertEqual(obj['exact_duplicates'], 48)

    def test_conflicting_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Nonidentical'):
            summarize([(0, result((4, 5, 6))), (1, result((5, 5, 6)))])


if __name__ == '__main__':
    unittest.main()
