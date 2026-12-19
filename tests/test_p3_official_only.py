import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.p3_candidate_table import candidate
from scripts.p3_official_only_table import official_only_checks


class OfficialOnlyTests(unittest.TestCase):
    def row(self):
        return {'official': {'state':'complete', 'mean_goals':17., 'minimum_base_seed_mean':15.},
                'public_complete':True, 'public':{str(s):12. for s in range(8)}, 'errors':[],
                'validation_1000_1400':{'state':'complete', 'mean_goals':16., 'minimum_base_seed_mean':14.}}

    def test_stress_values_do_not_affect_official_gate(self):
        reference, row = self.row(), self.row()
        before = official_only_checks(row, reference)
        row.update(stress_count=0, stress=None, stress_mean=-1000)
        self.assertEqual(before, official_only_checks(row, reference))
        self.assertTrue(all(before.values()))

    def test_loader_never_opens_stress_directory(self):
        with patch('scripts.p3_candidate_table.SUITE', Path('/missing/custom_stress_directory')):
            row = candidate('unavailable', 'unavailable_prefix', None, include_stress=False)
        self.assertEqual(row['stress'], [])
        self.assertEqual(row['official']['state'], 'PARTIAL')

    def test_incomplete_official_or_public_regression_fails(self):
        reference, row = self.row(), self.row()
        row['validation_1000_1400']['state'] = 'PARTIAL'
        self.assertFalse(all(official_only_checks(row, reference).values()))
        row = self.row()
        row['public']['0'] = 0
        self.assertFalse(official_only_checks(row, reference)['public_no_regression_over_1_5'])
