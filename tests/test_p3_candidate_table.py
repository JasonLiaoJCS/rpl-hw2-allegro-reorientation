import unittest
from scripts.p3_candidate_table import effective_checks, gate_checks, metric_gate, official_summary, paired_validation, validate


class CandidateSelectionTests(unittest.TestCase):
    def row(self):
        names = ['mass_high','mass_low','friction_low','friction_high','gain_low','gain_high',
                 'light_sticky_strong','light_slippery_weak','heavy_sticky_strong',
                 'com_corner_1','com_corner_5','heavy_slippery_weak','heavy_corner_weak',
                 'all_extremes_heavy','com_corner_3','com_corner_6']
        cases = [{'scenario':n,'goals':.8 if n.startswith('com_') or n.endswith('_weak') or n=='all_extremes_heavy' else 10.} for n in names]
        cases[0]['goals'] = 6.
        return {'official': {'state':'complete','mean_goals':17.5,'minimum_base_seed_mean':15.,'round_cluster_95ci':[16.4,18.8]},
                'stress_count':16,'stress':cases,'stress_mean':sum(x['goals'] for x in cases)/16,'stress_min':.8,
                'public':{f's{i}':12. for i in range(8)},'public_complete':True,'errors':[],
                'validation_1000_1400':{'state':'complete','mean_goals':16.4,'minimum_base_seed_mean':14.5,
                    'base_seed_means':dict(zip(map(str,(1000,1100,1200,1300,1400)),(14.5,16.5,17.,16.5,17.5)))}}

    def improved(self):
        row = self.row(); row['stress'][0]['goals'] = 7.6; row['stress_mean'] += .1
        return row

    def test_mass_high_and_full_mean_are_both_required(self):
        baseline, candidate = self.row(), self.improved()
        self.assertTrue(metric_gate(candidate,baseline))
        candidate['stress'][0]['goals'] = 7.4
        self.assertFalse(metric_gate(candidate,baseline))
        candidate = self.improved(); candidate['stress_mean'] = baseline['stress_mean']-.01
        self.assertFalse(metric_gate(candidate,baseline))

    def test_candidate_cannot_escape_veto_by_collapsing_below_five(self):
        baseline, candidate = self.row(), self.improved()
        candidate['stress'][2]['goals'] = 4.9
        self.assertFalse(gate_checks(candidate,baseline)['light_friction_gain_no_regression_over_2'])

    def test_predeclared_low_corner_is_not_an_individual_veto(self):
        baseline, candidate = self.row(), self.improved()
        candidate['stress'][9]['goals'] = .1
        candidate['stress_min'] = .1
        candidate['stress_mean'] -= .7/16
        self.assertTrue(metric_gate(candidate,baseline))

    def test_missing_validation_and_lower_seed_minimum_fail(self):
        baseline, candidate = self.row(), self.improved()
        candidate['validation_1000_1400']['state'] = 'PARTIAL'
        self.assertFalse(metric_gate(candidate,baseline))
        candidate = self.improved(); candidate['official']['minimum_base_seed_mean'] = 14.9
        self.assertFalse(metric_gate(candidate,baseline))

    def test_paired_validation_resamples_whole_seed_means(self):
        baseline, candidate = self.row(), self.improved()
        candidate['validation_1000_1400']['base_seed_means'] = {s:v+1 for s,v in baseline['validation_1000_1400']['base_seed_means'].items()}
        paired = paired_validation(candidate,baseline)
        self.assertEqual(paired['mean_difference'],1.)
        self.assertEqual(paired['exploratory_seed_block_95ci'],[1.,1.])

    def test_zero_results_stay_partial(self):
        self.assertEqual(official_summary([])['state'], 'PARTIAL')

    def test_smaller_nonofficial_episode_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'four complete'):
            validate({'metrics': {'episodes': [], 'summary': {}}, 'error': None})

    def test_explicit_seed2_tie_exception_does_not_hide_other_failures(self):
        baseline, row = self.row(), self.improved()
        baseline['stress_mean'], row['stress_mean'] = 10.4287109375, 10.4169921875
        row['public']['s0'] = 0.
        self.assertFalse(gate_checks(row, baseline)['stress_mean'])
        checks, decision = effective_checks('dagger_full_seed2', row, baseline)
        self.assertTrue(checks['stress_mean'])
        self.assertFalse(checks['public_no_regression_over_1_5'])
        self.assertFalse(all(checks.values()))
        self.assertTrue(decision['post_hoc'])
        checks, decision = effective_checks('dagger_full_seed3', row, baseline)
        self.assertFalse(checks['stress_mean'])
        self.assertIsNone(decision)
