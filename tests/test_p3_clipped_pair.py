import unittest
from scripts.p3_clipped_pair_review import pair_checks


class ClippedPairTests(unittest.TestCase):
    def row(self,mean=20.):
        cases=[{'scenario':f'case{i}','goals':10.} for i in range(15)]+[{'scenario':'mass_high','goals':10.}]
        return {'official':{'state':'complete','mean_goals':mean,'minimum_base_seed_mean':19.},
            'stress_count':16,'stress':cases,'stress_mean':10.,'public_complete':True,'public':{str(i):20. for i in range(8)},
            'errors':[],'validation_1000_1400':{'state':'complete','mean_goals':20.,'minimum_base_seed_mean':19.}}

    def reference(self):
        row=self.row(17.5); row['stress'][-1]['goals']=7.; return row

    def test_both_seeds_and_strict_mean_margin_required(self):
        rows=[self.row(19.),self.row(19.)]
        checks,mean=pair_checks(rows,self.reference(),18.25)
        self.assertTrue(all(checks.values())); self.assertEqual(mean,19.)
        checks,_=pair_checks(rows,self.reference(),19.)
        self.assertFalse(checks['paired_mean_above_raw_mean_plus_sd'])
        rows[1]['official']['state']='PARTIAL'
        checks,mean=pair_checks(rows,self.reference(),18.25)
        self.assertIsNone(mean); self.assertFalse(all(checks.values()))

    def test_pair_average_does_not_override_one_seed_public_failure(self):
        rows=[self.row(22.),self.row(22.)]; rows[1]['public']['0']=0.
        checks,_=pair_checks(rows,self.reference(),18.25)
        self.assertTrue(checks['paired_mean_above_raw_mean_plus_sd'])
        self.assertFalse(checks['seed2_passes_full_individual_gate'])
