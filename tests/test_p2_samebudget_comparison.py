import unittest
from scripts.p2_samebudget_comparison import compare_matrices


class P2ComparisonTests(unittest.TestCase):
    def test_worst_object_is_selected_after_pooling_not_before(self):
        # Per-seed minima would misleadingly favor the method by +4.
        result=compare_matrices([[0,10],[10,0]],[[4,4],[4,4]],draws=1000)
        self.assertEqual(result['worst_pooled_delta'],-1)
        self.assertEqual(result['mean_per_base_official_worst_delta'],4)
        self.assertEqual(result['worst_pooled_exploratory_base_seed_95ci'],[-1,4])

    def test_identical_paired_policies_have_zero_difference_in_every_draw(self):
        values=[[1,8,3],[5,0,10],[7,6,2]]
        result=compare_matrices(values,values,draws=1000)
        self.assertEqual(result['worst_pooled_delta'],0)
        self.assertEqual(result['worst_pooled_exploratory_base_seed_95ci'],[0,0])
        self.assertEqual(result['per_object_exploratory_base_seed_95ci'],[[0,0],[0,0],[0,0]])


if __name__=='__main__':
    unittest.main()
