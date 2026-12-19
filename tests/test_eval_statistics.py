"""Protect research decisions against accidental task/budget aggregation errors."""
import unittest

from scripts.eval_statistics import compare, summarize


def result(cell, values, tolerance=0.4):
    return {"cell": cell, "error": None, "metrics": {
        "summary": {"goals_per_episode": sum(values) / len(values),
                    "max_steps": 400, "success_tolerance_rad": tolerance},
        "episodes": [{"goals_reached": value, "dropped": False} for value in values],
    }}


class ResearchStatisticsTests(unittest.TestCase):
    def test_known_difference(self):
        _, _, diff = compare(result("ball", [4] * 16), result("ball", [1] * 16), 1000)
        self.assertEqual(diff["ball"]["difference_95ci"], [3.0, 3.0])

    def test_protocol_changes_are_not_improvements(self):
        with self.assertRaisesRegex(ValueError, "duration/tolerance"):
            compare(result("ball", [4] * 16, 0.6), result("ball", [1] * 16), 1000)
        with self.assertRaisesRegex(ValueError, "Different cells"):
            compare(result("yaw/ball", [4] * 16), result("so3/ball", [1] * 16), 1000)

    def test_p2_uses_worst_object_without_duplicate_parent(self):
        multi = result("multi", [10] * 16)
        multi["parts"] = [result("ball", [10] * 16), result("cube", [1] * 16)]
        rows, _ = summarize(multi, 1000)
        self.assertNotIn("multi", rows)
        self.assertEqual(rows["__worst_object__"]["mean_goals"], 1)

    def test_errors_and_corrupted_episode_records_are_rejected(self):
        failed = {"error": "invalid checkpoint"}
        with self.assertRaisesRegex(ValueError, "Evaluation failed"):
            summarize(failed, 1000)
        wrong = result("ball", [1, 2])
        wrong["metrics"]["summary"]["goals_per_episode"] = 99
        with self.assertRaisesRegex(ValueError, "contradicts"):
            summarize(wrong, 1000)


if __name__ == "__main__":
    unittest.main()
