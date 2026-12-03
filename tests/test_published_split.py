"""Check physical-bearing isolation in the published outer folds."""
import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PublishedSplitTest(unittest.TestCase):
    def test_bearings_are_unique_to_one_outer_fold(self):
        manifest = json.loads((ROOT / "results/bearing_cv/manifest.json").read_text(encoding="utf-8"))
        folds = [set(fold) for fold in manifest["config"]["folds"]]
        self.assertEqual(sum(map(len, folds)), len(set().union(*folds)))
        self.assertEqual(len(set().union(*folds)), 29)
        count = 0
        with (ROOT / "results/bearing_cv/predictions.csv").open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                self.assertIn(row["bearing"], folds[int(row["fold"])])
                self.assertGreaterEqual(int(row["measurement"]), 11)
                count += 1
        self.assertGreater(count, 1000)

    def test_bearing_decision_counts_reported_in_readme(self):
        groups = defaultdict(list)
        with (ROOT / "results/bearing_cv/predictions.csv").open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row["features"] == "all" and row["method"] == "MLP multispeed + ClusterAlign":
                    groups[(int(row["seed"]), row["bearing"])].append(row)

        self.assertEqual(len(groups), 87)
        expected_correct = {0: 24, 1: 25, 2: 24}
        for seed in expected_correct:
            correct = false_alarms = missed_faults = 0
            seed_groups = {bearing: rows for (s, bearing), rows in groups.items() if s == seed}
            self.assertEqual(len(seed_groups), 29)
            for bearing, rows in seed_groups.items():
                self.assertEqual(len(rows), 30)
                true = {int(row["true"]) for row in rows}
                self.assertEqual(len(true), 1)
                true = true.pop()
                votes = Counter(int(row["pred"]) for row in rows)
                top_two = votes.most_common(2)
                self.assertTrue(len(top_two) < 2 or top_two[0][1] != top_two[1][1])
                predicted = votes.most_common(1)[0][0]
                correct += predicted == true
                false_alarms += true == 0 and predicted != 0
                missed_faults += true != 0 and predicted == 0
                if bearing == "K002":
                    self.assertEqual((true, predicted), (0, 1))
                if bearing == "KI05":
                    self.assertEqual((true, predicted), (1, 0))
            self.assertEqual((correct, false_alarms, missed_faults), (expected_correct[seed], 1, 1))


if __name__ == "__main__":
    unittest.main()
