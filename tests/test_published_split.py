"""Check physical-bearing isolation in the published outer folds."""
import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PublishedSplitTest(unittest.TestCase):
    def test_bearings_are_unique_to_one_outer_fold(self):
        manifest = json.loads((ROOT / "results/bearing_cv/manifest.json").read_text(encoding="utf-8"))
        folds = [set(fold) for fold in manifest["config"]["folds"]]
        self.assertEqual(sum(map(len, folds)), len(set().union(*folds)))
        self.assertEqual(len(set().union(*folds)), 29)
        count = 0
        with (ROOT / "results/bearing_cv/predictions.csv").open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                self.assertIn(row["bearing"], folds[int(row["fold"])])
                self.assertGreaterEqual(int(row["measurement"]), 11)
                count += 1
        self.assertGreater(count, 1000)


if __name__ == "__main__":
    unittest.main()
