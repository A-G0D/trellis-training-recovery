import copy
import math
from pathlib import Path
import unittest

import worker as w

RAW = (Path(__file__).resolve().parents[1] / "data/wine.data").read_text()


class Models(unittest.TestCase):
    def test_stratified_holdout(self):
        for seed in [0, 42, 65535]:
            d = w.split(RAW, seed)
            self.assertEqual(d, w.split(RAW, seed))
            self.assertEqual(sorted(i for i, _, _ in d["train"] + d["test"]), list(range(178)))
            self.assertEqual([sum(y == c for _, y, _ in d["test"]) for c in range(3)], [15, 18, 12])
        self.assertNotEqual(w.split(RAW, 0), w.split(RAW, 1))

    def test_resume_without_drift(self):
        train = w.split(RAW, 42)["train"]
        states = []
        model = w.softmax(train, 101, .01, save=lambda s: states.append(copy.deepcopy(s)))
        self.assertEqual([s["epoch"] for s in states], [50, 100])
        for s in states:
            self.assertEqual(w.softmax(train, 101, .01, s), model)

    def test_numeric_edges(self):
        self.assertEqual(w.probabilities([9999, -9999, 9999]), [.5, 0, .5])
        train = [[i, i, [1, 1]] for i in range(3)]
        for m in [w.gaussian(train), w.softmax(train, 5, 0)]:
            score = w.evaluate(m, train[:1])
            self.assertAlmostEqual(score["log_loss"], math.log(3))
            self.assertAlmostEqual(score["macro_f1"], 1/3)

    def test_recorded_holdout_errors(self):
        d = w.split(RAW, 42)
        baseline = w.gaussian(d["train"])
        candidate = w.softmax(d["train"], 400, .01)
        for model, expected_row in [(baseline, 70), (candidate, 68)]:
            predictions = w.evaluate(model, d["test"])["predictions"]
            self.assertEqual([r[:3] for r in predictions if r[1] != r[2]],
                             [[expected_row, 1, 2]])
