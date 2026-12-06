"""Metric regression tests using small known label sequences."""

import unittest

from src.evaluation import classification_metrics


class EvaluationTests(unittest.TestCase):
    """Verify fixed-label macro-F1 and supported-class balanced accuracy."""

    def test_known_metrics(self):
        """Compare against hand-calculated class scores and accuracy."""
        scores, per_action = classification_metrics(
            ["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B", "C", "D"])
        self.assertAlmostEqual(scores["accuracy"], 3 / 4)
        self.assertAlmostEqual(scores["balanced_accuracy"], (0.5 + 1.0) / 2)
        self.assertAlmostEqual(scores["macro_f1"], (2 / 3 + 4 / 5) / 4)
        self.assertEqual([row["action"] for row in per_action], ["A", "B", "C", "D"])
        self.assertEqual([row["support"] for row in per_action], [2, 2, 0, 0])
        self.assertEqual(per_action[2]["f1"], 0.0)

    def test_unknown_or_misaligned_labels(self):
        """Reject invalid action labels and mismatched prediction counts."""
        with self.assertRaisesRegex(ValueError, "Unexpected action"):
            classification_metrics(["A"], ["B"], ["A"])
        with self.assertRaisesRegex(ValueError, "aligned"):
            classification_metrics(["A", "A"], ["A"], ["A"])
