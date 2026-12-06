"""Regression tests for held-out evaluation using locally fitted synthetic models."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

from src.data import file_sha256, load_config
from src.heldout import run_evaluation
from src.models import DEFAULT_MODELS_CONFIG, run_training
from src.run_experiments import run_audit


class HeldoutTests(unittest.TestCase):
    """Check frozen model evaluation, provenance, and row alignment."""

    @classmethod
    def setUpClass(cls):
        """Build one audited and fitted synthetic dataset for all evaluation tests."""
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.config = load_config()
        cls.config["paths"] = {"raw": cls.root / "raw", "results": cls.root / "results"}
        cls.config["dataset"]["expected_rows"] = 100
        cls.config["split"]["gap_rows"] = 2
        cls.config["paths"]["raw"].mkdir()
        labels = cls.config["dataset"]["labels"]
        # Keep all representations aligned and include every action in each partition.
        for rep in cls.config["dataset"]["representations"].values():
            path = cls.config["paths"]["raw"] / rep["filename"]
            with path.open("w") as stream:
                for row in range(100):
                    values = [str(row % 4 + (row % 7) / 10 + col) for col in range(len(rep["features"]))]
                    stream.write(",".join([*values, labels[row % 4]]) + "\n")
        # Use one candidate per family to keep the integration test inexpensive.
        settings = yaml.safe_load(DEFAULT_MODELS_CONFIG.read_text())
        settings["models"]["logreg"]["C"] = [1.0]
        settings["models"]["tree"].update(max_depth=[3], min_samples_leaf=[1])
        settings["models"]["rf"].update(n_estimators=3, n_jobs=1, max_depth=[6], min_samples_leaf=[1])
        cls.settings_path = cls.root / "models.yaml"
        cls.settings_path.write_text(yaml.safe_dump(settings))
        cls.plot_path = cls.root / "evaluation.yaml"
        cls.plot_path.write_text(yaml.safe_dump({"plots": {"dpi": 45, "boundary_resolution": 20,
            "interpretation_feature_set": "dir2", "interpretation_model": "tree"}}))
        with contextlib.redirect_stdout(io.StringIO()):
            run_audit(cls.config)
            run_training(cls.config, cls.settings_path)

    def test_evaluation_outputs_and_no_refit(self):
        """Check exact test IDs, metric counts, artifact hashes and absence of fitting."""
        root = self.config["paths"]["results"]
        before = (root / "training_manifest.json").read_bytes()
        # A call to fit during evaluation must fail even if it accidentally goes unnoticed.
        with contextlib.redirect_stdout(io.StringIO()), \
                patch("sklearn.dummy.DummyClassifier.fit", side_effect=AssertionError("refit")), \
                patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("refit")), \
                patch("sklearn.tree.DecisionTreeClassifier.fit", side_effect=AssertionError("refit")), \
                patch("sklearn.ensemble.RandomForestClassifier.fit", side_effect=AssertionError("refit")):
            output = run_evaluation(self.config, self.plot_path, self.settings_path)
        manifest = json.loads((output / "evaluation_manifest.json").read_text())
        self.assertEqual(manifest["model_count"], 12)
        self.assertEqual(manifest["n_test"], 20)
        self.assertEqual(manifest["prediction_count"], 240)
        self.assertTrue(manifest["test_scored"])
        self.assertFalse(manifest["refit"])
        self.assertEqual(len(manifest["artifacts"]), 12)
        self.assertEqual((root / "training_manifest.json").read_bytes(), before)
        for name, digest in manifest["artifacts"].items():
            self.assertEqual(file_sha256(output / name), digest)
        pred = pd.read_csv(output / "tables/predictions.csv")
        scores = pd.read_csv(output / "tables/test_metrics.csv")
        confusion = pd.read_csv(output / "tables/confusion_matrices.csv")
        actions = pd.read_csv(output / "tables/per_action_metrics.csv")
        self.assertEqual(len(actions), 48)
        self.assertEqual(len(confusion), 192)
        for key, group in pred.groupby(["feature_set", "model"]):
            self.assertEqual(group.row_id.tolist(), list(range(80, 100)))
            self.assertEqual(group.actual.tolist(), [self.config["dataset"]["labels"][i % 4] for i in range(80, 100)])
            row = scores[(scores.feature_set == key[0]) & (scores.model == key[1])].iloc[0]
            self.assertAlmostEqual(row.accuracy, group.correct.mean())
            self.assertEqual(row.errors, int((~group.correct).sum()))
            self.assertEqual(confusion[(confusion.feature_set == key[0]) & (confusion.model == key[1])]["count"].sum(), 20)
        for name, digest in json.loads(before)["artifacts"].items():
            self.assertEqual(file_sha256(root / name), digest)

    def test_modified_pickle_rejected_before_loading(self):
        """Reject modified serialized bytes before any estimator is deserialized."""
        root = self.config["paths"]["results"]
        path = root / "models/dir2_tree.pkl"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"changed")
            with patch("src.heldout.pickle.load", side_effect=AssertionError("unsafe load")):
                with self.assertRaisesRegex(ValueError, "Training artifact hash mismatch"):
                    run_evaluation(self.config, self.plot_path, self.settings_path)
            self.assertFalse((root / "evaluation/evaluation_manifest.json").exists())
        finally:
            path.write_bytes(original)

    def test_modified_model_config_rejected(self):
        """Reject altered training configuration without refitting or scoring."""
        original = self.settings_path.read_bytes()
        try:
            self.settings_path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Model configuration differs"):
                run_evaluation(self.config, self.plot_path, self.settings_path)
        finally:
            self.settings_path.write_bytes(original)

    def test_stale_success_removed_on_invalid_split(self):
        """Ensure invalid frozen split removes a previous evaluation success marker."""
        root = self.config["paths"]["results"]
        marker = root / "evaluation/evaluation_manifest.json"
        marker.parent.mkdir(exist_ok=True)
        marker.write_text('{"status":"passed"}')
        path = root / "split_manifest.csv"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Split manifest hash mismatch"):
                run_evaluation(self.config, self.plot_path, self.settings_path)
            self.assertFalse(marker.exists())
        finally:
            path.write_bytes(original)
