"""Model selection and provenance regression tests on synthetic data only."""

import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from src.data import file_sha256, load_config
from src.models import DEFAULT_MODELS_CONFIG, build_candidates, run_training, select_model
from src.run_experiments import run_audit


class ModelTests(unittest.TestCase):
    """Check grid coverage, tie handling, fit boundaries and frozen outputs."""

    def setUp(self):
        """Construct an aligned 100-row audited synthetic dataset."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = load_config()
        self.config["paths"] = {"raw": self.root / "raw", "results": self.root / "results"}
        self.config["dataset"]["expected_rows"] = 100
        self.config["split"]["gap_rows"] = 2
        self.config["paths"]["raw"].mkdir()
        self.labels = self.config["dataset"]["labels"]
        for rep in self.config["dataset"]["representations"].values():
            path = self.config["paths"]["raw"] / rep["filename"]
            with path.open("w", encoding="utf-8") as stream:
                for row in range(100):
                    values = [str((row % 4) + (row % 7) / 10 + column)
                              for column in range(len(rep["features"]))]
                    stream.write(",".join([*values, self.labels[row % 4]]) + "\n")
        # Use the production grids with fewer trees for fast offline tests.
        self.settings = yaml.safe_load(DEFAULT_MODELS_CONFIG.read_text())
        self.settings["models"]["rf"].update({"n_estimators": 3, "n_jobs": 1})
        self.settings_path = self.root / "models.yaml"
        self.settings_path.write_text(yaml.safe_dump(self.settings))
        with contextlib.redirect_stdout(io.StringIO()):
            run_audit(self.config)

    def test_production_grid(self):
        """Check all 22 candidates and the prescribed simplicity ordering."""
        settings = yaml.safe_load(DEFAULT_MODELS_CONFIG.read_text())["models"]
        candidates = build_candidates(settings, 42)
        self.assertEqual({k: len(v) for k, v in candidates.items()},
                         {"dummy": 1, "logreg": 3, "tree": 12, "rf": 6})
        self.assertEqual([params["C"] for params, _ in candidates["logreg"]], [0.1, 1.0, 10.0])
        self.assertEqual(candidates["tree"][0][0]["max_depth"], 2)
        self.assertEqual(candidates["tree"][0][0]["min_samples_leaf"], 10)
        self.assertIsNone(candidates["rf"][-1][0]["max_depth"])

    def test_exact_tie_and_training_scaler(self):
        """Select smaller C on ties and ensure the scaler sees training only."""
        candidates = build_candidates(self.settings["models"], 42)["logreg"]
        X_train = pd.DataFrame({"x": [1.0] * 8})
        X_val = pd.DataFrame({"x": [500.0] * 4})
        records, best, model = select_model(candidates, X_train, pd.Series(self.labels * 2),
                                            X_val, pd.Series(self.labels), self.labels)
        self.assertEqual(len({record["macro_f1"] for record in records}), 1)
        self.assertEqual(best["candidate_id"], 0)
        self.assertEqual(model.named_steps["classifier"].C, 0.1)
        np.testing.assert_allclose(model.named_steps["scaler"].mean_, [1.0])
        self.assertEqual(model.named_steps["scaler"].n_samples_seen_, 8)

    def test_training_freeze_and_test_isolation(self):
        """Verify 12 frozen models and unchanged selection after test/gap perturbations."""
        with contextlib.redirect_stdout(io.StringIO()):
            results = run_training(self.config, self.settings_path)
        report = json.loads((results / "training_manifest.json").read_text())
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["test_scored"])
        self.assertEqual(report["candidate_count"], 66)
        self.assertEqual(report["selected_count"], 12)
        self.assertEqual(len(report["artifacts"]), 17)
        for name, digest in report["artifacts"].items():
            self.assertEqual(file_sha256(results / name), digest)
        metrics = pd.read_csv(results / "validation_metrics.csv")
        self.assertEqual(int(metrics["selected"].sum()), 12)
        self.assertTrue((metrics["n_train"] == 58).all())
        self.assertTrue((metrics["n_val"] == 18).all())
        for _, group in metrics.groupby(["feature_set", "model"]):
            self.assertEqual(group.loc[group["selected"], "macro_f1"].item(), group["macro_f1"].max())
        self.assertFalse((results / "predictions.csv").exists())
        # Only load a trusted model created within this test process.
        with (results / "models" / "dir2_logreg.pkl").open("rb") as stream:
            model = pickle.load(stream)
        self.assertEqual(model.named_steps["scaler"].n_samples_seen_, 58)
        self.assertEqual(model.feature_names_in_.tolist(), ["SD_front", "SD_left"])

        # Modify excluded gap/test inputs, retain their row labels and audit the fixture again.
        original = (results / "validation_metrics.csv").read_bytes()
        for rep in self.config["dataset"]["representations"].values():
            path = self.config["paths"]["raw"] / rep["filename"]
            rows = path.read_text().splitlines()
            for i in [58, 59, *range(78, 100)]:
                cells = rows[i].split(",")
                rows[i] = ",".join([str(float(value) + 1000) for value in cells[:-1]] + [cells[-1]])
            path.write_text("\n".join(rows) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            run_audit(self.config)
            run_training(self.config, self.settings_path)
        self.assertEqual((results / "validation_metrics.csv").read_bytes(), original)

    def test_failed_audit_clears_success_marker(self):
        """Invalidate stale training manifests if frozen input verification fails."""
        results = self.config["paths"]["results"]
        marker = results / "training_manifest.json"
        marker.write_text('{"status":"passed"}')
        path = results / "split_manifest.csv"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Split manifest hash mismatch"):
            run_training(self.config, self.settings_path)
        self.assertFalse(marker.exists())
