"""Regression tests for report-only analysis; no model fitting or raw data required."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.data import file_sha256
from src.interpretation import build_tables, verify_results


class InterpretationTests(unittest.TestCase):
    """Check manifest integrity, metric reconstruction and error summaries."""

    def setUp(self):
        """Create a tiny internally consistent experiment in a temporary directory."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        root = self.root
        for name in ("eda/tables", "evaluation/tables"):
            (root / name).mkdir(parents=True)
        # Two test rows, two classes and two feature representations.
        pd.DataFrame({"row_id": [0, 1, 2], "partition": ["train", "test", "test"]}).to_csv(
            root / "split_manifest.csv", index=False)
        labels = ["A", "B"]
        models = {rep: {"logreg": {}} for rep in ("raw24", "dir2")}
        (root / "selected_params.json").write_text(json.dumps({"labels": labels, "models": models}))
        predictions, metrics, validation = [], [], []
        for rep, dim, pred in (("raw24", 24, ["A", "A"]), ("dir2", 2, ["A", "B"])):
            accuracy, f1 = (0.5, 1/3) if rep == "raw24" else (1., 1.)
            for row_id, actual, predicted in zip([1, 2], labels, pred):
                predictions.append(dict(feature_set=rep, model="logreg", row_id=row_id,
                                        actual=actual, predicted=predicted, correct=actual == predicted))
            metrics.append(dict(feature_set=rep, model="logreg", n_features=dim, n_test=2,
                                macro_f1=f1, accuracy=accuracy, balanced_accuracy=accuracy,
                                errors=int(2*(1-accuracy)), candidate_id=0, train_macro_f1=1.,
                                validation_macro_f1=f1))
            validation.append(dict(feature_set=rep, model="logreg", candidate_id=0, selected=True,
                                   macro_f1=f1, train_macro_f1=1.))
        pd.DataFrame(predictions).to_csv(root / "evaluation/tables/predictions.csv", index=False)
        pd.DataFrame(metrics).to_csv(root / "evaluation/tables/test_metrics.csv", index=False)
        pd.DataFrame(validation).to_csv(root / "validation_metrics.csv", index=False)
        pd.DataFrame({"representation": ["raw24", "dir2"], "rows": [1, 1],
                      "duplicate_input_rows": [0, 0]}).to_csv(root / "eda/tables/input_ambiguity.csv", index=False)
        # Build linked manifests using the hashes of the fixture's actual bytes.
        common = {"status": "passed", "split_sha256": file_sha256(root / "split_manifest.csv")}
        source = {"raw24": "fixture", "dir2": "fixture"}
        (root / "data_audit.json").write_text(json.dumps({**common, "representations": {
            rep: {"sha256": digest} for rep, digest in source.items()}}))
        common["source_sha256"] = source
        for folder, name, files, extra in (
            ("eda", "eda_manifest.json", ["tables/input_ambiguity.csv"], {"analysis_partition": "train"}),
            ("", "training_manifest.json", ["selected_params.json", "validation_metrics.csv"],
             {"test_scored": False, "fit_partition": "train", "selection_partition": "validation"}),
            ("evaluation", "evaluation_manifest.json", ["tables/predictions.csv", "tables/test_metrics.csv"],
             {"test_scored": True, "refit": False, "evaluation_partition": "test", "n_test": 2,
              "prediction_count": 4}),
        ):
            base = root / folder
            if folder == "evaluation":
                extra["training_manifest_sha256"] = file_sha256(root / "training_manifest.json")
            (base / name).write_text(json.dumps({**common, **extra, "artifacts": {
                file: file_sha256(base / file) for file in files}}))
        self.settings = {"reference_representation": "raw24", "focus_representation": "dir2",
                         "error_model": "logreg"}

    def test_summary_math(self):
        """Reconstruct metrics and verify dimensionality and percentage-point gains."""
        tables = build_tables(self.root, verify_results(self.root), self.settings)
        row = tables["performance_summary"].query("feature_set == 'dir2'").iloc[0]
        self.assertAlmostEqual(row.dimension_reduction_pct, 100*(1-2/24))
        self.assertAlmostEqual(row.test_f1_gain_vs_reference_pp, 100*(1-1/3))
        self.assertTrue(tables["error_transitions"].empty)

    def test_tampered_artifact(self):
        """Reject a modified upstream result before doing any calculations."""
        with (self.root / "validation_metrics.csv").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
            verify_results(self.root)

    def test_prediction_metric_mismatch(self):
        """Reject inconsistent saved scores even if the manifest is rehashed."""
        path = self.root / "evaluation/tables/test_metrics.csv"
        scores = pd.read_csv(path)
        scores.loc[0, "macro_f1"] = .9
        scores.to_csv(path, index=False)
        marker = self.root / "evaluation/evaluation_manifest.json"
        report = json.loads(marker.read_text())
        report["artifacts"]["tables/test_metrics.csv"] = file_sha256(path)
        marker.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "Reported test metrics mismatch"):
            build_tables(self.root, verify_results(self.root), self.settings)
