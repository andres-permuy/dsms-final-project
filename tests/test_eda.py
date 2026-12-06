"""Phase 2 regression checks; all data used here are synthetic."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import yaml

from src.data import file_sha256, load_config, load_verified_datasets
from src.eda import DEFAULT_EDA_CONFIG, build_tables, run_eda, summarize_inputs
from src.run_experiments import run_audit


class EDATests(unittest.TestCase):
    """Check audit integrity, leakage boundaries, statistics and exports."""

    def setUp(self):
        """Create small aligned synthetic files and an audited chronological split."""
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
                    values = [str((row % 7) + column) for column in range(len(rep["features"]))]
                    stream.write(",".join([*values, self.labels[row % len(self.labels)]]) + "\n")
        self.settings = yaml.safe_load(DEFAULT_EDA_CONFIG.read_text())
        self.settings["plots"].update({"trace_rows": 20, "dpi": 72})
        self.eda_config = self.root / "eda.yaml"
        self.eda_config.write_text(yaml.safe_dump(self.settings))
        with contextlib.redirect_stdout(io.StringIO()):
            run_audit(self.config)

    def test_exact_input_ambiguity(self):
        """Separate repeated full rows from conflicting input vectors."""
        frame = pd.DataFrame({"x": [1, 1, 1, 2, 2, 3], "action": ["A", "A", "B", "B", "B", "A"]})
        result = summarize_inputs(frame, ["x"])
        self.assertEqual(result["unique_input_vectors"], 3)
        self.assertEqual(result["duplicate_input_rows"], 3)
        self.assertEqual(result["duplicate_full_rows"], 2)
        self.assertEqual(result["conflicting_input_vectors"], 1)
        self.assertEqual(result["rows_in_conflicting_groups"], 3)
        self.assertEqual(result["minimum_in_sample_lookup_errors"], 1)
        self.assertAlmostEqual(result["in_sample_lookup_accuracy_ceiling"], 5 / 6)

    def test_split_hash_mismatch(self):
        """Reject even a byte-only modification to the canonical manifest."""
        path = self.config["paths"]["results"] / "split_manifest.csv"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Split manifest hash mismatch"):
            load_verified_datasets(self.config)

    def test_source_hash_mismatch(self):
        """Reject a source byte change that leaves numeric data unchanged."""
        path = self.config["paths"]["raw"] / "sensor_readings_2.data"
        path.write_text(path.read_text().replace("0,1,", "0.0,1,", 1))
        with self.assertRaisesRegex(ValueError, "Source data or schema differs"):
            load_verified_datasets(self.config)

    def test_changed_split_config(self):
        """Reject an attempted change to the predeclared split settings."""
        self.config["split"]["gap_rows"] = 3
        with self.assertRaisesRegex(ValueError, "Split settings differ"):
            load_verified_datasets(self.config)

    def test_trace_bounds(self):
        """Prevent plotting any trace that extends outside training."""
        self.settings["plots"]["trace_rows"] = 59
        self.eda_config.write_text(yaml.safe_dump(self.settings))
        with self.assertRaisesRegex(ValueError, "entirely inside the training partition"):
            run_eda(self.config, self.eda_config)

    def test_eda_outputs_and_holdout_isolation(self):
        """Check full export and confirm changing holdout inputs cannot alter EDA tables."""
        with contextlib.redirect_stdout(io.StringIO()):
            output = run_eda(self.config, self.eda_config)
        report = json.loads((output / "eda_manifest.json").read_text())
        self.assertEqual(report["training_rows"], 58)
        self.assertEqual(report["analysis_partition"], "train")
        self.assertEqual(len(report["artifacts"]), 15)
        for name, digest in report["artifacts"].items():
            self.assertEqual(file_sha256(output / name), digest)
        stats = pd.read_csv(output / "tables/feature_statistics.csv")
        self.assertTrue((stats["count"] == 58).all())
        self.assertLess(stats["max"].max(), 30)
        # Save original training summaries before introducing large holdout-only values.
        original = {path.name: path.read_bytes() for path in (output / "tables").glob("*.csv")}
        for rep in self.config["dataset"]["representations"].values():
            path = self.config["paths"]["raw"] / rep["filename"]
            lines = path.read_text().splitlines()
            for row in range(58, len(lines)):
                fields = lines[row].split(",")
                lines[row] = ",".join([*(str(float(value) + 10000) for value in fields[:-1]), fields[-1]])
            path.write_text("\n".join(lines) + "\n")
        # Re-audit this new synthetic dataset with exactly the same split and labels.
        with contextlib.redirect_stdout(io.StringIO()):
            run_audit(self.config)
            output = run_eda(self.config, self.eda_config)
        for name, expected in original.items():
            self.assertEqual((output / "tables" / name).read_bytes(), expected, name)
        new_report = json.loads((output / "eda_manifest.json").read_text())
        self.assertEqual(report["artifacts"], new_report["artifacts"])
        self.assertNotEqual(report["source_sha256"], new_report["source_sha256"])

    def test_constant_feature_correlation(self):
        """Keep undefined correlations missing instead of treating them as zero."""
        frames, manifest, audit = load_verified_datasets(self.config)
        ids = manifest.loc[manifest["partition"] == "train", "row_id"]
        training = {name: frame.loc[ids].copy() for name, frame in frames.items()}
        training["raw24"]["US1"] = 1.0
        tables = build_tables(training, audit["partitions"], self.config)
        self.assertTrue(tables["correlation_raw24"]["US1"].isna().all())


if __name__ == "__main__":
    unittest.main()
