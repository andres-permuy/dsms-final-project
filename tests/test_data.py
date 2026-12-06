"""Offline Phase 1 checks using temporary synthetic files, never real data."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import pandas as pd

from src.data import build_split, load_config, load_datasets, read_representation
from src.download_data import download_dataset
from src.run_experiments import run_audit


class DataPipelineTests(unittest.TestCase):
    """Exercise schema validation, alignment, split and provenance behavior."""

    def setUp(self):
        """Create full-size aligned synthetic fixtures in a temporary directory."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = load_config()
        self.root = Path(self.temp.name)
        self.config["paths"] = {"raw": self.root / "raw", "results": self.root / "results"}
        self.raw = self.config["paths"]["raw"]
        self.raw.mkdir()
        spec = self.config["dataset"]
        self.labels = spec["labels"]
        # Use artificial values and cyclic labels solely to exercise data handling.
        for name, rep in spec["representations"].items():
            with (self.raw / rep["filename"]).open("w", encoding="utf-8") as stream:
                for row in range(spec["expected_rows"]):
                    values = [str((row % 100) / 10 + column) for column in range(len(rep["features"]))]
                    stream.write(",".join([*values, self.labels[row % len(self.labels)]]) + "\n")

    def test_audit_and_exact_split(self):
        """Check output schemas, class support and exact agreed boundaries."""
        # Run the same audit entrypoint used by the real project.
        with contextlib.redirect_stdout(io.StringIO()):
            audit_path, split_path = run_audit(self.config)
        audit = json.loads(audit_path.read_text())
        split = pd.read_csv(split_path)
        self.assertEqual(audit["status"], "passed")
        self.assertTrue(audit["dir4_dir2_shared_features_match"])
        self.assertEqual(split["row_id"].tolist(), list(range(5456)))
        self.assertEqual(split["partition"].value_counts().to_dict(),
                         {"train": 3228, "validation": 1046, "test": 1092, "gap1": 45, "gap2": 45})
        self.assertEqual(split.iloc[[3227, 3228, 3273, 4319, 4364]]["partition"].tolist(),
                         ["train", "gap1", "validation", "gap2", "test"])

    def test_row_label_mismatch(self):
        """Reject an altered row label even when the label remains valid."""
        path = self.raw / "sensor_readings_2.data"
        path.write_text(path.read_text().replace(self.labels[0], self.labels[1], 1))
        with self.assertRaisesRegex(ValueError, "action mismatch"):
            load_datasets(self.config)

    def test_directional_mismatch(self):
        """Reject mismatching front/left measurements across files."""
        path = self.raw / "sensor_readings_2.data"
        path.write_text(path.read_text().replace("0.0,1.0,", "9.0,1.0,", 1))
        with self.assertRaisesRegex(ValueError, "shared feature mismatch"):
            load_datasets(self.config)

    def test_invalid_numeric_and_schema(self):
        """Reject nonfinite data, incorrect field counts and header rows."""
        path = self.root / "bad.data"
        for row, error in [("nan,Move-Forward", "nonfinite"),
                           ("1,2,Move-Forward", "expected 2 fields"),
                           ("feature,action", "invalid numeric")]:
            with self.subTest(row=row):
                path.write_text(row + "\n")
                with self.assertRaisesRegex(ValueError, error):
                    read_representation(path, ["sensor"], 1, [self.labels[0]])

    def test_whitespace_parsing(self):
        """Verify whitespace parsing preserves the first observation."""
        path = self.root / "whitespace.data"
        path.write_text("1.25  Move-Forward\n2.5\tSlight-Right-Turn\n")
        frame, audit = read_representation(path, ["sensor"], 2, self.labels[:2])
        self.assertEqual(frame["sensor"].tolist(), [1.25, 2.5])
        self.assertEqual(audit["separator"], "whitespace")

    def test_missing_training_class(self):
        """Stop before modeling if the training partition lacks a class."""
        actions = pd.Series([self.labels[0]] * 5456)
        with self.assertRaisesRegex(ValueError, "Training lacks classes"):
            build_split(actions, self.config)

    def test_download_and_provenance(self):
        """Exercise archive acquisition and manifest checks without internet."""
        # Create a local ZIP with the synthetic source files and remove originals.
        archive = self.root / "fixture.zip"
        with ZipFile(archive, "w") as output:
            for path in self.raw.glob("*.data"):
                output.write(path, arcname=f"nested/{path.name}")
                path.unlink()
        self.config["dataset"]["archive_url"] = archive.as_uri()
        self.assertEqual(len(download_dataset(self.config)), 3)
        self.assertEqual(download_dataset(self.config), [])
        with contextlib.redirect_stdout(io.StringIO()):
            audit_path, _ = run_audit(self.config)
        audit = json.loads(audit_path.read_text())
        self.assertIsNotNone(audit["download_provenance"])
        # A local byte change with unchanged parsed values must fail the hash check.
        path = self.raw / "sensor_readings_2.data"
        path.write_text(path.read_text().replace("0.0,1.0,", "0.00,1.0,", 1))
        with self.assertRaisesRegex(ValueError, "Download manifest mismatch"):
            run_audit(self.config)


if __name__ == "__main__":
    unittest.main()
