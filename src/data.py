"""Load, verify and partition the aligned UCI wall-following datasets."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# Resolve relative paths independently of the caller's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "project.yaml"


def load_config(path=DEFAULT_CONFIG):
    """Read the shared YAML configuration and resolve repository paths.

    Args:
        path (str | Path): YAML file to load; relative paths use the repo root.

    Returns:
        dict: Configuration with absolute Path objects in its paths section.
    """
    # Read configuration once and keep all experiment settings together.
    with (PROJECT_ROOT / Path(path)).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    # Resolve paths from the repository, not the current working directory.
    config["paths"] = {
        name: (PROJECT_ROOT / value).resolve()
        for name, value in config["paths"].items()
    }
    return config


def file_sha256(path):
    """Calculate a SHA-256 fingerprint without changing a source file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Hexadecimal SHA-256 digest.
    """
    # Stream bytes to avoid reading arbitrarily large files into memory.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_representation(path, features, expected_rows, labels):
    """Parse a headerless sensor file and check its schema and values.

    Args:
        path (Path): Original UCI data file.
        features (list[str]): Ordered feature names from configuration.
        expected_rows (int): Expected number of observations.
        labels (list[str]): Allowed action labels.

    Returns:
        tuple[pd.DataFrame, dict]: Indexed observations and integrity metadata.

    Raises:
        ValueError: If the schema, numeric values or labels are invalid.
    """
    # Detect comma or whitespace separation without consuming the first row.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first_line = stream.readline()
        if not first_line.strip():
            raise ValueError(f"{path.name}: empty file or first row")
        separator = "comma" if "," in first_line else "whitespace"
        stream.seek(0)
        rows = (csv.reader(stream, strict=True) if separator == "comma"
                else (line.split() for line in stream))

        # Validate each record before constructing a numeric dataframe.
        records = []
        for line_number, row in enumerate(rows, start=1):
            if len(row) != len(features) + 1:
                raise ValueError(f"{path.name}:{line_number}: expected "
                                 f"{len(features) + 1} fields, got {len(row)}")
            try:
                values = [float(value) for value in row[:-1]]
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid numeric value") from error
            records.append([*values, row[-1].strip()])

    # Preserve acquisition order and reject missing, nonfinite or unknown data.
    frame = pd.DataFrame(records, columns=[*features, "action"])
    if len(frame) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, got {len(frame)}")
    if not np.isfinite(frame[features].to_numpy()).all():
        raise ValueError(f"{path.name}: nonfinite or missing sensor values")
    observed = set(frame["action"])
    if observed != set(labels):
        raise ValueError(f"{path.name}: unexpected labels {sorted(observed - set(labels))}; "
                         f"missing labels {sorted(set(labels) - observed)}")
    frame.index.name = "row_id"

    # Summarize integrity without altering duplicate or unusual observations.
    audit = {
        "filename": path.name,
        "sha256": file_sha256(path),
        "shape": list(frame.shape),
        "separator": separator,
        "feature_names": features,
        "missing_values": int(frame.isna().sum().sum()),
        "finite_features": True,
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_counts": frame["action"].value_counts().reindex(labels, fill_value=0).to_dict(),
        "feature_min": frame[features].min().to_dict(),
        "feature_max": frame[features].max().to_dict(),
    }
    return frame, audit


def load_datasets(config):
    """Load every representation and verify their common observation order.

    Args:
        config (dict): Loaded project configuration.

    Returns:
        tuple[dict[str, pd.DataFrame], dict]: Dataframes and integrity report.

    Raises:
        ValueError: If row labels or common directional features disagree.
    """
    # Read the three original files with their explicit feature schemas.
    spec = config["dataset"]
    frames, audits = {}, {}
    for name, representation in spec["representations"].items():
        path = config["paths"]["raw"] / representation["filename"]
        frames[name], audits[name] = read_representation(
            path, representation["features"], spec["expected_rows"], spec["labels"]
        )

    # Compare labels at identical row positions, never join on repeated labels.
    reference = frames["raw24"]["action"]
    for name, frame in frames.items():
        mismatch = np.flatnonzero(frame["action"].to_numpy() != reference.to_numpy())
        if mismatch.size:
            raise ValueError(f"{name}: action mismatch at row_id {mismatch[0]}")

    # The two directional features must equal the corresponding four-file columns.
    common = spec["representations"]["dir2"]["features"]
    difference = np.abs(frames["dir4"][common].to_numpy() - frames["dir2"][common].to_numpy())
    max_difference = float(difference.max())
    if max_difference > spec["alignment_atol"]:
        raise ValueError(f"dir4/dir2: shared feature mismatch; max difference {max_difference}")

    # Record the exact checks; repeated labels cannot independently prove raw24 alignment.
    return frames, {
        "representations": audits,
        "rowwise_labels_match": True,
        "dir4_dir2_shared_features_match": True,
        "dir4_dir2_max_abs_difference": max_difference,
        "alignment_atol": spec["alignment_atol"],
        "alignment_limitation": "Raw24 order relies on UCI documentation and label checks; no independent timestamps or lap IDs.",
    }


def build_split(actions, config):
    """Build the frozen chronological split and verify class support.

    Args:
        actions (pd.Series): Aligned action labels indexed by zero-based row ID.
        config (dict): Shared configuration containing split settings.

    Returns:
        tuple[pd.DataFrame, dict]: Split manifest and class-support summary.

    Raises:
        ValueError: If split settings are invalid or training lacks a class.
    """
    # Derive end-exclusive boundaries from the agreed fractions and gap length.
    settings = config["split"]
    n_rows = len(actions)
    first = int(settings["train_fraction"] * n_rows)
    second = int(settings["validation_end_fraction"] * n_rows)
    gap = settings["gap_rows"]
    if (not isinstance(gap, int) or gap < 0 or
            not 0 < first - gap <= first < second - gap <= second < n_rows):
        raise ValueError("Invalid chronological split settings")
    if not np.array_equal(actions.index.to_numpy(), np.arange(n_rows)):
        raise ValueError("Expected consecutive zero-based row IDs")

    # Assign each row once, keeping gap rows in the manifest but out of models.
    boundaries = {
        "train": (0, first - gap),
        "gap1": (first - gap, first),
        "validation": (first, second - gap),
        "gap2": (second - gap, second),
        "test": (second, n_rows),
    }
    manifest = pd.DataFrame({"row_id": np.arange(n_rows), "partition": ""})
    support = {}
    labels = config["dataset"]["labels"]
    for name, (start, stop) in boundaries.items():
        manifest.iloc[start:stop, 1] = name
        counts = actions.iloc[start:stop].value_counts().reindex(labels, fill_value=0)
        support[name] = {"start": start, "stop": stop, "rows": stop - start,
                         "class_counts": counts.to_dict()}

    # Do not silently change the frozen boundaries if a class is missing.
    if (manifest["partition"] == "").any():
        raise ValueError("Split contains unassigned rows")
    missing = [label for label, count in support["train"]["class_counts"].items() if count == 0]
    if missing:
        raise ValueError(f"Training lacks classes {missing}; review protocol before modeling")
    return manifest, support


def load_verified_datasets(config):
    """Verify Phase 1 artifacts and return data with the frozen manifest.

    Args:
        config (dict): Loaded project configuration.

    Returns:
        tuple: Dataset frames, canonical split dataframe, and saved audit dict.

    Raises:
        ValueError: If the audited sources, split or configuration have changed.
        OSError: If required audit artifacts or source files are missing.
    """
    # Require a successful prior audit rather than silently creating a new split.
    results = config["paths"]["results"]
    audit = json.loads((results / "data_audit.json").read_text(encoding="utf-8"))
    split_path = results / "split_manifest.csv"
    if audit.get("status") != "passed":
        raise ValueError("Phase 1 audit has not passed")
    if audit.get("split_sha256") != file_sha256(split_path):
        raise ValueError("Split manifest hash mismatch")
    if audit.get("split_settings") != config["split"]:
        raise ValueError("Split settings differ from the audited configuration")

    # Revalidate the source files, then compare their hashes and schemas.
    frames, current = load_datasets(config)
    if audit.get("representations") != current["representations"]:
        raise ValueError("Source data or schema differs from the Phase 1 audit")
    if (audit.get("labels") != config["dataset"]["labels"] or
            audit.get("sample_rate_hz") != config["dataset"]["sample_rate_hz"]):
        raise ValueError("Dataset labels or sampling rate differ from the audit")

    # Check the saved row IDs and partitions against the frozen protocol.
    manifest = pd.read_csv(split_path)
    expected, support = build_split(frames["raw24"]["action"], config)
    if not manifest.equals(expected) or audit.get("partitions") != support:
        raise ValueError("Saved split or class support differs from the frozen protocol")
    return frames, manifest, audit