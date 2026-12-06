"""Project entrypoint for data audit, exploratory analysis and validation-only model selection and frozen test evaluation."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import platform
from importlib.metadata import version

from src.data import DEFAULT_CONFIG, PROJECT_ROOT, build_split, file_sha256, load_config, load_datasets


def run_audit(config):
    """Verify original data and save the canonical split and audit artifacts.

    Args:
        config (dict): Loaded configuration.

    Returns:
        tuple[Path, Path]: Paths to the audit JSON and split CSV.
    """
    # Verify all representations and construct one split shared by later models.
    frames, audit = load_datasets(config)
    manifest, support = build_split(frames["raw24"]["action"], config)
    spec = config["dataset"]
    raw_dir = config["paths"]["raw"]

    # Record provenance when available; do not invent a download date for manual files.
    provenance_path = raw_dir / "download_manifest.json"
    provenance = None
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        for entry in audit["representations"].values():
            recorded = provenance["files"].get(entry["filename"])
            if not recorded or recorded["sha256"] != entry["sha256"]:
                raise ValueError(f"Download manifest mismatch: {entry['filename']}")

    # Report class support, including absent holdout classes, without changing boundaries.
    warnings = [f"{partition}: absent class {label}"
                for partition in ("validation", "test")
                for label, count in support[partition]["class_counts"].items() if count == 0]
    audit.update({
        "status": "passed",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": spec["name"], "source_url": spec["source_url"],
        "archive_url": spec["archive_url"], "doi": spec["doi"],
        "citation": spec["citation"], "license": spec["license"],
        "raw_path": os.path.relpath(raw_dir, PROJECT_ROOT),
        "download_provenance": provenance,
        "provenance_note": ("Hashes match recorded download manifest" if provenance else
                            "Existing/manual files: retrieval date and origin not independently verified"),
        "expected_rows": spec["expected_rows"],
        "sample_rate_hz": spec["sample_rate_hz"],
        "labels": spec["labels"],
        "split_settings": config["split"],
        "partitions": support,
        "warnings": warnings,
        "discrepancies": [],
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in ("numpy", "pandas", "PyYAML")},
    })

    # Save only after the required data and split checks have passed.
    results = config["paths"]["results"]
    results.mkdir(parents=True, exist_ok=True)
    split_path = results / "split_manifest.csv"
    audit_path = results / "data_audit.json"
    manifest.to_csv(split_path, index=False)
    audit["split_sha256"] = file_sha256(split_path)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Print a compact audit summary for immediate local verification.
    print("Data audit PASSED")
    for name, entry in audit["representations"].items():
        print(f"  {name}: {entry['shape'][0]} rows, {len(entry['feature_names'])} features, "
              f"{entry['duplicate_rows']} duplicate rows ({entry['separator']} separated)")
    for name, entry in support.items():
        print(f"  {name:10s} [{entry['start']}:{entry['stop']}] {entry['rows']:5d} rows")
    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"Audit: {audit_path}\nSplit: {split_path}")
    return audit_path, split_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["audit", "eda", "train", "evaluate"], required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Project YAML path")
    parser.add_argument("--eda-config", default="config/eda.yaml", help="EDA YAML path")
    parser.add_argument("--models-config", default="config/models.yaml", help="Model-grid YAML path")
    parser.add_argument("--evaluation-config", default="config/evaluation.yaml", help="Evaluation YAML path")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.stage == "audit":
            run_audit(config)
        elif args.stage == "eda":
            from src.eda import run_eda
            run_eda(config, args.eda_config)
        elif args.stage == "train":
            from src.models import run_training
            run_training(config, args.models_config)
        else:
            from src.heldout import run_evaluation
            run_evaluation(config, args.evaluation_config, args.models_config)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(1, f"{args.stage.upper()} failed: {error}\nDo not use prior stage outputs until corrected.\n")
