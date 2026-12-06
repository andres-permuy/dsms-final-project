"""Summarize the completed experiment without fitting or loading estimators."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data import DEFAULT_CONFIG, PROJECT_ROOT, file_sha256, load_config
from src.evaluation import classification_metrics


def verify_results(root):
    """Verify completed upstream manifests and every recorded artifact.

    Args:
        root (Path): Existing results directory.

    Returns:
        dict: Verified EDA, training and evaluation manifests.
    """
    # Bind the reports to the same original dataset and frozen partition.
    locations = {"eda": "eda/eda_manifest.json", "training": "training_manifest.json",
                 "evaluation": "evaluation/evaluation_manifest.json"}
    reports = {name: json.loads((root / path).read_text()) for name, path in locations.items()}
    train, test, eda = reports["training"], reports["evaluation"], reports["eda"]
    audit = json.loads((root / "data_audit.json").read_text())
    source = {name: item["sha256"] for name, item in audit["representations"].items()}
    split_hash = file_sha256(root / "split_manifest.csv")
    if (audit["status"] != "passed" or audit["split_sha256"] != split_hash
            or train["test_scored"] is not False or test["test_scored"] is not True
            or test["refit"] is not False or eda["analysis_partition"] != "train"
            or train["fit_partition"] != "train" or train["selection_partition"] != "validation"
            or test["evaluation_partition"] != "test"
            or test["training_manifest_sha256"] != file_sha256(root / locations["training"])):
        raise ValueError("Upstream experiment protocol mismatch")
    # Check hashes as bytes only; never deserialize the saved estimators.
    for name, report in reports.items():
        if (report["status"] != "passed" or report["split_sha256"] != split_hash
                or report["source_sha256"] != source):
            raise ValueError(f"Inconsistent upstream manifest: {name}")
        base = (root / locations[name]).parent
        for artifact, digest in report["artifacts"].items():
            if file_sha256(base / artifact) != digest:
                raise ValueError(f"Artifact hash mismatch: {name}/{artifact}")
    return reports


def build_tables(root, reports, settings):
    """Recalculate test metrics and construct engineering interpretation tables.

    Args:
        root (Path): Verified results directory.
        reports (dict): Upstream manifests returned by verify_results.
        settings (dict): Reporting configuration.

    Returns:
        dict[str, pd.DataFrame]: Performance, error-transition and EDA tables.
    """
    # Read selected validation records and actual saved predictions.
    selected = json.loads((root / "selected_params.json").read_text())
    labels = selected["labels"]
    val = pd.read_csv(root / "validation_metrics.csv").query("selected == True")
    base = root / "evaluation/tables"
    scores = pd.read_csv(base / "test_metrics.csv")
    predictions = pd.read_csv(base / "predictions.csv")
    split = pd.read_csv(root / "split_manifest.csv")
    test_ids = split.loc[split.partition == "test", "row_id"].to_numpy()
    key = ["feature_set", "model"]
    expected = {(rep, model) for rep, models in selected["models"].items() for model in models}
    if (set(map(tuple, scores[key].to_numpy())) != expected or len(scores) != len(expected)
            or set(map(tuple, val[key].to_numpy())) != expected or len(val) != len(expected)
            or set(map(tuple, predictions[key].drop_duplicates().to_numpy())) != expected
            or len(predictions) != reports["evaluation"]["prediction_count"]
            or len(test_ids) != reports["evaluation"]["n_test"]):
        raise ValueError("Unexpected prediction or model inventory")
    # Check exact test IDs and consistent targets across all model predictions.
    reference_labels = None
    for pair, group in predictions.groupby(key, sort=False):
        group = group.sort_values("row_id")
        if not np.array_equal(group.row_id.to_numpy(), test_ids):
            raise ValueError(f"Invalid held-out row IDs: {pair}")
        actual = group.actual.to_numpy()
        if reference_labels is None:
            reference_labels = actual
        elif not np.array_equal(actual, reference_labels):
            raise ValueError(f"Inconsistent recorded actions: {pair}")
        calculated, _ = classification_metrics(actual, group.predicted, labels)
        row = scores.set_index(key).loc[pair]
        correct = group.actual == group.predicted
        if (not np.array_equal(correct.to_numpy(), group.correct.to_numpy())
                or int((~correct).sum()) != row.errors or row.n_test != len(test_ids)
                or any(not np.isclose(value, row[metric], rtol=0, atol=1e-12)
                       for metric, value in calculated.items())):
            raise ValueError(f"Reported test metrics mismatch: {pair}")
    # Join the frozen validation scores and compute comparisons in percentage points.
    comparison = scores.merge(val[key + ["candidate_id", "macro_f1", "train_macro_f1"]],
                              on=key + ["candidate_id"], suffixes=("", "_selected"), validate="one_to_one")
    if (len(comparison) != len(expected)
            or not np.allclose(comparison.validation_macro_f1, comparison.macro_f1_selected, atol=1e-12, rtol=0)
            or not np.allclose(comparison.train_macro_f1, comparison.train_macro_f1_selected, atol=1e-12, rtol=0)):
        raise ValueError("Selected validation metrics mismatch")
    ref = settings["reference_representation"]
    focus = settings["focus_representation"]
    reference = scores.loc[scores.feature_set == ref].set_index("model")
    if reference.empty or focus not in scores.feature_set.values:
        raise ValueError("Unknown configured representation")
    comparison["dimension_reduction_pct"] = 100 * (1 - comparison.n_features / comparison.model.map(reference.n_features))
    comparison["test_f1_gain_vs_reference_pp"] = 100 * (comparison.macro_f1 - comparison.model.map(reference.macro_f1))
    comparison["train_test_gap_pp"] = 100 * (comparison.train_macro_f1 - comparison.macro_f1)
    comparison["validation_test_gap_pp"] = 100 * (comparison.validation_macro_f1 - comparison.macro_f1)
    comparison = comparison.drop(columns=["macro_f1_selected", "train_macro_f1_selected"])
    # Derive the error breakdown directly from the prediction records.
    subset = predictions[(predictions.feature_set == focus) & (predictions.model == settings["error_model"])]
    if subset.empty:
        raise ValueError("Unknown configured error model")
    errors = subset.loc[subset.actual != subset.predicted].groupby(["actual", "predicted"]).size()
    errors = errors.rename("count").reset_index().sort_values("count", ascending=False, kind="stable")
    errors["fraction_of_errors"] = errors["count"] / max(1, int(errors["count"].sum()))
    # Preserve the training-only ambiguity data; do not infer physical sensor removability.
    ambiguity = pd.read_csv(root / "eda/tables/input_ambiguity.csv")
    ambiguity["duplicate_input_pct"] = 100 * ambiguity.duplicate_input_rows / ambiguity.rows
    return {"performance_summary": comparison, "error_transitions": errors, "training_ambiguity": ambiguity}


def run_interpretation(config, settings_path):
    """Generate verified, compact interpretation artifacts from existing outputs.

    Args:
        config (dict): Loaded project configuration.
        settings_path (str | Path): Reporting YAML path.

    Returns:
        Path: Generated interpretation directory.
    """
    # Remove only a previous success marker; failed runs must not appear current.
    root = config["paths"]["results"]
    out = root / "interpretation"
    marker = out / "interpretation_manifest.json"
    marker.unlink(missing_ok=True)
    settings_path = PROJECT_ROOT / Path(settings_path)
    settings = yaml.safe_load(settings_path.read_text())
    reports = verify_results(root)
    tables = build_tables(root, reports, settings)
    # Save three compact tables and one focused error chart.
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    artifacts = {}
    for name, table in tables.items():
        path = out / "tables" / f"{name}.csv"
        table.to_csv(path, index=False)
        artifacts[str(path.relative_to(out))] = file_sha256(path)
    errors = tables["error_transitions"].sort_values("count")
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    if errors.empty:
        ax.text(.5, .5, "No classification errors", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        names = (errors.actual.str.replace("-", " ") + " → " + errors.predicted.str.replace("-", " "))
        bars = ax.barh(names, errors["count"], color="#36688D")
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, errors["count"].max() * 1.18)
        ax.set_xlabel("Held-out observations (count)")
        ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{settings['focus_representation']} / {settings['error_model']}: recorded → predicted\n"
                 f"{int(errors['count'].sum())} errors among {reports['evaluation']['n_test']} test observations")
    path = out / "figures/error_transitions.png"
    fig.savefig(path, dpi=settings["plot_dpi"])
    plt.close(fig)
    artifacts[str(path.relative_to(out))] = file_sha256(path)
    # Record provenance without changing any upstream files or scoring new models.
    report = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "refit": False, "new_predictions": False, "settings": settings,
              "settings_sha256": file_sha256(settings_path),
              "code_sha256": file_sha256(Path(__file__)),
              "upstream_manifest_sha256": {name: file_sha256(root / name) for name in
                  ("data_audit.json", "eda/eda_manifest.json", "training_manifest.json",
                   "evaluation/evaluation_manifest.json", "split_manifest.csv")},
              "verified_upstream_artifacts": sum(len(r["artifacts"]) for r in reports.values()),
              "prediction_count": reports["evaluation"]["prediction_count"], "artifacts": artifacts}
    marker.write_text(json.dumps(report, indent=2) + "\n")
    print(f"INTERPRETATION PASSED: {report['verified_upstream_artifacts']} upstream artifacts; "
          f"{report['prediction_count']} existing predictions; {len(artifacts)} new report artifacts")
    print(f"Interpretation outputs: {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--interpretation-config", default="config/interpretation.yaml")
    args = parser.parse_args()
    try:
        run_interpretation(load_config(args.config), args.interpretation_config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"INTERPRETATION failed: {error}\nDo not use prior interpretation outputs.\n")
