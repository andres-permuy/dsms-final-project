"""Fit and freeze the Phase 4 model grid without evaluating test observations."""

from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import pickle
import platform
import subprocess
import time
import warnings

import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.data import PROJECT_ROOT, file_sha256, load_verified_datasets
from src.evaluation import classification_metrics

DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "config" / "models.yaml"


def build_candidates(settings, seed):
    """Construct a fresh ordered candidate grid for every model family.

    Args:
        settings (dict): Contents of the models section in models.yaml.
        seed (int): Shared experiment random seed.

    Returns:
        dict[str, list]: Ordered (parameters, estimator) pairs per family.
    """
    # Keep an explicit supported model set so missing families cannot go unnoticed.
    if set(settings) != {"dummy", "logreg", "tree", "rf"}:
        raise ValueError("models.yaml must specify dummy, logreg, tree and rf")
    candidates = {}

    # The baseline learns only the most frequent training label.
    params = dict(settings["dummy"])
    if params != {"strategy": "most_frequent"}:
        raise ValueError("The baseline must use most_frequent")
    candidates["dummy"] = [(params, DummyClassifier(**params))]

    # Smaller C means stronger L2 regularization; fit scaling within the pipeline.
    options = dict(settings["logreg"])
    values = options.pop("C")
    if not values or any(value <= 0 for value in values):
        raise ValueError("Logistic regression needs positive C candidates")
    candidates["logreg"] = []
    for value in sorted(set(values)):
        params = {**options, "C": value, "random_state": seed}
        model = Pipeline([("scaler", StandardScaler()),
                          ("classifier", LogisticRegression(**params))])
        candidates["logreg"].append((params, model))

    # Order trees from shallow to deep, then larger to smaller minimum leaf size.
    for name, estimator in [("tree", DecisionTreeClassifier), ("rf", RandomForestClassifier)]:
        options = dict(settings[name])
        depths = options.pop("max_depth")
        leaves = options.pop("min_samples_leaf")
        if not depths or not leaves:
            raise ValueError(f"Empty parameter grid: {name}")
        depths = sorted(set(depths), key=lambda depth: (depth is None, depth or 0))
        leaves = sorted(set(leaves), reverse=True)
        candidates[name] = []
        for depth, leaf in product(depths, leaves):
            params = {**options, "max_depth": depth, "min_samples_leaf": leaf,
                      "random_state": seed}
            candidates[name].append((params, estimator(**params)))
    return candidates


def select_model(candidates, X_train, y_train, X_val, y_val, labels):
    """Fit candidates on training only and select by validation macro-F1.

    Args:
        candidates (list): Ordered (parameters, estimator) pairs, simplest first.
        X_train (pd.DataFrame): Training features, in configured order.
        y_train (pd.Series): Training actions.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation actions.
        labels (list[str]): Fixed action order for metrics.

    Returns:
        tuple[list[dict], dict, estimator]: Candidate scores, selected record and
            the original fitted winning estimator (no refit).
    """
    # Fail if convergence is inadequate instead of silently selecting a partial fit.
    records = []
    best_record = None
    best_model = None
    for candidate_id, (params, model) in enumerate(candidates):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(X_train, y_train)
            except ConvergenceWarning as error:
                raise ValueError(f"Model did not converge: {params}") from error

        # Evaluate only validation and optional training diagnostic scores.
        scores, _ = classification_metrics(y_val, model.predict(X_val), labels)
        train_scores, _ = classification_metrics(y_train, model.predict(X_train), labels)
        record = {"candidate_id": candidate_id, "params_json": json.dumps(params, sort_keys=True),
                  **scores, "train_macro_f1": train_scores["macro_f1"]}
        records.append(record)

        # Strict improvement preserves the simpler candidate on an exact tie.
        if best_record is None or record["macro_f1"] > best_record["macro_f1"]:
            best_record, best_model = record, model
    if best_model is None:
        raise ValueError("No model candidates supplied")
    return records, best_record, best_model


def run_training(config, models_config=DEFAULT_MODELS_CONFIG):
    """Train all configured representations and freeze selected estimators.

    Args:
        config (dict): Loaded shared project configuration.
        models_config (str | Path): Model-grid YAML, relative to repository root.

    Returns:
        Path: Directory containing validation metrics and the training manifest.
    """
    # Invalidate an earlier success marker before any work; do not consume partial runs.
    started = time.perf_counter()
    results = config["paths"]["results"]
    results.mkdir(parents=True, exist_ok=True)
    manifest_path = results / "training_manifest.json"
    manifest_path.unlink(missing_ok=True)

    # Verify the original bytes, audited schema and frozen partition assignments.
    frames, split, audit = load_verified_datasets(config)
    settings_path = PROJECT_ROOT / Path(models_config)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))["models"]
    seed = config["experiment"]["seed"]
    labels = config["dataset"]["labels"]
    train_ids = split.loc[split["partition"] == "train", "row_id"]
    val_ids = split.loc[split["partition"] == "validation", "row_id"]
    models_dir = results / "models"
    models_dir.mkdir(exist_ok=True)

    # Keep one explicit set of training and validation rows for every representation.
    source_hashes = {name: entry["sha256"] for name, entry in audit["representations"].items()}
    selected = {"selection_metric": "macro_f1", "fit_partition": "train",
                "selection_partition": "validation", "refit": False, "seed": seed,
                "labels": labels, "split_sha256": audit["split_sha256"],
                "source_sha256": source_hashes, "models": {}}
    all_records = []
    artifacts = {}
    baseline_pred = None
    for feature_set, representation in config["dataset"]["representations"].items():
        # Select only configured feature columns; row_id and action are never predictors.
        features = representation["features"]
        frame = frames[feature_set]
        X_train, y_train = frame.loc[train_ids, features], frame.loc[train_ids, "action"]
        X_val, y_val = frame.loc[val_ids, features], frame.loc[val_ids, "action"]
        selected["models"][feature_set] = {}

        # Build fresh estimators per representation; retain only the winning fitted object.
        for name, candidates in build_candidates(settings, seed).items():
            records, best, model = select_model(candidates, X_train, y_train, X_val, y_val, labels)
            for record in records:
                all_records.append({"feature_set": feature_set, "model": name, **record,
                                    "n_train": len(train_ids), "n_val": len(val_ids), "seed": seed,
                                    "selected": record["candidate_id"] == best["candidate_id"]})

            # Confirm the feature-independent baseline is identical across representations.
            if name == "dummy":
                prediction = model.predict(X_val).tolist()
                if baseline_pred is not None and prediction != baseline_pred:
                    raise ValueError("Majority baseline differs across representations")
                baseline_pred = prediction

            # Freeze the fitted object; later evaluation must load, not retrain, this model.
            model_path = models_dir / f"{feature_set}_{name}.pkl"
            with model_path.open("wb") as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
            relative = model_path.relative_to(results).as_posix()
            artifacts[relative] = file_sha256(model_path)
            classifier = model.named_steps["classifier"] if name == "logreg" else model
            entry = {"candidate_id": best["candidate_id"], "features": features,
                     "params": json.loads(best["params_json"]),
                     "estimator_params": classifier.get_params(deep=False),
                     "validation_macro_f1": best["macro_f1"],
                     "validation_accuracy": best["accuracy"],
                     "model_file": relative, "model_sha256": artifacts[relative]}
            if name == "logreg":
                entry["scaler_params"] = model.named_steps["scaler"].get_params(deep=False)
            if name == "tree":
                # Export human-readable learned splits in original distance units.
                rules = results / f"tree_rules_{feature_set}.txt"
                rules.write_text(export_text(model, feature_names=features, decimals=6,
                                             max_depth=model.get_depth()), encoding="utf-8")
                artifacts[rules.name] = file_sha256(rules)
                entry.update({"tree_depth": int(model.get_depth()), "tree_leaves": int(model.get_n_leaves()),
                              "rules_file": rules.name})
            selected["models"][feature_set][name] = entry
            print(f"  {feature_set:5s} {name:6s} validation macro-F1={best['macro_f1']:.6f} "
                  f"accuracy={best['accuracy']:.6f} ({len(records)} candidates)", flush=True)

    # Export the complete validation search and selected parameters in stable schemas.
    metrics_path = results / "validation_metrics.csv"
    pd.DataFrame(all_records).to_csv(metrics_path, index=False)
    params_path = results / "selected_params.json"
    params_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    for path in (metrics_path, params_path):
        artifacts[path.name] = file_sha256(path)

    # Record implementation, library versions and provenance for later verification.
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True,
                                capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    code_files = [Path(__file__), PROJECT_ROOT / "src" / "data.py",
                  PROJECT_ROOT / "src" / "evaluation.py", PROJECT_ROOT / "src" / "run_experiments.py"]
    report = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "git_commit": commit, "python_version": platform.python_version(),
              "package_versions": {name: version(name) for name in ("numpy", "pandas", "PyYAML", "scikit-learn", "scipy", "joblib", "threadpoolctl")},
              "seed": seed, "models_config": settings, "models_config_sha256": file_sha256(settings_path),
              "source_sha256": source_hashes, "split_sha256": audit["split_sha256"],
              "code_sha256": {path.name: file_sha256(path) for path in code_files},
              "fit_partition": "train", "selection_partition": "validation", "test_scored": False,
              "n_train": len(train_ids), "n_validation": len(val_ids),
              "candidate_count": len(all_records), "selected_count": sum(len(v) for v in selected["models"].values()),
              "runtime_seconds": time.perf_counter() - started, "artifacts": artifacts}
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"TRAINING PASSED: {report['candidate_count']} candidates; {report['selected_count']} frozen models")
    print(f"Validation outputs: {results}")
    return results
