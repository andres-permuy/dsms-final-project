"""Evaluate frozen Phase 4 estimators; never fit or select a model here."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.tree import plot_tree

from src.data import PROJECT_ROOT, file_sha256, load_verified_datasets
from src.evaluation import classification_metrics

DEFAULT_EVALUATION_CONFIG = PROJECT_ROOT / "config/evaluation.yaml"
MODEL_NAMES = {"dummy": "Majority", "logreg": "Logistic regression",
               "tree": "Decision tree", "rf": "Random forest"}


def verify_training(config, audit, split, models_config):
    """Verify frozen model artifacts, provenance, and selection records before loading.

    Args:
        config (dict): Shared project configuration.
        audit (dict): Verified Phase 1 audit.
        split (pd.DataFrame): Canonical split manifest.
        models_config (str | Path): Original Phase 4 grid configuration.

    Returns:
        tuple: Training manifest, selected-model metadata, selected validation rows.
    """
    # Require a successful training run on exactly the audited data and split.
    root = config["paths"]["results"]
    report = json.loads((root / "training_manifest.json").read_text())
    source_hashes = {key: val["sha256"] for key, val in audit["representations"].items()}
    if (report.get("status") != "passed" or report.get("test_scored") is not False
            or report.get("fit_partition") != "train"
            or report.get("selection_partition") != "validation"
            or report.get("source_sha256") != source_hashes
            or report.get("split_sha256") != audit["split_sha256"]
            or report.get("seed") != config["experiment"]["seed"]):
        raise ValueError("Training manifest does not match the frozen protocol")
    # Disallow changed model settings or incompatible serialized estimators.
    settings_path = PROJECT_ROOT / Path(models_config)
    if (file_sha256(settings_path) != report["models_config_sha256"]
            or yaml.safe_load(settings_path.read_text())["models"] != report["models_config"]):
        raise ValueError("Model configuration differs from Phase 4")
    for name, saved in report["package_versions"].items():
        if version(name) != saved:
            raise ValueError(f"Training dependency version differs: {name}")
    if platform.python_version_tuple()[:2] != tuple(report["python_version"].split(".")[:2]):
        raise ValueError("Training Python major/minor version differs")
    # The CLI is intentionally extended in Phase 5; training and metric modules stay frozen.
    for name in ("data.py", "models.py", "evaluation.py"):
        if file_sha256(PROJECT_ROOT / "src" / name) != report["code_sha256"][name]:
            raise ValueError(f"Training code hash differs: {name}")
    reps = config["dataset"]["representations"]
    expected_files = {"selected_params.json", "validation_metrics.csv"}
    expected_files.update(f"models/{rep}_{name}.pkl" for rep in reps for name in MODEL_NAMES)
    expected_files.update(f"tree_rules_{rep}.txt" for rep in reps)
    if set(report["artifacts"]) != expected_files:
        raise ValueError("Training artifact inventory differs from expected model grid")
    # Verify every expected artifact before any pickle deserialization.
    for name, digest in report["artifacts"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Training artifact hash mismatch: {name}")
    selected = json.loads((root / "selected_params.json").read_text())
    if (selected["source_sha256"] != source_hashes or selected["split_sha256"] != audit["split_sha256"]
            or selected["labels"] != config["dataset"]["labels"] or selected["refit"] is not False
            or selected["seed"] != report["seed"] or selected["selection_metric"] != "macro_f1"
            or selected["fit_partition"] != "train" or selected["selection_partition"] != "validation"
            or set(selected["models"]) != set(reps)):
        raise ValueError("Selected model metadata differs from the frozen protocol")
    metrics = pd.read_csv(root / "validation_metrics.csv")
    winners = metrics.loc[metrics["selected"] == True].copy()
    counts = split["partition"].value_counts()
    expected_pairs = {(rep, model) for rep in reps for model in MODEL_NAMES}
    if (len(metrics) != report["candidate_count"] or len(winners) != report["selected_count"]
            or len(winners) != len(expected_pairs)
            or set(zip(winners.feature_set, winners.model)) != expected_pairs
            or report["n_train"] != counts["train"] or report["n_validation"] != counts["validation"]
            or not (metrics.n_train == counts["train"]).all()
            or not (metrics.n_val == counts["validation"]).all()):
        raise ValueError("Validation inventory or partition counts differ")
    for rep, models in selected["models"].items():
        if set(models) != set(MODEL_NAMES):
            raise ValueError(f"Unexpected model families for {rep}")
        for name, entry in models.items():
            # Cross-check the selected candidate, feature order and artifact identity.
            path = f"models/{rep}_{name}.pkl"
            group = metrics[(metrics.feature_set == rep) & (metrics.model == name)]
            winner = group.loc[group.selected == True].iloc[0]
            if (entry["features"] != reps[rep]["features"] or entry["model_file"] != path
                    or entry["model_sha256"] != report["artifacts"][path]
                    or entry["candidate_id"] != winner.candidate_id
                    or entry["params"] != json.loads(winner.params_json)
                    or not np.isclose(winner.macro_f1, group.macro_f1.max(), rtol=0, atol=1e-12)
                    or not np.isclose(winner.macro_f1, entry["validation_macro_f1"], rtol=0, atol=1e-12)
                    or not np.isclose(winner.accuracy, entry["validation_accuracy"], rtol=0, atol=1e-12)):
                raise ValueError(f"Selected candidate differs: {rep}/{name}")
    return report, selected, winners


def save_figures(root, scores, per_action, confusion, models, frames, split, labels, settings):
    """Export comparison, error and interpretation figures from frozen results.

    Args:
        root (Path): Figure output directory.
        scores (pd.DataFrame): Aggregate test and saved development scores.
        per_action (pd.DataFrame): Per-action test metrics.
        confusion (pd.DataFrame): Long-format confusion counts and row fractions.
        models (dict): Locally loaded frozen estimators by (feature set, family).
        frames (dict): Verified dataset frames.
        split (pd.DataFrame): Frozen partition assignments.
        labels (list[str]): Fixed action ordering.
        settings (dict): Reporting settings.

    Returns:
        list[Path]: Exported figures.
    """
    # Use consistent display labels and a shared 0–100% score scale.
    root.mkdir(parents=True, exist_ok=True)
    dpi = settings["dpi"]
    paths = []
    reps = scores.sort_values("n_features").feature_set.unique().tolist()
    names = list(MODEL_NAMES)
    short = [label.replace("-", " ") for label in labels]
    colors = plt.get_cmap("tab10").colors
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        # Compare input dimensionality using the same held-out observations.
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for i, name in enumerate(names):
            data = scores[scores.model == name].sort_values("n_features")
            ax.plot(data.n_features, 100 * data.macro_f1, marker=["o", "s", "o", "x"][i],
                    linestyle=["-", "-", "-", "--"][i], markerfacecolor="none" if name == "tree" else colors[i],
                    markersize=9 if name == "tree" else 6, label=MODEL_NAMES[name], color=colors[i])
        ax.set(xlabel="Input dimensions (derived or raw)", ylabel="Test macro-F1 (%)", ylim=(0, 105),
               xticks=sorted(scores.n_features.unique()), title="Held-out performance vs. input dimensions")
        ax.grid(alpha=.2)
        ax.legend(loc="lower right")
        paths.append(root / "macro_f1_vs_dimensions.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Show accuracy and balanced accuracy together to expose imbalance effects.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", sharey=True)
        x = np.arange(len(reps))
        width = .18
        for ax, metric, title in zip(axes, ["accuracy", "balanced_accuracy"], ["Accuracy", "Balanced accuracy"]):
            for i, name in enumerate(names):
                data = scores[scores.model == name].set_index("feature_set").loc[reps]
                ax.bar(x + (i - 1.5) * width, 100 * data[metric], width, color=colors[i], label=MODEL_NAMES[name])
            ax.set(xticks=x, xticklabels=reps, ylim=(0, 105), title=title, ylabel="Test score (%)")
        axes[0].legend(fontsize=8, loc="lower right")
        paths.append(root / "model_comparison.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Confusion matrices share a row-normalized scale; annotate absolute counts.
        fig, axes = plt.subplots(len(reps), len(names), figsize=(15, 10), layout="constrained", squeeze=False)
        for r, rep in enumerate(reps):
            for c, name in enumerate(names):
                ax = axes[r, c]
                rows = confusion[(confusion.feature_set == rep) & (confusion.model == name)]
                matrix = rows["count"].to_numpy().reshape(len(labels), len(labels))
                fractions = rows["row_fraction"].to_numpy().reshape(matrix.shape)
                im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
                for i, j in np.ndindex(matrix.shape):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if fractions[i, j] > .55 else "black")
                ax.set(title=f"{rep} | {MODEL_NAMES[name]}", xticks=range(len(labels)), yticks=range(len(labels)),
                       xticklabels=short if r == len(reps)-1 else [], yticklabels=short if c == 0 else [])
                ax.tick_params(axis="x", rotation=55, labelsize=8)
                ax.tick_params(axis="y", labelsize=8)
        fig.colorbar(im, ax=axes, shrink=.65, label="Fraction of actual class")
        fig.supxlabel("Predicted action")
        fig.supylabel("Recorded action")
        paths.append(root / "confusion_matrices.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Display every action recall, not just averages dominated by common actions.
        order = [(rep, name) for rep in reps for name in names]
        recall = per_action.pivot(index=["feature_set", "model"], columns="action", values="recall").loc[order, labels]
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        im = ax.imshow(recall, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i, j in np.ndindex(recall.shape):
            val = recall.iloc[i, j]
            ax.text(j, i, f"{val:.1%}", ha="center", va="center", color="white" if val > .55 else "black")
        ax.set(xticks=range(len(labels)), xticklabels=short, yticks=range(len(order)),
               yticklabels=[f"{rep} | {MODEL_NAMES[name]}" for rep, name in order], title="Held-out recall by action")
        ax.tick_params(axis="x", rotation=25)
        fig.colorbar(im, ax=ax, label="Recall")
        paths.append(root / "per_action_recall.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Use saved training/validation diagnostics; never refit to produce this comparison.
        fig, axes = plt.subplots(1, len(reps), figsize=(14, 4.5), sharey=True, layout="constrained", squeeze=False)
        x = np.arange(len(names))
        width = .25
        for ax, rep in zip(axes[0], reps):
            data = scores[scores.feature_set == rep].set_index("model").loc[names]
            for i, (metric, label) in enumerate(zip(["train_macro_f1", "validation_macro_f1", "macro_f1"], ["Train", "Validation", "Test"])):
                ax.bar(x + (i-1)*width, 100*data[metric], width, label=label)
            ax.set(title=rep, xticks=x, xticklabels=names, ylim=(0, 105), ylabel="Macro-F1 (%)")
        axes[0, 0].legend(loc="lower right")
        paths.append(root / "generalization.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Plot the predeclared interpretable tree using actual fitted thresholds.
        rep, name = settings["interpretation_feature_set"], settings["interpretation_model"]
        tree = models[rep, name]
        fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
        plot_tree(tree, feature_names=tree.feature_names_in_.tolist(), class_names=tree.classes_.tolist(),
                  filled=True, rounded=True, precision=4, ax=ax, fontsize=9)
        ax.set_title(f"Frozen {rep} decision tree (training nodes)")
        paths.append(root / "learned_tree.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)

        # Visualize model predictions over the training-domain bounds, not test-selected ranges.
        features = tree.feature_names_in_.tolist()
        train_ids = split.loc[split.partition == "train", "row_id"]
        train = frames[rep].loc[train_ids, features]
        xx, yy = np.meshgrid(*[np.linspace(train[f].min(), train[f].max(), settings["boundary_resolution"]) for f in features])
        grid = pd.DataFrame({features[0]: xx.ravel(), features[1]: yy.ravel()})
        label_index = {label: i for i, label in enumerate(labels)}
        pred = np.array([label_index[v] for v in tree.predict(grid)]).reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
        cmap = ListedColormap(colors[:len(labels)])
        ax.contourf(xx, yy, pred, levels=np.arange(len(labels)+1)-.5, cmap=cmap, alpha=.25)
        for i, label in enumerate(labels):
            pts = frames[rep].loc[train_ids]
            pts = pts[pts.action == label]
            ax.scatter(pts[features[0]], pts[features[1]], s=8, alpha=.45, color=colors[i], label=short[i])
        ax.set(xlabel=f"{features[0]} (m)", ylabel=f"{features[1]} (m)", title="Learned action regions with training observations")
        ax.legend(fontsize=8, loc="upper right")
        paths.append(root / "decision_regions.png")
        fig.savefig(paths[-1], dpi=dpi)
        plt.close(fig)
    return paths


def run_evaluation(config, evaluation_config=DEFAULT_EVALUATION_CONFIG, models_config="config/models.yaml"):
    """Evaluate every frozen estimator on the independent test rows and export results.

    Args:
        config (dict): Shared project configuration.
        evaluation_config (str | Path): Reporting YAML path.
        models_config (str | Path): Original model-grid YAML path.

    Returns:
        Path: Evaluation output directory.
    """
    # Remove any stale success marker before validating inputs.
    results = config["paths"]["results"]
    root = results / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "evaluation_manifest.json"
    marker.unlink(missing_ok=True)
    frames, split, audit = load_verified_datasets(config)
    report, selected, winners = verify_training(config, audit, split, models_config)
    settings_path = PROJECT_ROOT / Path(evaluation_config)
    settings = yaml.safe_load(settings_path.read_text())["plots"]
    reps = config["dataset"]["representations"]
    labels = config["dataset"]["labels"]
    if (settings["interpretation_model"] != "tree" or settings["interpretation_feature_set"] not in reps
            or len(reps[settings["interpretation_feature_set"]]["features"]) != 2
            or not 20 <= settings["boundary_resolution"] <= 1000 or settings["dpi"] <= 0):
        raise ValueError("Invalid evaluation plotting configuration")
    # Score all and only the frozen test IDs; no calls to fit or hyperparameter search.
    test_ids = split.loc[split.partition == "test", "row_id"]
    models, scores, per_action, confusion, predictions = {}, [], [], [], []
    baseline = None
    for rep, entries in selected["models"].items():
        for name, entry in entries.items():
            # Pickle is trusted local output only; hashes detect changes, not malicious authorship.
            with (results / entry["model_file"]).open("rb") as stream:
                model = pickle.load(stream)
            features = entry["features"]
            if int(model.n_features_in_) != len(features) or set(model.classes_) != set(labels):
                raise ValueError(f"Frozen estimator schema differs: {rep}/{name}")
            if hasattr(model, "feature_names_in_") and model.feature_names_in_.tolist() != features:
                raise ValueError(f"Frozen estimator feature order differs: {rep}/{name}")
            models[rep, name] = model
            X = frames[rep].loc[test_ids, features]
            y = frames[rep].loc[test_ids, "action"]
            pred = model.predict(X)
            if name == "dummy":
                if baseline is not None and not np.array_equal(baseline, pred):
                    raise ValueError("Majority baseline differs across representations")
                baseline = pred
            # Compute identical metrics to Phase 4 and preserve the selected validation record.
            metric, actions = classification_metrics(y, pred, labels)
            key = {"feature_set": rep, "model": name}
            winner = winners[(winners.feature_set == rep) & (winners.model == name)].iloc[0]
            scores.append({**key, "n_features": len(features), "n_test": len(y), **metric,
                           "errors": int(np.sum(y.to_numpy() != pred)), "candidate_id": int(winner.candidate_id),
                           "train_macro_f1": float(winner.train_macro_f1), "validation_macro_f1": float(winner.macro_f1),
                           "validation_accuracy": float(winner.accuracy),
                           "train_test_gap": float(winner.train_macro_f1 - metric["macro_f1"]),
                           "validation_test_gap": float(winner.macro_f1 - metric["macro_f1"])})
            per_action.extend({**key, **action} for action in actions)
            matrix = confusion_matrix(y, pred, labels=labels)
            for i, j in np.ndindex(matrix.shape):
                confusion.append({**key, "actual": labels[i], "predicted": labels[j], "count": int(matrix[i,j]),
                                  "row_fraction": float(matrix[i,j]/matrix[i].sum()) if matrix[i].sum() else 0.0})
            predictions.extend({**key, "row_id": int(idx), "actual": actual, "predicted": guess,
                                "correct": actual == guess} for idx, actual, guess in zip(test_ids, y, pred))
            print(f"  {rep:5s} {name:6s} test macro-F1={metric['macro_f1']:.6f} accuracy={metric['accuracy']:.6f}")
    # Write tables, including an error-only view with directional context for interpretation.
    score_frame, action_frame, cm_frame, pred_frame = map(pd.DataFrame, [scores, per_action, confusion, predictions])
    errors = pred_frame.loc[~pred_frame.correct].merge(frames["dir2"].reset_index()[["row_id", "SD_front", "SD_left"]], on="row_id", validate="many_to_one")
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    outputs = []
    for name, table in {"test_metrics": score_frame, "per_action_metrics": action_frame,
                        "confusion_matrices": cm_frame, "predictions": pred_frame, "misclassified": errors}.items():
        path = tables / f"{name}.csv"
        table.to_csv(path, index=False)
        outputs.append(path)
    outputs.extend(save_figures(root / "figures", score_frame, action_frame, cm_frame, models, frames, split, labels, settings))
    # Ensure all Phase 4 artifacts remained unchanged and record the new outputs separately.
    for name, digest in report["artifacts"].items():
        if file_sha256(results / name) != digest:
            raise ValueError(f"Training artifact changed during evaluation: {name}")
    manifest = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
                "evaluation_partition": "test", "test_scored": True, "refit": False,
                "n_test": len(test_ids), "model_count": len(models), "prediction_count": len(pred_frame),
                "training_manifest_sha256": file_sha256(results / "training_manifest.json"),
                "source_sha256": report["source_sha256"], "split_sha256": report["split_sha256"],
                "evaluation_config_sha256": file_sha256(settings_path), "training_code_sha256": report["code_sha256"],
                "code_sha256": {p.name: file_sha256(p) for p in [Path(__file__), PROJECT_ROOT / "src/evaluation.py", PROJECT_ROOT / "src/run_experiments.py"]},
                "python_version": platform.python_version(), "package_versions": {**report["package_versions"], "matplotlib": version("matplotlib")},
                "artifacts": {p.relative_to(root).as_posix(): file_sha256(p) for p in outputs}}
    marker.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"EVALUATION PASSED: {len(models)} frozen models; {len(test_ids)} test rows each; {len(outputs)} artifacts")
    print(f"Evaluation outputs: {root}")
    return root
