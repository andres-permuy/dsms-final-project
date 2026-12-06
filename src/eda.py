"""Training-only exploratory data analysis for aligned wall-following data."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
# Use a non-interactive backend, including in the isolated development shell.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data import PROJECT_ROOT, file_sha256, load_verified_datasets

DEFAULT_EDA_CONFIG = PROJECT_ROOT / "config" / "eda.yaml"


def summarize_inputs(frame, features):
    """Describe exact input repetitions and conflicting recorded actions.

    Args:
        frame (pd.DataFrame): Training rows including the action label.
        features (list[str]): Ordered input columns; never include the label.

    Returns:
        dict: Repetition, ambiguity and in-sample majority-agreement statistics.
    """
    # Count each exact feature vector by its observed action labels.
    counts = frame.groupby(features + ["action"], sort=False).size()
    totals = counts.groupby(level=list(range(len(features))), sort=False).sum()
    winners = counts.groupby(level=list(range(len(features))), sort=False).max()
    label_counts = counts.groupby(level=list(range(len(features))), sort=False).size()
    conflicts = label_counts > 1
    n_rows = len(frame)

    # The best deterministic lookup on these same rows gets the majority label per vector.
    errors = int((totals - winners).sum())
    return {
        "rows": n_rows,
        "unique_input_vectors": len(totals),
        "duplicate_input_rows": n_rows - len(totals),
        "duplicate_full_rows": int(frame[features + ["action"]].duplicated().sum()),
        "conflicting_input_vectors": int(conflicts.sum()),
        "rows_in_conflicting_groups": int(totals[conflicts].sum()),
        "conflicting_row_fraction": float(totals[conflicts].sum() / n_rows),
        "minimum_in_sample_lookup_errors": errors,
        "in_sample_lookup_accuracy_ceiling": float(1 - errors / n_rows),
    }


def build_tables(training, support, config):
    """Compute exploratory tables using training data and split label counts.

    Args:
        training (dict[str, pd.DataFrame]): Training-only representations.
        support (dict): Audited per-partition label support (all partitions).
        config (dict): Shared project configuration.

    Returns:
        dict[str, pd.DataFrame]: Named tables ready to export as CSV.
    """
    labels = config["dataset"]["labels"]
    # Preserve class order and report zero support explicitly, including gap rows.
    class_rows = [{"partition": partition, "action": label,
                   "count": info["class_counts"][label], "partition_rows": info["rows"],
                   "fraction": info["class_counts"][label] / info["rows"] if info["rows"] else 0.0}
                  for partition, info in support.items() for label in labels]
    tables = {"class_support": pd.DataFrame(class_rows)}
    stats, by_action, ambiguity = [], [], []

    # Describe each representation independently, retaining every training row.
    for name, frame in training.items():
        features = config["dataset"]["representations"][name]["features"]
        summary = frame[features].describe().T.rename_axis("feature").reset_index()
        summary.insert(0, "representation", name)
        stats.append(summary)
        # Class-conditioned statistics complement the visual scatter plot.
        grouped = (frame.groupby("action")[features]
                   .agg(["count", "mean", "std", "median", "min", "max"])
                   .stack(level=0, future_stack=True).rename_axis(["action", "feature"]).reset_index())
        grouped.insert(0, "representation", name)
        by_action.append(grouped)
        ambiguity.append({"representation": name, "feature_count": len(features),
                          **summarize_inputs(frame, features)})
        # Constant features yield undefined Pearson correlations; retain NaN rather than inventing zero.
        tables[f"correlation_{name}"] = frame[features].corr(method="pearson").rename_axis("feature").reset_index()

    tables["feature_statistics"] = pd.concat(stats, ignore_index=True)
    tables["feature_by_action"] = pd.concat(by_action, ignore_index=True)
    tables["input_ambiguity"] = pd.DataFrame(ambiguity)
    return tables


def save_figures(training, tables, config, settings, output):
    """Render deterministic EDA figures using only permitted data.

    Args:
        training (dict[str, pd.DataFrame]): Training-only representations.
        tables (dict[str, pd.DataFrame]): EDA tables and split support metadata.
        config (dict): Shared project configuration.
        settings (dict): EDA plot settings from YAML.
        output (Path): Figure output directory.

    Returns:
        list[Path]: Generated figure files.
    """
    labels = config["dataset"]["labels"]
    plots = settings["plots"]
    paths = []

    # Keep figure formatting consistent and close every figure after saving.
    def save(fig, name):
        """Save one figure and release its resources.

        Args:
            fig (Figure): Matplotlib figure.
            name (str): Output filename.
        """
        path = output / name
        fig.savefig(path, dpi=plots["dpi"], bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    # Compare action proportions without examining holdout input measurements.
    support = tables["class_support"]
    partitions = ["train", "validation", "test"]
    fractions = support.pivot(index="partition", columns="action", values="fraction").loc[partitions, labels]
    ax = fractions.plot.bar(stacked=True, figsize=(9, 4.5), rot=0)
    ax.set(title="Recorded action distribution by partition (label support only)",
           ylabel="Fraction of partition", xlabel="Chronological partition", ylim=(0, 1))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save(ax.figure, "class_distribution.png")

    # Show training measurement distributions for each raw and directional channel.
    for name, frame in training.items():
        features = config["dataset"]["representations"][name]["features"]
        fig, ax = plt.subplots(figsize=(max(7, len(features) * 0.43), 4.5))
        ax.boxplot([frame[col].to_numpy() for col in features], tick_labels=features)
        ax.tick_params(axis="x", labelrotation=45)
        ax.set(title=f"Training distance distributions — {name}", ylabel="Distance reading")
        save(fig, f"feature_distributions_{name}.png")

    # Plot Pearson correlations in the original raw sensor channel order.
    correlation = tables["correlation_raw24"].set_index("feature")
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(np.ma.masked_invalid(correlation.to_numpy()), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
    ax.set_yticks(range(len(correlation.index)), correlation.index)
    ax.set_title("Training raw sensor Pearson correlations (blank = undefined)")
    fig.colorbar(image, ax=ax, label="Pearson r")
    save(fig, "sensor_correlation.png")

    # Visualize the two retained directional features by recorded action.
    frame = training[plots["scatter_representation"]]
    x, y = plots["scatter_features"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label in labels:
        subset = frame.loc[frame["action"] == label]
        ax.scatter(subset[x], subset[y], s=12, alpha=0.5, label=label)
    ax.set(title="Training directional inputs by recorded action", xlabel=x, ylabel=y)
    ax.legend(loc="best")
    save(fig, "directional_scatter.png")

    # Plot a predetermined contiguous training segment, with time inferred from sample rate.
    start, length = plots["trace_start"], plots["trace_rows"]
    segment = training[plots["trace_representation"]].iloc[start:start + length]
    seconds = segment.index.to_numpy() / config["dataset"]["sample_rate_hz"]
    fig, (ax, action_ax) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1]})
    for feature in plots["trace_features"]:
        ax.plot(seconds, segment[feature], label=feature)
    ax.set(title=f"Training sequence — rows {segment.index[0]}–{segment.index[-1]}", ylabel="Distance reading")
    ax.legend(ncol=2)
    action_ax.step(seconds, pd.Categorical(segment["action"], categories=labels).codes, where="post")
    action_ax.set_yticks(range(len(labels)), labels)
    action_ax.set(xlabel="Elapsed seconds from first dataset row (nominal)", ylabel="Action")
    save(fig, "sensor_trace.png")

    # Contrast exact input ambiguity without presenting it as a test-set error rate.
    ambiguity = tables["input_ambiguity"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(ambiguity["representation"], 100 * ambiguity["conflicting_row_fraction"])
    ax.set(title="Training rows sharing identical inputs but conflicting actions",
           ylabel="Rows in conflicting groups (%)", ylim=(0, 100))
    save(fig, "input_ambiguity.png")
    return paths


def run_eda(config, eda_config=DEFAULT_EDA_CONFIG):
    """Verify Phase 1, analyze training data and export reproducible EDA artifacts.

    Args:
        config (dict): Loaded shared configuration.
        eda_config (str | Path): EDA YAML path, relative to repository root if needed.

    Returns:
        Path: EDA output directory, containing a successful run manifest.
    """
    # Read settings and refuse stale or modified Phase 1 data/split artifacts.
    settings_path = PROJECT_ROOT / Path(eda_config)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    frames, manifest, audit = load_verified_datasets(config)
    train_ids = manifest.loc[manifest["partition"] == "train", "row_id"].to_numpy()
    training = {name: frame.loc[train_ids].copy() for name, frame in frames.items()}
    del frames

    # Check visualization settings before producing any files.
    plots = settings["plots"]
    start, length = plots["trace_start"], plots["trace_rows"]
    if (type(start) is not int or type(length) is not int or start < 0 or
            length < 2 or start + length > len(train_ids)):
        raise ValueError("Trace must lie entirely inside the training partition")
    if type(plots["dpi"]) is not int or plots["dpi"] <= 0:
        raise ValueError("Plot DPI must be a positive integer")
    for kind in ("trace", "scatter"):
        name, features = plots[f"{kind}_representation"], plots[f"{kind}_features"]
        if (name not in training or not features or len(set(features)) != len(features) or
                not set(features).issubset(config["dataset"]["representations"][name]["features"])):
            raise ValueError(f"Invalid {kind} input feature configuration")
    if len(plots["scatter_features"]) != 2:
        raise ValueError("Scatter requires exactly two input features")

    # Generate tables and figures in a temporary directory before publishing them.
    tables = build_tables(training, audit["partitions"], config)
    output = config["paths"]["results"] / "eda"
    with TemporaryDirectory(dir=config["paths"]["results"], prefix=".eda-") as temp:
        stage = Path(temp)
        (stage / "tables").mkdir()
        (stage / "figures").mkdir()
        paths = []
        for name, table in tables.items():
            path = stage / "tables" / f"{name}.csv"
            table.to_csv(path, index=False)
            paths.append(path)
        paths.extend(save_figures(training, tables, config, settings, stage / "figures"))

        # Record provenance and exact artifact hashes; no fitted models or holdout features are exported.
        summary = {
            "status": "passed", "analysis_partition": "train", "training_rows": len(train_ids),
            "holdout_usage": "Audited class support only; no validation/test feature analysis",
            "split_sha256": audit["split_sha256"],
            "source_sha256": {name: info["sha256"] for name, info in audit["representations"].items()},
            "eda_config_sha256": file_sha256(settings_path), "plot_settings": plots,
            "package_versions": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "PyYAML")},
            "artifacts": {str(path.relative_to(stage)): file_sha256(path) for path in paths},
        }
        # Invalidate any older manifest during publication; write the new manifest last.
        output.mkdir(parents=True, exist_ok=True)
        (output / "eda_manifest.json").unlink(missing_ok=True)
        for path in paths:
            target = output / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
        (output / "eda_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print a short, explicitly training-only numerical summary for the team.
    print(f"EDA PASSED: {len(train_ids)} training rows; {len(tables)} tables; {len(paths) - len(tables)} figures")
    print(tables["input_ambiguity"][["representation", "unique_input_vectors", "duplicate_input_rows",
                                    "conflicting_input_vectors", "rows_in_conflicting_groups"]].to_string(index=False))
    print(f"EDA outputs: {output}")
    return output
