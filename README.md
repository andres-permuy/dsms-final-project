# How Many Sensors Does a Robot Actually Need?

**MECE 4520 — Data Science for Mechanical Systems | Columbia University | Fall 2026**  
*Predicting Wall-Following Actions with Reduced Ultrasonic Sensor Information*

> IMPORTANT:
> The technical development and required experiments for this project are complete. All 27 automated tests passed on the original development machine. The remaining work is to understand the results, prepare the presentation, and rehearse the Q&A.
>
> Before making changes to the experiment, see [PROJECT_PLAN.md](docs/PROJECT_PLAN.md) and [PHASE6_INTERPRETATION.md](docs/PHASE6_INTERPRETATION.md). The latter is the detailed reference for the final results, mathematical explanations, course connections, and presentation. Do not change the dataset partitions, tune models against the test set, or overwrite the shared results simply to prepare slides.
>
> Our project investigates **classifier input dimensionality**, not the removal of physical sensors. The two- and four-feature representations are derived from the original 24 ultrasonic channels. No hardware, robot simulation, or closed-loop navigation testing was performed.

This repository contains the Python scripts, configurations, documentation, and analytical results for our final project in Data Science for Mechanical Systems. We use a public dataset of a mobile robot performing wall-following navigation to investigate how sensor information and model complexity affect the prediction of its recorded navigation actions.

Our primary result is that a shallow decision tree using only two derived directional distance features correctly classified **1,092 out of 1,092 held-out observations**, matching the performance of a 150-tree random forest while reducing classifier input dimensionality by **91.67%** relative to the 24-channel representation.

---

## Table of Contents

- [What This Repository Provides](#what-this-repository-provides)
- [Repository Layout](#repository-layout)
- [Requirements](#requirements)
- [Installation & Package Setup](#installation--package-setup)
- [Usage](#usage)
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Experimental Methodology](#experimental-methodology)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Results](#results)
- [Engineering Interpretation](#engineering-interpretation)
- [Course Material & Equations](#course-material--equations)
- [Presentation Preparation](#presentation-preparation)
- [Documentation & References](#documentation--references)
- [Important Notes](#important-notes)

---

## What This Repository Provides

| Folder | Role |
|---|---|
| `src/` | Dataset acquisition, validation, exploratory analysis, model training, held-out evaluation, and interpretation. |
| `config/` | YAML files defining dataset schemas, split settings, model hyperparameters, and reporting options. |
| `sources/` | Original UCI dataset files and download provenance, generated locally. |
| `results/` | Generated statistical tables, fitted models, predictions, figures, and integrity manifests. |
| `tests/` | Automated tests covering the full analytical pipeline. |
| `docs/` | Project plan and detailed documentation for each completed development phase. |

The repository provides a reproducible, modular analysis rather than a deployable robot controller. We compare four classifier families across three input representations using a fixed chronological dataset split.

### Current Project Status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment setup, dataset download and validation | Complete |
| 2 | Exploratory data analysis (EDA) | Complete |
| 3 | Shared chronological dataset partitioning (implemented during Phase 1) | Complete |
| 4 | Model implementation, fitting and validation-based selection | Complete |
| 5 | Held-out test evaluation | Complete |
| 6 | Engineering interpretation and results verification | Complete |
| 7 | Optional raw-channel subset experiments | Deferred / not performed |
| 8 | Presentation and Q&A preparation | Remaining team work |

---

## Repository Layout

```text
dsms-final-project/
├── config/
│   ├── project.yaml
│   ├── eda.yaml
│   ├── models.yaml
│   ├── evaluation.yaml
│   └── interpretation.yaml
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── PHASE1_SETUP.md
│   ├── PHASE2_EDA.md
│   ├── PHASE4_MODELS.md
│   ├── PHASE5_EVALUATION.md
│   └── PHASE6_INTERPRETATION.md
├── results/
│   ├── data_audit.json
│   ├── split_manifest.csv
│   ├── eda/
│   ├── models/                      # Locally fitted, ignored by Git
│   ├── validation_metrics.csv
│   ├── selected_params.json
│   ├── training_manifest.json
│   ├── tree_rules_raw24.txt
│   ├── tree_rules_dir4.txt
│   ├── tree_rules_dir2.txt
│   ├── evaluation/
│   └── interpretation/
├── sources/
│   └── raw/                         # Downloaded, ignored by Git
├── src/
│   ├── data.py
│   ├── download_data.py
│   ├── eda.py
│   ├── models.py
│   ├── evaluation.py
│   ├── heldout.py
│   ├── interpretation.py
│   └── run_experiments.py
├── tests/
│   ├── test_data.py
│   ├── test_eda.py
│   ├── test_models.py
│   ├── test_evaluation.py
│   ├── test_heldout.py
│   └── test_interpretation.py
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

### Source Scripts

| Script | Responsibility |
|---|---|
| `download_data.py` | Retrieve the original UCI archive and record file hashes and provenance. |
| `data.py` | Load YAML, validate the aligned data representations, create the shared split, and verify frozen data and partition hashes. |
| `eda.py` | Calculate training-only statistics, correlation, input ambiguity, and visualizations. |
| `models.py` | Construct classifier candidates, fit them on training data, select on validation macro-F1, and serialize the 12 selected models. |
| `evaluation.py` | Shared aggregate and per-action classification metrics used during training and evaluation. |
| `heldout.py` | Verify frozen models and training artifacts, generate held-out predictions, and export evaluation tables and figures. |
| `interpretation.py` | Recalculate metrics from existing predictions and summarize engineering findings without fitting or loading models. |
| `run_experiments.py` | Main CLI for the audit, EDA, training and evaluation stages. |

All high-level configuration values belong in `config/`. The core experiment is frozen; no source changes are needed to build the presentation.

---

## Requirements

The completed experiment was verified on Ubuntu with Python 3.12.3. Python 3.12 is recommended for reproducing the run. A local Python virtual environment and internet access for the initial dependency installation and dataset download are required only if executing the scripts.

| Dependency | Version | Purpose |
|---|---|---|
| NumPy | 2.3.5 | Numerical operations |
| pandas | 2.2.3 | Data handling and statistical tables |
| PyYAML | 6.0.3 | Configuration loading |
| scikit-learn | 1.8.0 | Models, preprocessing and metrics |
| Matplotlib | 3.10.8 | Figures |

Direct dependencies are pinned in [requirements.txt](requirements.txt). Transitive dependencies are resolved by pip; the training manifest records the versions of relevant libraries used in the fitted run. No ROS 2, GPU, simulator, Jupyter installation or physical robot is required. Do not install project dependencies into the system Python environment.

---

## Installation & Package Setup

### Reviewing Existing Results

If you only need to understand the project or create slides, **skip installation**. Open the committed CSVs, PNGs, and Markdown files directly. Start with [Final Results](#results), [Presentation Preparation](#presentation-preparation), and [PHASE6_INTERPRETATION.md](docs/PHASE6_INTERPRETATION.md).

### Python Environment (Linux / Bash)

Clone the shared repository using its Git URL (provided by the team) and enter its root directory. If your terminal automatically sources ROS 2 or other workspaces, start a clean subshell before creating or activating the virtual environment:

```bash
env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" \
    PATH="/usr/bin:/bin" /bin/bash --noprofile --norc
```

This clears inherited ROS 2 paths for the subshell only; it does not modify global settings. From the repository root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip --require-virtualenv install -r requirements.txt
python -m pip check
```

If `.venv` already exists, reuse it instead of recreating it. If the system interpreter cannot create a venv, use an existing Python installation with venv support or consult the machine owner; do not make system-level changes just for reviewing this project.

Verify that `python -m pip --version` points inside `.venv` and that `pip check` reports `No broken requirements found.` Run `exit` to leave the clean subshell when finished. On other operating systems use the equivalent virtual-environment activation procedure; the exact Windows/macOS setup has not been verified by the team.

### Tests

```bash
python -m unittest discover -s tests -v
```

Expected: `Ran 27 tests` followed by `OK`. Tests use temporary synthetic fixtures to check software behavior. The actual UCI experiments and output integrity were verified separately on the original dataset.

---

## Usage

All commands are run from the repository root with the virtual environment active.

### Reproduce the Complete Experiment

The following is intended for a fresh local reproduction, not for preparing slides from existing results. Run in a separate clone or preserve the reference results before executing, because these commands regenerate the output files.

```bash
python -m src.download_data
python -m src.run_experiments --stage audit
python -m src.run_experiments --stage eda
python -m src.run_experiments --stage train
python -m src.run_experiments --stage evaluate
python -m src.interpretation
```

| Stage | Expected output |
|---|---|
| Download | Three original `.data` files and `download_manifest.json` in `sources/raw/`. |
| Audit | 5,456 aligned rows per representation; `data_audit.json` and `split_manifest.csv`. |
| EDA | 3,228 training rows analyzed; seven CSV tables, eight PNG figures, and an EDA manifest. |
| Train | 66 candidate fits, 12 frozen selected models, validation metrics, selected parameters, learned tree rules, and a training manifest. |
| Evaluate | 12 frozen models, 1,092 test rows per model, 13,104 predictions, five CSV tables, seven PNG figures, and an evaluation manifest. |
| Interpret | 44 upstream artifact hashes checked, 13,104 existing predictions analyzed, three CSV tables, one figure, and an interpretation manifest. |

Do not run `evaluate` before `train`. The evaluation stage checks that the model files, training code, configurations, library versions, and data/split hashes match the training run. The interpretation stage consumes saved results rather than training or predicting again; it also requires the locally generated `.pkl` files for hash checks even though it does not deserialize them.

The raw data and trained model files are intentionally ignored by Git. If they are absent in a fresh clone, reproduce the pipeline locally. The shared CSVs, figures and Markdown documents are sufficient to review and prepare the presentation without those files. Only deserialize models generated by your own trusted local pipeline; a matching hash alone does not prove an externally supplied pickle is safe.

### Inspect Results

```bash
cat results/tree_rules_dir2.txt
cat results/interpretation/tables/error_transitions.csv
```

```bash
python - <<'PY'
import pandas as pd

metrics = pd.read_csv('results/evaluation/tables/test_metrics.csv')
print(metrics.pivot(index='model', columns='feature_set',
                    values='macro_f1').to_string())
PY
```

The full development instructions, troubleshooting, and integrity checks are available in the [phase documentation](#documentation--references).

---

## Project Overview

### Engineering Motivation

Robotic systems often use many sensors to characterize their surroundings. Additional measurements can be useful, but they can also increase the dimensionality and complexity of the information a controller or learned model must process. We wanted to investigate whether physically meaningful representations of sensor data could reproduce a robot's recorded navigation decisions using fewer classifier inputs.

### Research Questions

- How does reducing ultrasonic input dimensionality affect recorded navigation-action prediction?
- Which machine-learning models perform best across the different input representations?
- Can the learned model provide a simple, interpretable explanation of the navigation behavior?

Our hypothesis was that two or four derived directional features could preserve useful navigation information while allowing simpler classification models. The experiment tests this hypothesis using a fixed dataset and independent chronological holdout, not by removing sensors from a robot.

### Project Selection & Scope

We selected this project because it combines a mechanical/robotics engineering question with the regression, classification, validation, decision tree, ensemble, and feature-engineering topics taught in MECE 4520. The dataset already provides aligned input representations, making the investigation feasible within the project timeline without collecting new measurements.

The project announcements encourage straightforward data analysis, comparison of models learned in class, interpretable results, and a coherent five-minute presentation. Our implementation therefore uses conventional supervised classification, not deep learning or reinforcement learning.

---

## Dataset

We use the [Wall-Following Robot Navigation Data](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) from the UCI Machine Learning Repository (Freire, Veloso & Barreto, 2009; [DOI: 10.24432/C57C8W](https://doi.org/10.24432/C57C8W)). The original dataset consists of 5,456 sequential observations from a SCITOS G5 mobile robot with ultrasonic distance measurements, collected at 9 Hz while performing wall-following navigation.

### Input Features

| Representation | Inputs | Source file |
|---|---|---|
| `raw24` | 24 individual ultrasonic channels, `US1`–`US24` | `sensor_readings_24.data` |
| `dir4` | Four derived directional distances: front, left, right, back | `sensor_readings_4.data` |
| `dir2` | Two derived directional distances: front, left | `sensor_readings_2.data` |

Each file represents the **same 5,456 observations**, with aligned target labels. The four- and two-feature files are supplied by the dataset authors; they are not additional experiments or measurements from different physical sensor arrays. We did not develop the original feature transformation ourselves.

### Output Classes

Each row is labeled with the recorded action:

| Action | Training | Validation | Test |
|---|---:|---:|---:|
| Move Forward | 1,282 | 454 | 429 |
| Slight Right Turn | 540 | 114 | 148 |
| Sharp Right Turn | 1,223 | 440 | 408 |
| Slight Left Turn | 183 | 38 | 107 |
| **Total (excluding gaps)** | **3,228** | **1,046** | **1,092** |

Source: [class_support.csv](results/eda/tables/class_support.csv). Slight Left Turn is underrepresented in training (183/3,228 = 5.67%), and class proportions vary between partitions. This is why we report macro-F1 and per-action recall alongside accuracy.

---

## Experimental Methodology

### Dataset Partitioning

The data are sequential rather than independently sampled. We retain the original row order and use one common split for all models and representations.

| Partition | Row IDs (start inclusive, end exclusive) | Observations | Purpose |
|---|---|---:|---|
| Training | `[0, 3228)` | 3,228 | EDA, scaling, model fitting |
| Gap 1 | `[3228, 3273)` | 45 | Excluded |
| Validation | `[3273, 4319)` | 1,046 | Hyperparameter selection |
| Gap 2 | `[4319, 4364)` | 45 | Excluded |
| Testing | `[4364, 5456)` | 1,092 | Final evaluation |
| **Total** | | **5,456** | |

Each 45-row gap corresponds to five nominal seconds at 9 Hz. Gaps reduce immediate adjacency across partitions but do not eliminate temporal dependence. The split is saved in [split_manifest.csv](results/split_manifest.csv), and its hash is checked throughout the pipeline. All detailed EDA uses the training feature measurements only; audited class support across partitions is available as metadata.

### Models

| Model | Implementation | Why it is included |
|---|---|---|
| Majority baseline | `DummyClassifier(strategy="most_frequent")` | Establish a minimum reference without learning sensor relationships. |
| Logistic regression | `StandardScaler` + multiclass `LogisticRegression` | Evaluate a conventional linear classifier with L2 regularization. |
| Decision tree | Gini-based `DecisionTreeClassifier` | Learn interpretable feature thresholds and nonlinear decision regions. |
| Random forest | 150 bootstrap trees, Gini, `max_features="sqrt"` | Evaluate whether an ensemble improves over a single tree. |

The decision tree was promoted from an optional model to a required comparison after the training-only EDA showed that the four actions appeared separable using directional distance thresholds. This decision was made before accessing test predictions.

### Hyperparameter Selection

All three representations use the same configured candidate grids:

| Model | Candidate settings | Fits per representation |
|---|---|---:|
| Majority | Most frequent training class | 1 |
| Logistic regression | `C = [0.1, 1.0, 10.0]`, LBFGS, max iterations 2,000 | 3 |
| Decision tree | Depth `[2, 3, 4, 6]`; minimum leaf size `[1, 5, 10]` | 12 |
| Random forest | Depth `[6, 12, unrestricted]`; minimum leaf size `[1, 5]` | 6 |
| **Total** | | **22** |

We fit 22 candidates per representation, or `3 × 22 = 66` total. For each model family and representation, the candidate with the highest validation macro-F1 is selected. Exact ties are resolved by the predefined simplicity ordering (stronger logistic regularization, shallower trees, then larger minimum leaf sizes). The shared random seed is 42.

The scaler and models are fitted exclusively on training rows. The 12 selected fitted estimators are saved as-is and evaluated on the test partition without refitting on validation rows or changing their settings. This separates model selection from the final evaluation. See [models.yaml](config/models.yaml), [validation_metrics.csv](results/validation_metrics.csv), and [selected_params.json](results/selected_params.json).

### Evaluation Metrics

Our primary metric is **macro-F1**, the arithmetic mean of the four per-class F1 scores. We also report overall accuracy, balanced accuracy, per-action precision/recall/F1, and confusion matrices. These give equal attention to rare and frequent actions when appropriate and distinguish different types of errors.

For the equations and their relationship to the lectures, see [Course Material & Equations](#course-material--equations).

---

## Exploratory Data Analysis

The EDA was performed on the 3,228 training observations before model selection. It investigated class distributions, feature statistics, correlations, time-series patterns, and ambiguity introduced by feature reduction.

### Directional Measurements

The front and left measurements exhibit clear separation between the four recorded actions. For example, Sharp Right Turn observations have a front distance of at most 0.900 m in the training set, while the other actions occur above this threshold. Once the front is clear, the left distance further separates the remaining three actions.

[View training directional scatterplot](results/eda/figures/directional_scatter.png) | [View feature statistics by action](results/eda/tables/feature_by_action.csv)

This finding motivated including a shallow decision tree to learn the thresholds directly from the data. We did not hardcode the observed boundaries.

### Information Overlap & Input Ambiguity

| Metric (training only) | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Unique input vectors | 3,228 | 3,193 | 3,061 |
| Duplicate input rows | 0 | 35 | 167 |
| Identical inputs with conflicting action labels (distinct vectors) | 0 | 0 | 0 |
| Empirical in-sample lookup accuracy ceiling | 100% | 100% | 100% |

Source: [input_ambiguity.csv](results/eda/tables/input_ambiguity.csv). Reducing the input dimensionality creates additional repeated input combinations, but none of the exact repeated vectors has conflicting action labels in the training set. This suggests the reduced representation preserves relevant information; it is not proof of generalization on its own. The empirical ceiling is a property of these finite training observations, not a theoretical test-score bound. Duplicates were retained to preserve the dataset alignment and temporal structure.

The strongest absolute raw-channel Pearson correlation is approximately 0.596 (US4–US5); the front and left directional measurements have a correlation of approximately −0.028. Thus, some raw channels show moderate linear correlation, while the two directional inputs provide potentially complementary information. Correlation does not establish redundancy or independence.

[View sensor correlation figure](results/eda/figures/sensor_correlation.png) | [View raw correlation matrix](results/eda/tables/correlation_raw24.csv)

---

## Results

The following are the final results from the completed G14 run, not expected values or preliminary training results. The same 1,092 held-out observations were evaluated for every configuration. Scores are percentages rounded to two decimal places.

### Validation Macro-F1 (Model Selection)

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority baseline | 15.13% | 15.13% | 15.13% |
| Logistic regression | 63.30% | 95.82% | 95.82% |
| Decision tree | 96.83% | 100.00% | 100.00% |
| Random forest | 97.59% | 100.00% | 100.00% |

Source: [validation_metrics.csv](results/validation_metrics.csv), selected candidates only. These scores were used to select hyperparameters; the test results below were not used for selection.

### Held-Out Test Macro-F1

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority baseline | 14.10% | 14.10% | 14.10% |
| Logistic regression | 68.90% | 91.09% | 91.43% |
| Decision tree | 96.67% | **100.00%** | **100.00%** |
| Random forest | 98.52% | **100.00%** | **100.00%** |

### Held-Out Test Accuracy

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority baseline | 39.29% | 39.29% | 39.29% |
| Logistic regression | 70.88% | 92.03% | 92.49% |
| Decision tree | 97.62% | **100.00%** | **100.00%** |
| Random forest | 98.63% | **100.00%** | **100.00%** |

### Held-Out Classification Errors

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority baseline | 663 | 663 | 663 |
| Logistic regression | 318 | 87 | 82 |
| Decision tree | 26 | **0** | **0** |
| Random forest | 15 | **0** | **0** |

Source for the three test tables: [test_metrics.csv](results/evaluation/tables/test_metrics.csv). Individual predictions are saved in [predictions.csv](results/evaluation/tables/predictions.csv). There are 12 × 1,092 = 13,104 prediction records, not 13,104 independent observations.

### Performance vs. Input Dimensionality

![Held-out macro-F1 by input representation](results/evaluation/figures/macro_f1_vs_dimensions.png)

All three learned model families improved in observed test macro-F1 when replacing the 24 raw channels with two derived directional distances:

| Model | Macro-F1 improvement (percentage points) |
|---|---:|
| Logistic regression | +22.53 |
| Decision tree | +3.33 |
| Random forest | +1.48 |

Percentage-point improvements are calculated as `100 × (F1_dir2 − F1_raw24)` using unrounded values. The input dimensionality reduction is `100 × (1 − 2/24) = 91.67%`. The corresponding reduction for four features is 83.33%.

These results demonstrate the importance of the input representation for this task. Because both the input count and the semantics change, the improvement cannot be attributed to feature count alone.

### Model Complexity & Generalization

| Model | Input | Train F1 | Validation F1 | Test F1 |
|---|---|---:|---:|---:|
| Logistic regression | Raw 24 | 63.95% | 63.30% | 68.90% |
| Decision tree | Raw 24 | 97.69% | 96.83% | 96.67% |
| Random forest | Raw 24 | 100.00% | 97.59% | 98.52% |
| Logistic regression | Directional 4 | 94.10% | 95.82% | 91.09% |
| Logistic regression | Directional 2 | 93.99% | 95.82% | 91.43% |
| Decision tree / random forest | Either directional representation | 100.00% | 100.00% | 100.00% |

Source: [performance_summary.csv](results/interpretation/tables/performance_summary.csv). The raw-channel logistic model's low training and holdout scores are consistent with underfitting or a mismatch between affine decision boundaries and the underlying behavior. The raw-channel forest performs perfectly on training but has a +1.48 percentage-point train–test F1 gap. These empirical gaps are generalization diagnostics, not direct estimates of mathematical bias and variance or proof of overfitting.

For the two-feature representation, the selected tree (depth 3, four leaves) matches the 150-tree forest on all three partitions. This is evidence of structural simplicity without an observed performance penalty, not a measured speed, memory or power improvement.

### Learned Navigation Rules

![Learned two-feature decision tree](results/evaluation/figures/learned_tree.png)

The following rules were learned by the tree from the training data, not hardcoded:

```text
Front <= 0.900500 m?
├── Yes: Sharp Right Turn
└── No: Left <= 0.494500 m?
    ├── Yes: Slight Right Turn
    └── No: Left <= 0.901000 m?
        ├── Yes: Move Forward
        └── No: Slight Left Turn
```

Source: [tree_rules_dir2.txt](results/tree_rules_dir2.txt) and [selected_params.json](results/selected_params.json). The displayed thresholds are rounded. The selected tree has a maximum depth of 3 and minimum leaf size of 10; its actual depth is 3 and it has four terminal leaves. Its three learned thresholds classified all 1,092 held-out observations correctly.

### Per-Action Error Analysis

The two-feature logistic regression has 82 held-out errors; the two-feature tree has none.

| Actual ↓ / Predicted → (dir2 logistic) | Forward | Slight Right | Sharp Right | Slight Left |
|---|---:|---:|---:|---:|
| Forward | **381** | 13 | 35 | 0 |
| Slight Right | 1 | **147** | 0 | 0 |
| Sharp Right | 0 | 1 | **394** | 13 |
| Slight Left | 17 | 0 | 2 | **88** |

Rows are recorded actions and columns are predicted actions. Correct predictions are on the diagonal; accuracy is `(381 + 147 + 394 + 88)/1092 = 92.49%`. Slight Left Turn recall is `88/107 = 82.24%`, compared to 100% for the tree.

The four most frequent error types account for `78/82 = 95.12%` of logistic regression errors. Forward → Sharp Right alone accounts for `35/82 = 42.68%`.

Sources: [confusion_matrices.csv](results/evaluation/tables/confusion_matrices.csv), [per_action_metrics.csv](results/evaluation/tables/per_action_metrics.csv), [error_transitions.csv](results/interpretation/tables/error_transitions.csv). See also the [error transition chart](results/interpretation/figures/error_transitions.png).

These errors are prediction disagreements with recorded action labels, not observed navigation failures or collisions.

---

## Engineering Interpretation

### What We Accomplished

The original question was whether a robot's recorded navigation actions could be reproduced using less input information. Within our tested representations, the answer is yes: the two-feature decision tree correctly predicts every held-out action, including the rarest class. The raw 24-channel decision tree, by comparison, makes 26 errors, and the raw-channel random forest makes 15.

The following is a plausible physical interpretation of the learned directional thresholds:

| Condition | Learned action | Possible physical reasoning |
|---|---|---|
| Front distance ≤ 0.9005 m | Sharp Right Turn | Avoid a frontal obstruction. |
| Front clear, left distance ≤ 0.4945 m | Slight Right Turn | Increase clearance from the left wall. |
| Front clear, left distance between 0.4945 and 0.9010 m | Move Forward | Maintain intermediate wall clearance. |
| Front clear, left distance > 0.9010 m | Slight Left Turn | Approach the left wall. |

These are interpretations of recorded behavior, not verified rules from the original controller's source code. [Decision regions](results/evaluation/figures/decision_regions.png) provide a geometric visualization of the learned classifier. The tree's nested decision regions appear better suited to the recorded actions than the affine pairwise boundaries of the fitted logistic model. This is a plausible explanation for the observed difference, not a causal experiment isolating the effect of boundary geometry.

### Conclusions & Limitations

| What our results support | What we have not established |
|---|---|
| Two derived features are sufficient for the tested tree on this recorded holdout. | Two is the theoretical minimum; no single-feature experiment was performed. |
| A 91.67% reduction in classifier input dimensionality. | A 91.67% reduction in the number of physical ultrasonic sensors. |
| A single shallow tree matches the 150-tree forest on the reduced representations. | Measured reductions in inference time, memory, power or hardware cost. |
| All 1,092 held-out action labels were reproduced by the two-feature tree. | Perfect performance on new robots, different environments or independently collected runs. |
| The learned thresholds provide an interpretable approximation of the recorded behavior. | Recovery of the verified original navigation controller or safe closed-loop operation. |

The dataset is sequential, and a chronological split with gaps mitigates rather than eliminates dependence between observations. Perfect observed accuracy does not imply zero future error probability. We should not treat the 1,092 rows as independent physical trials or present an IID confidence interval as if that assumption were verified.

The engineering recommendation is to consider physically meaningful directional input representations and simple interpretable classifiers before increasing the complexity of a navigation model. Future work could compare subsets of individual raw channels on independent data, test sensitivity to measurement noise and new environments, and eventually assess sensing coverage and closed-loop performance on hardware. None of these extensions was performed for this project.

---

## Course Material & Equations

The project applies the supervised-learning methods discussed in MECE 4520 to a mechanical engineering dataset. The course's binary classification equations are extended where necessary to accommodate four actions. This section is intended as a reference for preparing slides and answering technical questions; the five-minute presentation does not need to show every equation.

| Lecture | Slides | Material applied |
|---|---|---|
| 04 | 11, 14, 17–21 | Generalization, training/validation/test splits, model selection, bias–variance tradeoff. |
| 05 | 11–14, 16–20 | Logistic regression, likelihood and cross-entropy. |
| 06 | 15–19, 24 | Optimization and feature scaling. |
| 07 | 6–10 | Classification metrics, confusion matrices and costs of errors. |
| 08 | 12–13 | Regularized objectives and L2 regularization. |
| 09 | 8–12, 16–17 | Decision trees, Gini impurity and greedy split selection. |
| 10 | 9–13, 14–19 | Tree complexity constraints, bootstrapping and bagging. |
| 11 | 5–9, 17 | Random forests, feature subsampling and ensemble methods. |
| 16 | 7–8 | Sequential observations and the importance of data ordering. |
| 17 | 4–7 | Engineering ML workflow, information overlap and feature combination. |
| 21 | 25 | Distinction between supervised learning and reinforcement learning. |

Source: the supplied `MECE4520_fall_2026_XX.pdf` lecture slides (printed slide numbers). Detailed explanations and references are in [PHASE4_MODELS.md](docs/PHASE4_MODELS.md), [PHASE5_EVALUATION.md](docs/PHASE5_EVALUATION.md), and [PHASE6_INTERPRETATION.md](docs/PHASE6_INTERPRETATION.md).

### Classification & Model Selection (Lectures 04, 07)

For action class $c$, define true positives ($TP_c$), false positives ($FP_c$), and false negatives ($FN_c$) using the multiclass confusion matrix. Apply Lecture 07's binary metrics to each action:

$$
P_c=\frac{TP_c}{TP_c+FP_c},\qquad R_c=\frac{TP_c}{TP_c+FN_c},\qquad F_{1,c}=\frac{2P_cR_c}{P_c+R_c}
$$

The multiclass macro-F1 and balanced accuracy used by the project are:

$$
F_{1,\mathrm{macro}}=\frac{1}{4}\sum_{c=1}^{4}F_{1,c},\qquad \mathrm{BA}=\frac{1}{4}\sum_{c=1}^{4}R_c
$$

All four classes occur in each main partition; undefined per-class precision/F1 values are treated as zero by the implemented scoring convention. Overall accuracy is the fraction of correct predictions. For a confusion matrix $M$ with actual classes as rows and predictions as columns:

$$
\mathrm{Accuracy}=\frac{\operatorname{tr}(M)}{\sum_{i,j}M_{ij}}
$$

For a fixed representation and model family, choose the candidate $\theta$ that maximizes validation macro-F1 after fitting exclusively on training data:

$$
\hat\theta=\arg\max_{\theta\in\Theta} F_{1,\mathrm{macro}}(y_{\mathrm{val}},\hat f_\theta(X_{\mathrm{val}}))
$$

The test set is then used for evaluation, not tuning. We use macro-F1 because the majority baseline obtains 39.29% test accuracy while completely missing three actions (macro-F1 only 14.10%).

### Logistic Regression (Lectures 05, 06, 08)

The binary sigmoid introduced in Lecture 05 is $\sigma(a)=1/(1+e^{-a})$. We extend this to four-class multinomial logistic regression with softmax. For standardized feature vector $z$:

$$
a_c=w_c^Tz+b_c,\qquad p_c(z)=\frac{e^{a_c}}{\sum_{k=1}^{4}e^{a_k}},\qquad \hat y=\arg\max_c p_c(z)
$$

The multiclass negative log-likelihood (cross-entropy) with L2 regularization can be expressed schematically as:

$$
J(W,b)=-\frac{1}{N}\sum_{i=1}^{N}\log p_{y_i}(z_i)+\lambda\lVert W\rVert_F^2
$$

The implementation uses scikit-learn's parameter `C` (inverse regularization strength), with smaller `C` corresponding to stronger regularization; the exact objective normalization is library-specific. Feature standardization uses training statistics only:

$$
z_{ij}=\frac{x_{ij}-\mu_{j,\mathrm{train}}}{s_{j,\mathrm{train}}}
$$

where $s$ is the training standard deviation used by `StandardScaler` (constant features use unit scaling). A pairwise decision boundary satisfies $(w_c-w_k)^Tz+b_c-b_k=0$, explaining why its class regions differ from a recursively split tree.

### Decision Trees (Lectures 09, 10)

Lecture 09, slide 12 introduces Gini impurity. For a node containing class proportions $p_c$:

$$
G(R)=\sum_{c=1}^{K}p_c(1-p_c)=1-\sum_{c=1}^{K}p_c^2
$$

A proposed split into left and right child regions is evaluated by its weighted impurity reduction:

$$
\Delta G=G(R)-\frac{N_L}{N_L+N_R}G(R_L)-\frac{N_R}{N_L+N_R}G(R_R)
$$

The tree greedily selects feature thresholds that maximize impurity reduction. Maximum depth and minimum leaf size control its complexity (Lecture 10). Gini impurity is used to fit the tree; validation macro-F1 is used to choose the final hyperparameters. Our three learned thresholds are the direct result of this procedure, not manually programmed conditions.

### Random Forests (Lectures 10, 11)

Random forests use bootstrap samples and random subsets of candidate features at each node. Lecture 11, slide 7 gives the common feature subsampling rule $m\approx\sqrt{d}$, where $d$ is the number of input features. The implemented `max_features="sqrt"` nominally considers 4, 2 and 1 feature(s) at a split for the 24-, 4- and 2-feature representations, respectively.

The course discusses ensemble voting; scikit-learn averages tree class-probability estimates before selecting the most probable class:

$$
\hat p_c(x)=\frac{1}{B}\sum_{b=1}^{B}\hat p_{b,c}(x),\qquad \hat y=\arg\max_c\hat p_c(x),\qquad B=150
$$

The forest improves raw-channel test macro-F1 by 1.85 percentage points over the single tree, but achieves no additional observed improvement with the two directional features. This illustrates the course's generalization/complexity discussion.

### Feature Representation & Generalization (Lectures 04, 16, 17)

Pearson correlation and exact-input ambiguity help examine information overlap. The supplied directional features combine information into physically meaningful distances. We did not perform PCA. The empirical train–test macro-F1 gap is a diagnostic, not a formal bias–variance decomposition:

$$
\Delta F_1=100(F_{1,\mathrm{train}}-F_{1,\mathrm{test}})\quad\text{percentage points}
$$

Because the target is a recorded class label, this project is **supervised classification**, not reinforcement learning (Lecture 21, slide 25). No reward, state-transition model, Bellman update or policy optimization was used.

---

## Presentation Preparation

The next task belongs to the group: review this repository, understand the technical methodology and results, create the slides, and rehearse the presentation together. **No additional development or experiments are required.** Use the completed outputs as the source of truth. The following is a suggested structure, not a mandatory slide count or assigned speaking order.

### Course Requirements

From the course announcements supplied to the team and the rubric in Lecture 09, slide 3:

- Five minutes for the presentation, followed by two minutes for Q&A.
- Explain the engineering problem and purpose clearly for an audience that may not know robotics.
- Apply course models and techniques to data; compare alternatives quantitatively and discuss the results, implications, and future work.
- Prefer simple, interpretable methods and a coherent story over unnecessary model complexity.
- If using a personal laptop, ensure USB-C (preferred) or HDMI support. Alternatively, send the professor a PDF or Google Slides link for use on the professor's laptop.
- Confirm the team's assigned presentation slot and which two teams it must peer-grade using the course announcements and [peer-grading spreadsheet](https://docs.google.com/spreadsheets/d/10qAtZCrUtlNsoafbYhxgVh24hsQXgmtTk_z_hRseC7M/edit?usp=sharing).

The original plan identifies the final project as 40% of the course grade. The course site listed December 8 and 10 presentations in our earlier review, but the latest supplied announcement says “tomorrow”; confirm the assigned slot rather than assuming either date. A separate written report or code-submission requirement was not confirmed in the supplied materials; check CourseWorks or the TA if necessary.

### Recommended Presentation Structure

| Slide | Time | Required message & content |
|---|---:|---|
| 1. Problem & Motivation | 40 s | Introduce the wall-following robot, why useful sensing information matters, and the research question. Distinguish input dimensions from physical sensors. |
| 2. Dataset & Methodology | 60 s | Describe 5,456 aligned observations, 24/4/2 features, four action labels, the chronological split and gaps, four classifier families, and macro-F1. Explain validation selection and frozen test evaluation. |
| 3. Quantitative Results | 90 s | Compare the test macro-F1 of all models across the three representations. Highlight the 91.67% dimension reduction, improvement over raw-channel models, and equal performance of the shallow tree and forest. |
| 4. Engineering Interpretation | 70 s | Show the learned decision tree or decision regions. Explain Gini impurity and the three thresholds in physical terms; the rules were learned from training data. |
| 5. Conclusions & Limitations | 40 s | Answer the research question using 1,092/1,092 correct test actions, one shallow tree, and two derived inputs. Discuss limitations, no hardware testing, and future work. |
| **Total** | **300 s** | **Five minutes, excluding Q&A.** |

A practical division of presentation preparation is: one teammate owns motivation, dataset and protocol; one owns quantitative model comparison and metric explanations; one owns the learned rules, engineering conclusions and limitations. Agree on terminology, share the slide deck, and rehearse as a group. Everyone should be able to explain the full experiment during Q&A.

### Figures to Use

| Figure | Purpose | Priority |
|---|---|---|
| [Macro-F1 vs. input dimensionality](results/evaluation/figures/macro_f1_vs_dimensions.png) | Primary quantitative comparison, addressing the research question. | Essential |
| [Learned two-feature decision tree](results/evaluation/figures/learned_tree.png) | Directly explains how the model makes navigation decisions. | Essential |
| [Learned decision regions](results/evaluation/figures/decision_regions.png) | Visualizes the classification regions and physical distance thresholds. | High |
| [Directional scatterplot](results/eda/figures/directional_scatter.png) | Shows training-only separability; explains why we chose a tree. | High |
| [Generalization comparison](results/evaluation/figures/generalization.png) | Training, validation and test differences; ties to Lecture 04. | Backup |
| [Model comparison](results/evaluation/figures/model_comparison.png) | Accuracy and balanced accuracy. | Backup |
| [Confusion matrices](results/evaluation/figures/confusion_matrices.png) | Shows counts of correct and incorrect classifications. | Backup |
| [Per-action recall](results/evaluation/figures/per_action_recall.png) | Class imbalance and individual action performance. | Backup |
| [Error transitions](results/interpretation/figures/error_transitions.png) | Explains the two-feature logistic regression's 82 errors. | Backup |
| [Sensor correlation](results/eda/figures/sensor_correlation.png) | Feature relationships and limitations of redundancy claims. | Backup |

Use two or three primary visuals; put the remaining evidence and equations in backup slides. Cite the UCI dataset and relevant lecture numbers in the slides. When adapting existing figures, preserve the actual values, model names, axis labels, units, and distinction between validation and held-out scores. Do not generate speculative results or relabel the directional representations as physical sensor counts.

### Rubric Coverage

| Category (Lecture 09, slide 3) | How we address it |
|---|---|
| Introduction | A clear engineering question about sensor information and navigation-action prediction. |
| Method | Four classifier families, three representations, 66 candidate fits, fixed validation and test protocol. |
| Results | Twelve selected configurations, comparable metrics, interpretable decision boundaries, and alternative methods. |
| Discussion | Physical interpretation, feature representation, complexity tradeoffs, limitations, and proposed future work. |

### Q&A Preparation

| Likely question | Answer |
|---|---|
| Why not use deep learning? | The task is well suited to interpretable conventional classifiers. The shallow tree already achieves zero observed errors on the holdout; a larger neural network is unnecessary for this investigation. |
| Why not randomly split the data? | Adjacent observations share temporal context. Chronological partitions and two 45-row gaps reduce immediate adjacency, while preserving the same split across all models. They do not eliminate all temporal dependence. |
| Why macro-F1? | The four actions are imbalanced. Macro-F1 weights their F1 scores equally, unlike overall accuracy, which is dominated by frequent classes. |
| How did the tree find the thresholds? | Greedy Gini impurity reduction during training; depth and leaf-size constraints selected by validation macro-F1. We did not handcode the thresholds. |
| Why can two inputs outperform 24? | The directional features encode physically relevant geometry more directly. We changed representation and dimension together, so we cannot isolate dimension alone as the cause. |
| Why did the forest not improve on the reduced tree? | The shallow tree already predicts every observed test label. Additional ensemble complexity cannot improve an observed perfect score. |
| Are two physical ultrasonic sensors sufficient? | Not established. The two features are derived from the original array; no physical sensors were removed or individual raw-channel subset experiments performed. |
| Does 100% imply the model is universally reliable? | No. It is perfect agreement on this finite chronological holdout, not proof of generalization to different environments or closed-loop safety. |
| Is this reinforcement learning? | No. We predict labeled actions from recorded inputs, without reward-driven interaction or optimization. |
| What would you do next? | Test new independent robot data, noise sensitivity, raw-channel subset selection, and eventually evaluate real sensing and closed-loop performance. |

### Team Handoff Checklist

- [ ] Read this README and [PHASE6_INTERPRETATION.md](docs/PHASE6_INTERPRETATION.md); review the phase documents relevant to your assigned slides.
- [ ] Confirm the presentation time, peer-grading assignments, and submission requirements on CourseWorks.
- [ ] Create the slides using the final held-out results and the linked figures, with course and dataset citations.
- [ ] Make sure all teammates can explain the partitioning, macro-F1, Gini impurity, logistic regression, and the tree/forest comparison.
- [ ] Explicitly state the feature-versus-hardware distinction and other limitations in the conclusion.
- [ ] Rehearse within five minutes; prepare backup slides for two minutes of Q&A.
- [ ] Prepare the final PDF or Google Slides link, or check laptop display compatibility.

---

## Documentation & References

### Project Documentation

| File | Contents |
|---|---|
| [PROJECT_PLAN.md](docs/PROJECT_PLAN.md) | Original project requirements, research questions and development roadmap. Read as historical planning; later phase documents and final outputs take precedence where decisions changed. |
| [PHASE1_SETUP.md](docs/PHASE1_SETUP.md) | Environment, acquisition, data validation and partitioning. |
| [PHASE2_EDA.md](docs/PHASE2_EDA.md) | Training-only descriptive analysis, correlations and input ambiguity. |
| [PHASE4_MODELS.md](docs/PHASE4_MODELS.md) | Classifier implementations, hyperparameter search, lecture equations and validation results. |
| [PHASE5_EVALUATION.md](docs/PHASE5_EVALUATION.md) | Frozen model evaluation, test metrics, figures and integrity checks. |
| [PHASE6_INTERPRETATION.md](docs/PHASE6_INTERPRETATION.md) | Final engineering interpretation, detailed lecture references, limitations and presentation Q&A. |

### Authoritative Result Files

| File | What to use it for |
|---|---|
| [data_audit.json](results/data_audit.json) | Dataset provenance and data checks. |
| [split_manifest.csv](results/split_manifest.csv) | Exact row assignments. |
| [validation_metrics.csv](results/validation_metrics.csv) | All 66 candidate records and selected flags. |
| [selected_params.json](results/selected_params.json) | Selected hyperparameters and fitted tree metadata. |
| [test_metrics.csv](results/evaluation/tables/test_metrics.csv) | Final performance and generalization scores. |
| [predictions.csv](results/evaluation/tables/predictions.csv) | All 13,104 saved predictions for independently reconstructing metrics. |
| [performance_summary.csv](results/interpretation/tables/performance_summary.csv) | Input reduction, macro-F1 gains and generalization gaps. |
| [interpretation_manifest.json](results/interpretation/interpretation_manifest.json) | Integrity and reporting provenance. |

The final development run passed all 27 tests, and all 48 recorded artifact hashes (15 EDA, 17 training, 12 evaluation, 4 interpretation) matched the final archive. Manifest checks establish consistency of the files with their recorded hashes, not independent authenticity of externally supplied models. The interpretation stage also recalculates the aggregate test metrics from the saved predictions. Keep the final archived results as the team's reference.

### External References

- Freire, A., Veloso, M., & Barreto, G. (2009). *Wall-Following Robot Navigation Data*. UCI Machine Learning Repository. [Dataset documentation](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) · [DOI](https://doi.org/10.24432/C57C8W). See `config/project.yaml` and the dataset audit for attribution and provenance.
- Changyao Chen, *Data Science for Mechanical Systems*, Columbia University MECE 4520, Fall 2026. [Course website](https://changyaochen.github.io/MECE4520/) · [Course GitHub repository](https://github.com/changyaochen/MECE4520). Refer to the supplied lecture PDFs for the slide numbers above.
- Final-project scope and presentation announcements supplied to the group (Vlad and Changyao). The announcements and course materials are summarized in `docs/PROJECT_PLAN.md` and the presentation section of this README.
- [scikit-learn documentation](https://scikit-learn.org/1.8/) — software implementation reference.

---

> ## Important Notes
>
> - All required technical development is complete; the remaining deliverable is the group presentation and Q&A preparation.
> - Use the existing results before attempting to reproduce the pipeline. Do not install anything globally or change the system's Python/ROS 2 settings.
> - Preserve the original dataset, row ordering, split manifest, selected hyperparameters, and final results. Never use the test set to tune models.
> - A fresh clone may not include the downloaded raw data or serialized models. The committed tables and figures are sufficient for presentation work; regenerate locally in a separate clone if needed.
> - `training_manifest.json` correctly retains `test_scored: false` as the historical training record; the evaluation manifest records `test_scored: true` and `refit: false`.
> - The interpretation stage does not refit or deserialize models and does not generate new test predictions.
> - Two derived features are not the same as two physical sensors. No sensor removal, simulation, closed-loop navigation, or deployment tests were carried out.
> - Report 100% as the observed classification score on the 1,092 held-out rows, not as universal navigation reliability.
