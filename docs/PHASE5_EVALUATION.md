# Phase 5 — Frozen held-out model evaluation

**MECE 4520 · Data Science for Mechanical Systems · Fall 2026**  
**Project:** How Many Sensors Does a Robot Actually Need?  
**Status:** Implementation and independent real-data execution verified; reproduce on team laptop before accepting local results.

## 1. Objective and scope

Phase 5 measures agreement with the recorded robot navigation actions using the 12 estimators selected in Phase 4. It is the final held-out evaluation of the core experiment. Do not use the test outcomes to tune hyperparameters, choose sensor channels, refit models, alter thresholds, change the split or revise the preprocessing pipeline. The two-feature shallow tree was designated as the interpretable example before test evaluation. Any additional physical-channel experiments should be documented as exploratory extensions, with a separate validation-based selection protocol and preferably independent external test data for confirmatory claims.

The 24-input file contains raw ultrasonic channels; the 4- and 2-input files contain directional summaries of the original 24 sensors. The latter are not direct measurements of a reduced physical sensor array. This is an offline multiclass classification experiment, not a closed-loop control or reinforcement-learning experiment. The target is the observed action, not optimality, collision avoidance, or trajectory tracking.

## 2. Files and ownership

| File | Operation | Responsibility |
|---|---|---|
| `config/evaluation.yaml` | New | Plot resolution and predeclared interpretation model |
| `src/heldout.py` | New | Verification, frozen test prediction, CSV and figure exports |
| `src/run_experiments.py` | Replace | Adds `evaluate` stage and `--evaluation-config` |
| `tests/test_heldout.py` | New | Frozen evaluation regression tests |
| `docs/PHASE5_EVALUATION.md` | New | This document |

`src/evaluation.py` remains unchanged and continues to own the shared `classification_metrics()` function. This is intentional: Phase 4 recorded hashes for the metric, training and data modules. A dedicated held-out orchestration module keeps those training dependencies byte-for-byte unchanged rather than modifying them after models are frozen. The CLI is the only existing Python file changed in Phase 5. `config/project.yaml`, `config/models.yaml`, `src/data.py`, `src/models.py`, `requirements.txt`, previous tests and all previous results are retained. No new dependencies or system installations.

Functions in `src/heldout.py`:

- `verify_training(config, audit, split, models_config)` checks the frozen protocol, artifacts, environment and selected validation records before deserialization.
- `save_figures(root, scores, per_action, confusion, models, frames, split, labels, settings)` exports visualizations from existing predictions and frozen model objects; fits nothing.
- `run_evaluation(config, evaluation_config, models_config)` loads audited data, verifies training, predicts test actions and writes outputs and manifest.

## 3. Setup and execution

Use the existing clean shell and virtual environment, from the repository root. If already active, do not open another shell:

```bash
env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" PATH="/usr/bin:/bin" /bin/bash --noprofile --norc
source .venv/bin/activate
python -m pip check
```

Install no new packages. Do not run `train` again just to evaluate. Preserve the original local `results/models/*.pkl` and `training_manifest.json`.

```bash
python -m unittest discover -s tests -v
python -m src.run_experiments --stage evaluate
tree results/evaluation
```

Expected on production data: 24 unit tests, 12 model configurations, 1,092 test rows each, 13,104 total prediction records and 12 hashed output artifacts (plus manifest). Unit tests run on synthetic fixtures in temporary directories, never on the production test set. A failure must be diagnosed before using outputs; failed evaluation removes the success manifest even if stale or partial CSVs remain.

### 3.1 Integrity and security

The evaluation verifies `load_verified_datasets()` against original source hashes and canonical partition assignments; then checks training status, fit/selection partitions, seed, source/split hashes, model-grid bytes, library versions, Python major/minor version, three unchanged training module hashes, selected metadata, validation scores, and all 17 frozen artifact hashes. The historical CLI hash is retained in the training manifest and the new CLI hash is recorded separately, because adding this stage necessarily changes the CLI. The evaluation refuses mismatched data, code, model settings or package versions; do not bypass checks to force success. If a hash mismatch occurs, compare the actual bytes to the training-time versions, including final newline differences. The correct data file on Andres's laptop had the SHA-256 `158323cb5b5f417befb0b749cc460788973c7e857cc48ece46fcbd472eb62880` when Phase 4 ran. Do not blindly replace it with a similar-looking file. No new packages are required; keep the original venv.

Pickle can execute arbitrary code. Only evaluate the trusted locally generated Phase 4 `.pkl` files; don't load third-party pickle files or commit them. Hash checks detect changes relative to the manifest, not authenticity of a malicious manifest. The independently verified results in this handoff were obtained by reproducing Phase 4 on the real data in a separate environment, with all 66 candidate records identical to Andres's archived validation CSV, then evaluating those locally generated models. His uploaded serialized files were not deserialized. The exact laptop-frozen models must be evaluated locally to confirm the results, not replaced by the verification models.

### 3.2 Test protocol

| Partition | Row interval [start, end) | Samples | Role |
|---|---:|---:|---|
| Train | 0–3228 | 3228 | Fit only |
| Gap 1 | 3228–3273 | 45 | Excluded |
| Validation | 3273–4319 | 1046 | Select only |
| Gap 2 | 4319–4364 | 45 | Excluded |
| Test | 4364–5456 | 1092 | Evaluate only |

The tree/forest input representations and logistic scaler remain exactly as saved. No refitting, resampling, rebalancing or filtering the test rows. The 45-row gaps reduce immediate temporal adjacency but do not guarantee statistical independence; the holdout comes from the same recorded sequence, not a new robot or environment.

## 4. Equations and direct course connections

### Lecture 04 — Generalization and model complexity selection

Lecture 04 slides 8–11 discuss evaluation and generalization; slide 17 specifies choosing model and metric, splitting data, fitting candidates, selecting on validation, and an optional final refit. We chose not to refit so the evaluated model is the same estimator used during validation. Slides 18–21 discuss bias/variance and over/underfitting. Compare train/validation/test macro-F1; a gap is diagnostic, not definitive proof of a mechanism. Define `gap_train_test = F1_train − F1_test`, `gap_validation_test = F1_validation − F1_test`. Positive means the earlier partition scored higher. Different class distributions and temporal shift can also influence these differences.

### Lecture 07 — Classification metrics

Lecture 07 slide 6 gives the binary confusion matrix and accuracy, precision, recall and F1; slide 7 demonstrates calculating them from counts; slide 10 addresses differing costs of errors. We generalize these to the four recorded actions using one-vs-rest counts. Let C_ij be the number with actual class i and predicted class j. Rows are actual and columns are predicted. For class c:

```
TP_c = C_cc
FP_c = sum_i C_ic − C_cc
FN_c = sum_j C_cj − C_cc
precision_c = TP_c / (TP_c + FP_c)
recall_c = TP_c / (TP_c + FN_c)
F1_c = 2 precision_c recall_c / (precision_c + recall_c)
accuracy = trace(C) / sum_ij C_ij
macro_F1 = (1/K) sum_c F1_c
balanced_accuracy = mean recall over classes present in the evaluated partition
```

F1 is the harmonic mean in slide 6, equivalent to `2 / (1/P + 1/R)` when both are positive. Macro-F1 and balanced accuracy are our project-specific multiclass extensions; macro-F1 always includes all four configured classes, with undefined precision/recall/F1 assigned zero by the shared implementation. All four classes occur in the real test split. Row-normalized confusion entry is C_ij / sum_j C_ij; zero-support rows are plotted as zeros and must not be interpreted as actual measured recall. Test support: 429 forward, 148 slight right, 408 sharp right, 107 slight left. Primary metric is macro-F1 because accuracy can be dominated by frequent actions. For the majority baseline, accuracy = 429/1092 = 39.2857%; forward precision = 429/1092, recall = 1, F1 = 2×429/(1092+429) = 0.564103; other F1 scores are zero, so macro-F1 = 0.141026. Balanced accuracy = 1/4.

### Lectures 09–11 — Tree learning and model complexity

Lecture 09 slides 8–12 and 16–17 present greedy feature/cutpoint selection and classification impurity. Gini impurity `G(R) = 1 − sum_c p_c²`; weighted decrease `G(parent) − (N_L/N)G(L) − (N_R/N)G(R)`. Lecture 10 slides 10–13 address tree regularization and hyperparameter selection; slides 14–19 cover bootstrap/bagging. Lecture 11 slides 5–9 discuss bagging and random forests, including feature subsampling. We trained a depth-3 four-leaf tree and a 150-tree ensemble for the two directional features, using validation macro-F1 for selection. The plotted tree shows the training node samples and impurity; do not confuse those node counts with test counts. The decision-region plot shows frozen predictions on a grid over the training feature bounds, and overlays training observations only. It is not a physical map or a test scatterplot. The learning rules are thresholds discovered by the fit, not programmed constants. Random forest aggregation uses mean class probabilities in sklearn rather than the literal hard-vote illustration in the lecture. See `PHASE4_MODELS.md` for logistic regression, scaling and regularization formulas.

### Lecture 17 — Engineering ML workflow

Slides 4–5 use a sensor-classification example and describe problem identification, EDA, data preparation, model selection, optimization, evaluation and interpretability. Our sequence mirrors it. Slides 6–7 discuss collinearity and informative feature combinations. The directional summaries are given by the dataset, not learned PCA components. No PCA analysis was performed in the core project. Lecture 21 slide 25 distinguishes learning labeled mappings from reinforcement learning; we classify recorded actions and do not optimize reward.

## 5. Actual independent verification results

The following were calculated on the original 1,092 held-out observations using locally recreated Phase 4 models. All 66 validation candidate records matched the supplied `results(3).zip` CSV exactly. Confirm against the local `test_metrics.csv` before claiming final team results. Values below are fractions converted to percentages and rounded.

### Test macro-F1 (%)

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority | 14.10 | 14.10 | 14.10 |
| Logistic regression | 68.90 | 91.09 | 91.43 |
| Decision tree | 96.67 | 100.00 | 100.00 |
| Random forest | 98.52 | 100.00 | 100.00 |

### Test accuracy (%) and errors (in parentheses)

| Model | Raw 24 | Directional 4 | Directional 2 |
|---|---:|---:|---:|
| Majority | 39.29 (663) | 39.29 (663) | 39.29 (663) |
| Logistic regression | 70.88 (318) | 92.03 (87) | 92.49 (82) |
| Decision tree | 97.62 (26) | 100.00 (0) | 100.00 (0) |
| Random forest | 98.63 (15) | 100.00 (0) | 100.00 (0) |

Source: verification `results/evaluation/tables/test_metrics.csv` (independent run, not laptop output). The reduced tree and forest each made zero errors on the finite holdout; they are tied on observed performance, not proven equivalent across operating environments. The raw decision tree's 15 of 26 errors were actual Slight Left Turn predicted Move Forward (15/107 of the actual Slight Left Turn class); the two-feature logistic model misclassified 82 observations, with 48 forward errors and 19 slight-left errors. See `confusion_matrices.csv` and `misclassified.csv` for counts. These are deviations from recorded actions; not measured failures or collision risks.

## 6. Engineering interpretation

- Dimensionality decreases by `(1 − 2/24) × 100 = 91.67%` when using the two supplied directional features. This does not measure physical hardware reduction, latency, energy, memory or cost savings.
- Test macro-F1 changes from raw24 to dir2 by +22.53 pp (logistic), +3.33 pp (tree), +1.48 pp (forest). The relative comparison uses the same test observations and same candidate-grid sizes; no causal claim follows from the comparison.
- A 3-split, 4-leaf tree matches the 150-tree forest on this holdout. Interpretability is the differentiator, not an experimentally measured runtime or energy advantage.
- Learned thresholds from the frozen tree (rounded): front ≤ 0.9005 m → Sharp Right; otherwise left ≤ 0.4945 m → Slight Right; otherwise left ≤ 0.9010 m → Forward; otherwise Slight Left. They agree with the training EDA boundaries and recorded validation/test actions. This is an inferred policy representation, not independently verified controller source code.
- Directional summaries may encode the information used to generate the action labels. That makes strong classification performance plausible, while limiting claims about general navigation or robustness. The source dataset is narrow: recorded wall-following observations from one robot. No closed-loop deployment or new-environment evaluation.
- Zero test errors do not prove a true error probability of zero; sequential dependence makes naive independent-binomial confidence intervals questionable. Avoid presenting a formal statistical confidence claim without an appropriate dependence-aware method.

## 7. Outputs and presentation use

`results/evaluation/` contains the following. All CSV metrics use fractions (0–1), not percentages. All table rows are in deterministic model/representation and configured label order.

| Output | Interpretation |
|---|---|
| `tables/test_metrics.csv` | 12 rows; test metrics, errors, feature count, selected ID, saved training/validation macro-F1, gaps |
| `tables/per_action_metrics.csv` | 48 rows; precision, recall, F1, support per model/action |
| `tables/confusion_matrices.csv` | 192 rows; actual/predicted, absolute count, fraction of actual class |
| `tables/predictions.csv` | 13,104 rows; configuration, row ID, actual/predicted, correctness |
| `tables/misclassified.csv` | Error-only subset of predictions with same-row front/left directional values for context (not predictors for raw models) |
| `figures/macro_f1_vs_dimensions.png` | Primary test macro-F1 comparison; coincident tree/forest points represent ties |
| `figures/model_comparison.png` | Accuracy and balanced accuracy grouped bars |
| `figures/confusion_matrices.png` | 12 matrices, actual rows, predicted columns; color = row fraction, annotation = count |
| `figures/per_action_recall.png` | Recall across all actions and configurations |
| `figures/generalization.png` | Training, validation, held-out macro-F1 |
| `figures/learned_tree.png` | Frozen tree splits, training impurity and node counts |
| `figures/decision_regions.png` | Frozen predicted regions, training points |
| `evaluation_manifest.json` | Evaluation success, input and output hashes, model and prediction counts, versions |

For the five-minute presentation, prioritize the earlier directional scatter, macro-F1 plot, and decision tree or decision-region plot. Use per-action recall/confusion matrices as supporting evidence or Q&A backup. Avoid trying to show all seven charts in five minutes. Lecture 09 slide 3 rubric emphasizes engineering motivation, quantitative method comparison, results/alternatives and discussion; use the plot and learned rules to connect the results to that rubric.

## 8. Acceptance checks and git

```bash
python - <<'PY'
import json
from pathlib import Path
from src.data import file_sha256
root = Path('results/evaluation')
m = json.loads((root/'evaluation_manifest.json').read_text())
assert m['status'] == 'passed' and m['test_scored'] and not m['refit']
assert m['n_test'] == 1092 and m['model_count'] == 12
assert m['prediction_count'] == 13104 and len(m['artifacts']) == 12
assert file_sha256(root.parent/'training_manifest.json') == m['training_manifest_sha256']
for name, digest in m['artifacts'].items():
    assert file_sha256(root/name) == digest, name
print('All 12 evaluation artifacts and training-manifest link verified.')
PY
```

The original `training_manifest.json` still says `test_scored: false` because it describes Phase 4 only; the new evaluation manifest records the test evaluation. Do not edit it. If training or data changes after evaluation, the old evaluation manifest no longer establishes current provenance; check the training-manifest and split links before using reports. Do not rerun model selection after test results are known. Reproducing the already-frozen evaluation without changing anything is fine.

```bash
git add config/evaluation.yaml src/heldout.py src/run_experiments.py tests/test_heldout.py docs/PHASE5_EVALUATION.md
git add results/evaluation/
git status --short
git commit -m "Evaluate frozen classifiers on the chronological test partition"
```

### Verified delivered file integrity

```text
01271ce3a05cd4e7929d637179daa89ad3721102866ab31c1c796e0e7a501e8b  src/heldout.py
e832a603f6a8376389e9725a948357b1ffb01b2f06e897097817255a1abcf2d8  src/run_experiments.py
75edea86e7f428e16a36f7aa08161e99ec1d79cf1a79d63e7c49d67b94c5168d  tests/test_heldout.py
8784601e4995f28c8be92d8046b8729541cbae557f74afe7cc2a35cd66456e96  config/evaluation.yaml
```

Expected source line counts: `src/heldout.py` 348, `src/run_experiments.py` 108, `tests/test_heldout.py` 131 (with terminal newlines).

### Tests and verification status

24 tests passed in independent verification (4 new): output row integrity/no fitting, altered model bytes rejected before pickle load, altered grid rejected, stale success marker removed on invalid split. Full-size actual UCI evaluation separately passed, all 12 artifact hashes checked, and all previous training artifacts unchanged. Laptop execution pending; environment differs in Python minor and transitive dependency versions, so the verification used locally trained models, not cross-version deserialization of laptop artifacts.

## 9. Sources and next steps

- Columbia MECE 4520, Fall 2026, supplied lecture archive: `MECE4520_fall_2026_04.pdf`, `_07.pdf`, `_09.pdf`, `_10.pdf`, `_11.pdf`, `_17.pdf`, and separately supplied `_21.pdf`; printed slide numbers referenced above. Official course: https://changyaochen.github.io/MECE4520/.
- Freire, A., Veloso, M., & Barreto, G. (2009). Wall-Following Robot Navigation Data. UCI Machine Learning Repository. https://doi.org/10.24432/C57C8W .
- `docs/PROJECT_PLAN.md`, `docs/PHASE1_SETUP.md`, `docs/PHASE2_EDA.md`, `docs/PHASE4_MODELS.md`; team Phase 4 validation output and training manifest.

Phase 6: consolidate quantitative claims, model limitations and engineering interpretation using locally verified outputs; prepare final presentation figures. Phase 7: optional actual raw-channel subset analysis, separately identified as exploratory if using the now-revealed holdout. Phase 8: five-minute presentation, two-minute Q&A. Preserve the already completed core experiment; do not delay presentation for optional work.
