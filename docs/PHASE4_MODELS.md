# Phase 4 — Model training and validation freeze

**MECE 4520 — Data Science for Mechanical Systems, Fall 2026**  
**Project:** How Many Sensors Does a Robot Actually Need?  
**Technical scope:** Predicting wall-following actions from reduced ultrasonic sensor information.  
**Revision:** December 6, 2026. Phase 4 implementation and reference verification.

This is the current implementation handoff. Read with `PROJECT_PLAN.md`, `PHASE1_SETUP.md`, and `PHASE2_EDA.md`. Where this document differs from the original plan, the explicit Phase 4 decisions below supersede it. Phase 5 will be a separate held-out evaluation; do not score test data in Phase 4.

## 1. Objective and scope

Our classification problem is to learn a mapping from an instantaneous vector of sensor-derived features to one of four **recorded** wall-following actions. We compare four simple supervised-learning model families on three aligned input representations. This is offline action prediction, not a new controller, SLAM, reinforcement learning, or evidence of safe navigation.

| Representation | Features | Interpretation |
|---|---:|---|
| `raw24` | 24 | Original ultrasonic channels, `US1` through `US24` |
| `dir4` | 4 | Derived front, left, right, back directional minimum-distance features |
| `dir2` | 2 | Derived front and left distance features |

The 4/2-dimensional files are summaries of measurements from the 24-channel robot. Reducing from 24 to 4 features reduces input dimensionality by 83.33%; from 24 to 2 by 91.67%. Neither number measures hardware removal, computing savings, or navigation safety. See [UCI dataset documentation](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) and [dataset DOI](https://doi.org/10.24432/C57C8W).

Phase 2 found that class-conditioned ranges in the two directional features were almost visually separable by axis-aligned thresholds, with no conflicting exact duplicate input vectors in the training sample. A decision tree is consequently promoted from optional to required. This is a decision based on training-only EDA, consistent with the instructor's request for simple, interpretable models. No EDA threshold is hardcoded in any model. We learn all decision thresholds from training examples.

## 2. Files and responsibilities

| File | Operation | Role |
|---|---|---|
| `config/models.yaml` | Add | Model hyperparameters and candidate grids |
| `src/models.py` | Add | Model construction, fitting, validation selection, freeze and provenance |
| `src/evaluation.py` | Add | Shared fixed-label classification metrics; reused in Phase 5 |
| `src/run_experiments.py` | Replace | Central CLI; existing audit and EDA stages remain available; add `train` |
| `tests/test_models.py` | Add | Grid, tie, scaler, freeze, leakage and failure regression checks |
| `tests/test_evaluation.py` | Add | Hand-calculated metric and invalid-input tests |
| `docs/PHASE4_MODELS.md` | Add | This handoff, course references and Phase 5 interface |

Keep the corrected Phase 2 `src/data.py` containing `load_verified_datasets()` unchanged. No modification to the original dataset, split, Phase 1 and Phase 2 configuration, requirements, or global Python/ROS environment is needed.

New Python interfaces:

- `build_candidates(settings, seed)` returns ordered, fresh estimator/parameter pairs. Simpler parameter choices appear first so ties are deterministic.
- `select_model(candidates, X_train, y_train, X_val, y_val, labels)` fits all candidates on training only, scores training/validation, and returns the candidate records, winning record and fitted estimator. The training score is diagnostic, never a selection criterion.
- `classification_metrics(y_true, y_pred, labels)` returns aggregate scores and ordered per-class records. This is the only metric implementation to use in Phase 5.
- `run_training(config, models_config)` orchestrates verified loading, selection and saving. It returns the results directory.

## 3. Exact experimental protocol

Use the canonical `results/split_manifest.csv` generated in Phase 1. All intervals are zero-based, end-exclusive:

| Partition | Range | Rows | Phase 4 use |
|---|---|---:|---|
| Train | `[0:3228]` | 3,228 | Fit models and fit preprocessing |
| Gap 1 | `[3228:3273]` | 45 | Excluded |
| Validation | `[3273:4319]` | 1,046 | Select model hyperparameters |
| Gap 2 | `[4319:4364]` | 45 | Excluded |
| Test | `[4364:5456]` | 1,092 | No prediction or scoring until Phase 5 |

The loader still reads/verifies the full dataset for schema, hash and split integrity. That is not model fitting or test-performance evaluation. Model construction uses explicitly configured feature columns and only train/validation row IDs. The gaps mitigate local temporal dependence but do not prove independence. Do not shuffle, drop duplicates, add lagged inputs, rebalance validation/test data, or alter the split. Keep the shared seed (`42`).

### 3.1 Candidate grid

| Model ID | Estimator | Grid | Candidates per representation |
|---|---|---|---:|
| `dummy` | `DummyClassifier` | most frequent training action | 1 |
| `logreg` | `StandardScaler` + `LogisticRegression` pipeline | `C = [0.1, 1.0, 10.0]`; `lbfgs`; `max_iter=2000`; default L2 in pinned sklearn 1.8.0 | 3 |
| `tree` | `DecisionTreeClassifier` | Gini; depth `[2,3,4,6]`; leaf size `[1,5,10]` | 12 |
| `rf` | `RandomForestClassifier` | 150 trees; Gini; bootstrap; sqrt feature subsampling; depth `[6,12,None]`; leaf size `[1,5]`; two workers | 6 |

No class weights or resampling. Only logistic regression requires scaling; the tree thresholds remain in original feature units. `null` in YAML means unlimited maximum depth, not the absence of a candidate. All remaining estimator parameters are exported in `selected_params.json`. The per-representation tuning budget is exactly 1+3+12+6=22, giving 66 candidate fits and 12 selected models. Each candidate is newly created for each representation.

### 3.2 Selection and freeze

For each representation/model, maximize validation macro-F1, not accuracy or training F1. Exact ties resolve in favor of the first candidate in the following order: smaller C for logistic regression; shallower maximum depth, then larger minimum leaf size for tree/forest; unlimited depth last. This is an exact tie, not a tolerance interval. Retain the originally fitted winning estimator; do **not** refit on combined training and validation. Lecture 04 slide 17 calls a final refit optional; our project deliberately omits it so the same fitted models can be evaluated later. If convergence fails the run stops rather than accepting a partially converged logistic model.

## 4. Lecture cross-reference and mathematical formulation

The references below use the original lecture PDF filenames and printed slide numbers. The lecture slides were reopened and inspected for this revision. The formulas below restate the course concepts in notation suitable for our four-class problem. Distinguish the binary formulas in the lectures from the multiclass implementation extensions. No claim is made that every extended formula was printed verbatim in the slides.

### 4.1 Generalization and bias–variance tradeoff

**Lecture 04 (`MECE4520_fall_2026_04.pdf`), slides 11, 14, 17–21.** The lecture distinguishes direct holdout assessment from indirect adjustment of training error, and outlines selecting complexity using a validation set before final assessment. Lecture 16 slides 7–8 introduce sequential data; this motivates acknowledging dependence, although the exact chronological split and gap are our design decisions. Lecture 17 slide 5 outlines problem identification, EDA, preparation, model selection, optimization, evaluation and interpretability.

Write the feature representation as \(x_i\in\mathbb R^d\), label \(y_i\in\{1,2,3,4\}\). We learn \(\hat f_d\) using training observations and select hyperparameters by

$$
\hat\theta_{d,m}=\arg\max_{\theta\in\Theta_m} F_{1,\mathrm{macro}}\big(y_{\mathrm{val}},\hat f_{d,m,\theta}(X_{\mathrm{val}})\big).
$$

The held-out test partition is reserved for the later report of generalization. Do not select a model by its test performance. Training error versus validation error is a diagnostic of generalization; it does not by itself identify bias or variance quantitatively.

### 4.2 Majority baseline

This is a project-added sanity check rather than a lecture-specific algorithm. It makes a constant prediction:

$$
\hat y=\arg\max_{c}\sum_{i\in\mathrm{train}}\mathbf 1(y_i=c).
$$

Because all representations have identical labels and training rows, baseline predictions must be identical. The training majority class is `Move-Forward` (1,282 of 3,228). It is not an acceptable claim of meaningful navigation by itself.

### 4.3 Logistic regression, scaling and regularization

**Lecture 05, slides 11–14, 16–20:** logistic function, odds/logit, MLE and binary cross-entropy. In the binary lecture example,

$$
\sigma(z)=\frac{1}{1+e^{-z}},\qquad p_i=\sigma(x_i^T\beta),\qquad
L_{\mathrm{BCE}}=-\frac1n\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
$$

**Lecture 06, slides 15–19 and 24:** numerical optimization and standardization. Fit the scaler on training only:

$$
z_{ij}=\frac{x_{ij}-\mu_{j,\mathrm{train}}}{s_{j,\mathrm{train}}}.
$$

Here `StandardScaler` uses the training population standard deviation (zero variance features get a scale of one). The scaler is part of the persisted pipeline and is reused unchanged on validation and test. We use L-BFGS, not a hand-written gradient descent; Lecture 06 provides the optimization motivation.

**Lecture 08, slides 10–13:** objective `J = L + lambda Omega` and L2 penalty. Our implementation uses the multiclass extension: logits \(a_c=w_c^Tz+b_c\), softmax probabilities and categorical cross-entropy:

$$
p_c(z)=\frac{e^{a_c}}{\sum_{j=1}^4e^{a_j}},\qquad
L=-\frac1n\sum_{i=1}^n\log p_{y_i}(z_i),\qquad
J=L+\lambda\,\Omega(W),\quad \Omega(W)=\sum_c\|w_c\|_2^2.
$$

The last expression is a schematic regularized objective, not a statement of the library's exact numerical normalization of the penalty. In scikit-learn `C` is inverse regularization strength; smaller C implies stronger regularization. The model predicts the largest class probability. Pairwise class decision boundaries are linear in the standardized features. Multiclass softmax/categorical cross-entropy extend the binary treatment in Lecture 05; they are not an independent course requirement.

### 4.4 Decision tree

**Lecture 09, slides 8–12 and 16–17:** greedy splitting of feature \(X_j\) at cut point \(s\), using impurity reduction. Slide 12 gives the Gini index for K classes:

$$
G(R)=\sum_{c=1}^K p_c(1-p_c)=1-\sum_{c=1}^K p_c^2.
$$

For candidate split into left/right child regions, maximize the weighted decrease:

$$
\Delta G=G(R)-\frac{n_L}{n_R+n_L}G(R_L)-\frac{n_R}{n_R+n_L}G(R_R).
$$

Each leaf predicts its most frequent class. **Lecture 10 slides 10–13** explain controlling overfitting with max depth and minimum leaf size, followed by tuning. Here `max_depth` and `min_samples_leaf` are chosen using validation F1, while Gini is the training split criterion. Do not confuse these two objectives. Learned rules are exported in `tree_rules_*.txt`; they are especially useful for the two-feature model. This project adds the shallow tree because the EDA suggests interpretable axis-aligned thresholds.

### 4.5 Random forest

**Lecture 10, slides 14–19; Lecture 11, slides 5–9 and 17:** bootstrap samples, bagging, tree aggregation, feature subsampling at each split, regularization. The lecture introduces bagging for classification as a majority vote; scikit-learn's implementation instead averages class probability estimates and predicts the maximum:

$$
\hat p_c(x)=\frac1B\sum_{b=1}^{B}\hat p_{b,c}(x),\qquad \hat y(x)=\arg\max_c\hat p_c(x).
$$

Here \(B=150\), with bootstrapping on training rows only. `max_features="sqrt"` makes the default candidate-feature count approximately the square root of the number of input features, as discussed on Lecture 11 slide 7 (implementation integer truncation/minimum one gives 4, 2 and 1 for our dimensions). The forest may be more flexible than one tree, while aggregating less-correlated trees can reduce variance. This does not guarantee better performance than a shallow tree. We use the agreed chronological validation partition, not OOB performance, for selection. The difference in feature subsampling across dimensions follows the same sqrt policy; do not claim all internal model sizes are identical.

### 4.6 Classification metrics

**Lecture 07 slide 6 (binary metrics and confusion matrix), slides 7–10 (examples and error tradeoffs).** For each action treated as positive versus the remaining actions:

$$
P_c=\frac{TP_c}{TP_c+FP_c},\qquad R_c=\frac{TP_c}{TP_c+FN_c},\qquad F_{1,c}=\frac{2P_cR_c}{P_c+R_c}.
$$

Our multiclass extensions are:

$$
F_{1,\mathrm{macro}}=\frac14\sum_{c=1}^{4} F_{1,c},\qquad
\mathrm{Accuracy}=\frac{\#\{\hat y_i=y_i\}}{n},\qquad
\mathrm{Balanced\ Accuracy}=\frac1{|S|}\sum_{c\in S}R_c,
$$

where \(S\) contains the classes present in the evaluated true labels. Undefined per-action precision, recall and F1 are set to zero for the numeric report, and zero support is recorded explicitly. Macro-F1 includes all four classes, even if a class is absent; balanced accuracy averages only supported classes. In our real dataset all four occur in each of train, validation and test. Slight Left Turn represents only 183/3228 = 5.67% of training observations; macro-F1 prevents the majority actions from dominating the comparison.

Lecture 07's ROC/AUC content is relevant background but not required for this four-class label comparison. We are not estimating calibrated probabilities, collision rates, or future rewards. Lecture 21 (`MECE4520_fall_2026_21.pdf`), slide 25, distinguishes supervised mapping from features to target from reinforcement learning involving actions and rewards. Despite our target being an action, our task is supervised learning because recorded labels, not a reward objective or environment interaction, drive training. Lecture 21 slides 2–5 and 24 clarify that RL policy/value analysis would require a different formulation.

## 5. Running on the G14

From the repository root, use the existing clean shell and activated `.venv`. If starting a new terminal:

```bash
env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" PATH="/usr/bin:/bin" /bin/bash --noprofile --norc
source .venv/bin/activate
```

No dependency updates are necessary. Do not use sudo or change global settings. If a teammate needs installation, use `python -m pip --require-virtualenv install -r requirements.txt` in the isolated environment. Check `python -m pip check` first.

```bash
# Check the whole pipeline, not just the newly added tests.
python -m unittest discover -s tests -v

# Fit and select; no test scoring.
python -m src.run_experiments --stage train

# Inspect frozen results.
cat results/tree_rules_dir2.txt
python - <<'PY'
import pandas as pd
v = pd.read_csv('results/validation_metrics.csv')
print(v.loc[v['selected'], ['feature_set','model','macro_f1','accuracy','balanced_accuracy','train_macro_f1']].to_string(index=False))
PY
```

For resource-constrained environments, optionally prefix the training command with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` to cap native math threads for that process. `n_jobs` is in the YAML. These settings do not change the global environment. No need to redownload data or run audit again unless actual source verification requires it. Never regenerate an audit merely to suppress an unexplained hash mismatch.

### 5.1 File integrity check

The delivered Python files contain the following line counts and SHA-256 hashes (LF line endings). A changed final newline can change a hash even when Python executes identically. Given the earlier truncated-file issue, use these checks if imports fail.

- `src/evaluation.py` — 44 lines; SHA-256 `d775fc7e135ed64bd4038ec6ed37c13299b363e1c48d52da50d502bc775b4c2a`
- `src/models.py` — 238 lines; SHA-256 `d34fe9012033a70aee0e1beb5a6b92ca62eb1476a81ba7c3f79214f1b84eea03`
- `src/run_experiments.py` — 104 lines; SHA-256 `4ea8d4eafbbb7644e7fc9bd57a0568f5343651b3a356c347b6fb6dba27f868a7`
- `tests/test_evaluation.py` — 27 lines; SHA-256 `d32767bcf8638a0b296696c360293b842577d79d0b309c37287b78a66eb78a62`
- `tests/test_models.py` — 121 lines; SHA-256 `10cf036b2fc1a6bb3e310a0b689a6b7ecce2f6cdd773fec1daaab901b83d9593`

## 6. Output contract and acceptance checks

The training run adds these files in `results/`:

- `validation_metrics.csv`: one row per candidate. Columns: `feature_set,model,candidate_id,params_json,macro_f1,accuracy,balanced_accuracy,train_macro_f1,n_train,n_val,seed,selected`. Scores are fractions (0–1). Candidate IDs are zero-based within each family and representation. Exactly 66 data rows, exactly 12 selected rows.
- `selected_params.json`: label order, source/split hashes, seed, fit/selection partitions, no-refit flag, per-representation feature order, selected parameters, full estimator/scaler parameters, validation macro-F1 and accuracy, frozen model filenames and hashes, plus realized tree complexity.
- `tree_rules_raw24.txt`, `tree_rules_dir4.txt`, `tree_rules_dir2.txt`: learned decision-tree text. Thresholds printed to six decimal places are for explanation, not a replacement for the fitted model.
- `models/{raw24,dir4,dir2}_{dummy,logreg,tree,rf}.pkl`: 12 locally serialized fitted estimators. Logistic models include the fitted scaler. No manual model re-creation in Phase 5.
- `training_manifest.json`: success marker, library versions, source and split hashes, full model config, code hashes, optional Git HEAD, counts, runtime, and 17 artifact hashes. `test_scored` must be `false`. The Git HEAD may refer to the preceding commit if code has not yet been committed; code hashes identify the actual implementation used.

The manifest is written only after a successful complete run. At the start of a new run, any earlier training manifest is removed; if the new run fails, do not use the remaining partial or stale model files. If another stage has already opened the test partition, do not rerun this stage for optimization; a genuine bug fix requires a documented protocol change and regenerated affected results.

Verify before accepting Phase 4:

```bash
python - <<'PY'
import json
from pathlib import Path
import pandas as pd
from src.data import file_sha256
r = Path('results')
m = json.loads((r/'training_manifest.json').read_text())
v = pd.read_csv(r/'validation_metrics.csv')
assert m['status'] == 'passed' and m['test_scored'] is False
assert m['fit_partition'] == 'train' and m['selection_partition'] == 'validation'
assert (m['n_train'], m['n_validation']) == (3228, 1046)
assert (len(v), int(v['selected'].sum())) == (66, 12)
assert (m['candidate_count'], m['selected_count']) == (66, 12)
assert len(m['artifacts']) == 17
for name, digest in m['artifacts'].items():
    assert file_sha256(r/name) == digest, name
for _, group in v.groupby(['feature_set','model']):
    assert group.loc[group['selected'], 'macro_f1'].item() == group['macro_f1'].max()
print('Phase 4: 66 candidates, 12 frozen models, all 17 artifact hashes verified.')
PY
```

Pickle files can execute code when loaded. Only load files generated by your own trusted local training run; SHA-256 is an integrity check, not a trust or signature guarantee. Do not commit or share arbitrary pickle files. Keep the fitted files locally for Phase 5 in the same dependency environment; teammates can independently reproduce training from the same data/configuration. The existing `.gitignore` excludes `results/models/`. Commit the code and compact results, not the raw data, venv, or pickle binaries.

```bash
git check-ignore results/models/dir2_tree.pkl
git add config/models.yaml src/models.py src/evaluation.py src/run_experiments.py \
    tests/test_models.py tests/test_evaluation.py docs/PHASE4_MODELS.md
git add results/validation_metrics.csv results/selected_params.json results/training_manifest.json \
    results/tree_rules_raw24.txt results/tree_rules_dir4.txt results/tree_rules_dir2.txt
git status --short
git commit -m "Train and freeze four classifier families on the shared validation split"
```

## 7. Reference verification and preliminary findings

The implementation was executed against the actual original dataset and Phase 1 audit contained in the user's uploaded repository ZIP, using the corrected Phase 2 `data.py` (the older copy in that ZIP had been truncated). The laptop's local repository was not modified. The test suite used synthetic fixtures only; the reference training execution used the real research data and frozen split. Reference runtime is not a guarantee for another system.

- 20/20 unit tests passed (14 original + 6 new). The new tests cover fixed-label metric arithmetic, invalid label alignment, grid coverage, exact tie handling, train-only scaling, full candidate/model/artifact export, gap/test input perturbation isolation, and failure invalidation.
- Real-data training: 66 candidates and 12 selected models; all 17 artifact hashes verified. Reloaded all 12 trusted local models and confirmed their validation macro-F1 matched saved records. No test predictions made.
- Reference environment: Python 3.13.5; NumPy 2.3.5, pandas 2.2.3, PyYAML 6.0.3, scikit-learn 1.8.0; transitive versions differ from the user's G14. Local execution must be verified independently.

Reference **validation** macro-F1 (rounded to six decimals):

| Model | raw24 | dir4 | dir2 |
|---|---:|---:|---:|
| Majority | 0.151333 | 0.151333 | 0.151333 |
| Logistic regression | 0.632984 | 0.958244 | 0.958183 |
| Decision tree | 0.968289 | 1.000000 | 1.000000 |
| Random forest | 0.975882 | 1.000000 | 1.000000 |

Source: reference `validation_metrics.csv`, filtered to selected candidates. These values were obtained during model selection and are **not final test results**. In particular, the perfect validation scores must not be presented as verified unseen test performance or as proof of a universally valid navigation policy.

Both reduced-feature trees selected `max_depth=3`, `min_samples_leaf=10`. The learned two-feature tree has depth 3 and four leaves, and uses approximately these rules (from `tree_rules_dir2.txt`):

```text
front <= 0.900500 m              -> Sharp Right Turn
front > 0.900500 m:
    left <= 0.494500 m           -> Slight Right Turn
    0.494500 < left <= 0.901000 m -> Move Forward
    left > 0.901000 m            -> Slight Left Turn
```

These rules are learned from the observations, not hardcoded from Phase 2 or independently established controller specifications. The training-only class boundaries explain why a shallow tree is a plausible good model. The poor raw24 logistic result and improvement with directional features could reflect the more task-aligned representation and the nonlinear min operations; causal explanations require further analysis. More dimensions need not improve a specific estimator's generalization. A validation score of 1 means all 1,046 validation actions were predicted correctly in this run.

## 8. Phase 5 handoff and presentation strategy

After the team verifies Phase 4, preserve the selected parameters and model files. The next stage should read the original dataset and manifest via `load_verified_datasets()`, verify source, split, configuration and artifact hashes against the training freeze, check matching library versions, then load only trusted local fitted model files. Do not fit or call `select_model` in Phase 5. Use the fixed test IDs `[4364:5456]` and identical label order, predict once per configuration, and compute `classification_metrics`. Save the final metrics, per-action metrics, per-row predictions, raw and normalized confusion matrices, and evaluation provenance according to the project plan. With 12 configurations expect 13,104 test predictions (12 x 1,092). Include decision tree in all final comparison outputs. Phase 5 is not implemented in this handoff.

For presentation purposes, preselect the two-feature shallow tree as the interpretable example based on its validation performance and lower complexity, not on future test scores. Include every model family in the comparison plot. Use only actual held-out results for final quantitative claims. Candidate talking points:

1. Problem: given recorded ultrasonic distance features, predict the recorded wall-following action.
2. Approach: three representations, four classifiers, chronological train/validation/test split; reference Lecture 04 and Lecture 07.
3. Results: test macro-F1 comparison and per-class error analysis; distinguish from validation scores.
4. Interpretation: compare shallow learned tree cut points with training-only directional scatter; reference Lectures 09–11. Explain the limited claim about reduced input dimensionality, not sensor removal.
5. Limitations and future work: actual physical channel subset and closed-loop evaluation could investigate the hardware question, but no claim is supported yet.

### Decision log (supersedes original plan where applicable)

| Decision | Reason |
|---|---|
| Phase 3 completed before EDA | Frozen partitions prevent held-out feature-driven EDA decisions |
| Add shallow decision tree, expanding 9 to 12 selected configurations | Training directional scatter and class ranges suggest threshold rules; Lectures 09–10 and instructor simplicity guidance |
| Keep original logistic/RF grids and no-refit protocol | Preserve fair comparison and planned scope |
| Save fitted estimators and separate `train` from future `evaluate` | Freeze actual fitted models before test evaluation |
| `evaluation.py` introduced now only for reusable metrics | Avoid metric duplication; Phase 5 will implement test exports/plots |
| Use existing dependencies and pickle, locally trusted only | Avoid new installations; preserve fitted preprocessing and model |
| No optional PCA, additional model families, or physical subset investigation in this phase | Prioritize the main experiment and presentation |

Do not change the core protocol in response to test results. Keep any later optional extensions separate, and explicitly document their selection protocol and limitations. The group should verify the assigned presentation slot and peer grading separately.
