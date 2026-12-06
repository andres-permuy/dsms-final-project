# MECE 4520 Final Project — Development Plan and Source of Truth

**Project:** How Many Sensors Does a Robot Actually Need?  
**Technical subtitle:** Predicting wall-following actions with reduced ultrasonic sensor information  
**Course:** Columbia University, MECE 4520 — Data Science for Mechanical Systems, Fall 2026  
**Team:** Three students; assign owners at kickoff  
**Revision:** 2.0 — December 6, 2026  
**Status:** Topic selected; implementation, model training and numerical findings are not yet verified.  
**Repository:** Existing team project repository (URL/path not supplied in this chat).  
**Authority:** This document supersedes the November 23 planning handoff for implementation, priorities, validation and schedule. Instructor announcements and CourseWorks supersede this document for course requirements.

> **For every teammate and development chat:** Read this document before making changes. Use the existing repository, preserve unrelated work, share the same data loader and split, and do not invent results. The objective is a small, complete, defensible engineering-data study, not a robot-control system or a large software project. Any deviation from the agreed experiment protocol must be documented before inspecting test results.

## 1. Executive decision

We will use the UCI Wall-Following Robot Navigation dataset to investigate how much ultrasonic measurement information is useful for predicting a mobile robot's recorded navigation actions. The dataset provides the same observations in three forms: 24 raw channels, four directional summaries, and two directional summaries. We will compare simple supervised classifiers using identical held-out rows.

The key distinction is **number of input features versus number of physical sensors**. The four- and two-feature versions are calculated from groups of the original physical sensors. They are not experiments on robots physically equipped with four or two transducers. We can ask whether compressed information is sufficient to imitate recorded actions; we cannot conclude that a robot can safely navigate after removing hardware. An optional raw-channel experiment addresses the literal title more directly without claiming deployment validation.

### Deliverable priorities

| Priority | Deliverable | Definition of done |
|---|---|---|
| P0 | Validated dataset and common split | All files load; shapes, labels and alignment verified; indices saved; class supports reported |
| P0 | Comparative experiments | Majority baseline, logistic regression, random forest on all three representations; identical held-out observations; metrics and predictions saved |
| P0 | Engineering interpretation | At least one comparison figure and one error-analysis figure; actual quantitative answer; limitations stated |
| P0 | Presentation | Five-minute self-contained talk and two-minute Q&A preparation; exported PDF or working Slides link; presentation slot and peer-grading assignments verified |
| P0 | Reproducibility | One documented entrypoint; source data provenance; dependencies; split and parameter records; regenerated plots and metrics agree with slides |
| P1 | Raw-channel subset ablation | Same evaluation on predeclared two and four original channels; no model or feature selection using test labels |
| P2 | Additional exploratory analysis | Training-only correlation plot, shallow decision tree, blocked validation sensitivity or causal lag features; at most one if time remains |

**No mandatory deep learning, ROS, simulation, hardware, dashboards, web application, control-policy deployment, or new data collection.** No additional project idea is being pursued. Stop adding features once the required results and talk are complete.

## 2. Course requirements and updated announcements

### 2.1 Confirmed requirements and logistics

| Requirement | Details | Source |
|---|---|---|
| Project weight | 40% of final course grade | [S1] |
| Team format | Engineering-data group project; up to five members, our three-person group fits | [S1], Lecture 11 slide 2 |
| Project purpose | Analyze data with class techniques, answer a meaningful engineering question, compare predictive approaches | [A1] |
| Presentation | **5 minutes total**, including any demo, followed by **2 minutes Q&A** | [A1], [A2], Lectures 11 and 19 |
| Presentation dates | Official website lists **December 8 and 10, 2026** | [S1], checked Dec 6 |
| Presentation equipment | USB-C preferred or HDMI; alternatively send professor a PDF or Google Slides link for his laptop | [A2] |
| Peer grading | Each team must know the **two teams** it is assigned to grade | [A2], [S3] |
| Evaluation | Earlier slides identify two peer evaluators, two TAs and lecturer; equal team grades unless otherwise requested | Lecture 11 slide 2 |
| Team registration | November 5 was the previously specified registration deadline | Lecture 11 slide 2 |

**Immediate administrative action:** The newest supplied message says presentations are “tomorrow,” but the current official schedule still shows Tuesday Dec 8 and Thursday Dec 10. If read literally on Sunday Dec 6, tomorrow is Monday Dec 7. The announcement's original send date and assigned presentation slot are not established. Do not assume we have until Dec 10. Verify the actual date/order, room, registration and peer assignments directly in CourseWorks or with course staff. Plan to be ready by Monday Dec 7. The peer-grading spreadsheet could not be accessed through the connected Google account (HTTP 403); a team member with access must open [S3] and record both assigned teams.

### 2.2 What Vlad's announcement changes [A1]

The November clarification encourages students to use an engineering dataset and investigate relationships or predictions using methods taught in class. Its wind-data example illustrates feature relevance, model comparisons, diminishing returns from adding predictors or history, and pattern analysis. These are **examples, not mandatory analyses**. We need not add forecasting, PCA, autoregression or clustering merely because they were mentioned.

The audience may not understand robotics. Use a simple picture or explanation of wall-following, a clear input-to-action classification task, and quantitative evidence before discussing engineering implications. Prefer models that train quickly and can be explained. Logistic regression and random forest are sufficient; a majority baseline provides a sanity check. A shallow decision tree is a possible alternative, not a required fourth model. Large neural architectures are explicitly discouraged. A successful project does not depend on attaining any specific score.

### 2.3 What Changyao's reminder changes [A2]

The five-minute talk and two-minute Q&A are firm. A presentation PDF or Google Slides link is acceptable for the lecturer's laptop; a demonstration is not stated as mandatory. Export a local PDF even if using Google Slides, verify readability on a projector, and avoid depending on Wi-Fi or a live notebook. The peer-grading responsibility is an additional required logistics item.

### 2.4 Rubric — Lecture 09, slide 3

The earlier handoff identifies four categories assessed on a 1–5 scale; no separate category weights were established in the supplied slide. The following is a paraphrase of the top-level expectations, not an invented grading formula.

| Category | What our presentation must show |
|---|---|
| Introduction | Engineering problem, connection to sensor-information tradeoff and a precise research objective |
| Method | Quantitative comparison against alternatives using a common evaluation procedure |
| Results | Actual results, comparisons across approaches and feature representations |
| Discussion | Engineering implications, limits and useful future work |

### 2.5 Unknowns and source precedence

No separate report, notebook, repository submission, mandatory demo or source-code submission deadline has been confirmed in the supplied materials. This does not establish that none exists. Verify CourseWorks before finalizing. The topic is consistent with the announced scope but explicit instructor approval has not been provided. The team should not wait for an optional topic approval before making progress. If the rubric or schedule changes, record the new announcement and update this file.

## 3. Course material and rationale

The official course sequence goes from engineering data and prediction to diagnosis, representation learning and decision-making. [S1] The prior handoff reviewed 19 PDFs numbered 01–12 and 14–20 plus the HW1 solution. Lecture 13 and later PDF slides are not in the supplied archive. The website lists later reinforcement learning topics; their presence on the schedule does not mean the PDFs were reviewed.

| Course material | Project use |
|---|---|
| Statistics and exploratory analysis (Lectures 01–03) | Class frequency, distributions, sensor correlations, sequential variability |
| Regression and classification (Lectures 02–07) | Distinguish continuous distance measurements from categorical labels; multiclass logistic regression and metrics |
| Validation, regularization, feature selection (Lectures 04, 08–09; syllabus) | Common holdout, temporal leakage precautions, scaling inside a pipeline, reduced representations |
| Trees and ensembles (Lectures 10–12) | Random forest as a nonlinear comparison; optionally shallow tree interpretation |
| Dataset repositories, neural networks (Lectures 14–15) | Public UCI data; neural networks are unnecessary here |
| Sequential data (Lecture 16) | Respect temporal order and autocorrelation; optional past-input study only |
| PCA and clustering (Lectures 17–18) | Optional exploration; not essential to main question |
| Bandits, MDPs and later RL (Lectures 19–20 and syllabus) | Context only: this study predicts recorded decisions, rather than learning a reward-based policy |

Primary references in the lecture archive: Lecture 09 slide 3 (rubric), Lecture 11 slide 2 (team and evaluation), Lecture 14 slide 2 (repositories), Lecture 17 slides 4–5 (modeling workflow), Lecture 19 slide 2 (presentation logistics). See prior handoff for the more extensive lecture summary.

### Why this idea was selected

The November brainstorming considered ten ideas: robot sensor reduction, machinery failure detection, airfoil noise regression, CNC tool wear, wind turbine performance, hydraulic diagnosis, gas turbine emissions generalization, turbofan remaining useful life, robot manipulator failure classification, and bandit maintenance decisions. Robot sensor reduction was selected because the real data already provide matched representations, the prediction task is bounded, the comparative experiments are quick, and the engineering tradeoff is easy to communicate. The previous preferred alternatives (AI4I maintenance and airfoil noise) are no longer active options unless an actual dataset blocker makes the current project impossible.

## 4. Dataset contract

**Authoritative dataset:** Freire, Veloso & Barreto, *Wall-Following Robot Navigation Data*, UCI Machine Learning Repository, DOI 10.24432/C57C8W. [D1] CC BY 4.0; attribute the original creators and dataset in README, presentation and any redistributed data.

The SCITOS G5 robot followed the wall of a room clockwise for four rounds. It has 24 ultrasonic sensors arranged around its body. UCI describes 5,456 sequential observations sampled at 9 Hz, with no missing values reported. Each of the three files has the same time steps. The labels are recorded actions, not future trajectories, collision outcomes, or optimal actions. [D1]

| File | Feature columns in documented order | Total columns |
|---|---|---:|
| `sensor_readings_24.data` | `US1` … `US24` | 25 |
| `sensor_readings_4.data` | `SD_front`, `SD_left`, `SD_right`, `SD_back` | 5 |
| `sensor_readings_2.data` | `SD_front`, `SD_left` | 3 |

Last column in each file: `action`. Exact labels, in a fixed display/metric order:

```text
Move-Forward
Slight-Right-Turn
Sharp-Right-Turn
Slight-Left-Turn
```

UCI defines the simplified distances using minima within directional 60-degree arcs. The two-feature representation retains front and left minima. It is not two raw channels. The raw channel geometry places US1 at the front and US13 at the back. Do not assume the remaining directional labels without checking UCI's angles and the group conventions. Do not invent units if not verified in the source metadata; label figures as distance readings rather than meters unless confirmed.

### Data acquisition and QA

1. Download the original three `.data` files from [D1]; preserve the files unchanged under `data/raw/`. Record download date, URL, license and SHA-256 hashes.
2. Inspect first lines and actual separator. The prior handoff suggested whitespace parsing but that was not verified; detect comma vs whitespace and validate the expected field count. Use `header=None`; never silently drop the first row.
3. Assign explicit schema and a common zero-based `row_id` based on original order. Preserve row order. Parse all features numerically and labels as strings; normalize only incidental surrounding whitespace.
4. Assert 5,456 rows each; feature counts 24, 4, 2; identical row-wise label vectors; expected four labels; finite features. Compare the first two directional features of the 4-feature file with the 2-feature file using a documented numeric tolerance (e.g., `atol=1e-8`, `rtol=0`). Fail loudly on inconsistency. Do not join on repeated labels.
5. Report class counts, min/max, missing values, duplicates, and example traces. Adjacent or repeated rows may be legitimate; do not deduplicate and destroy alignment. Inspect any unexpected values and document decisions rather than arbitrarily filtering.
6. Source documentation establishes same time steps and sequential acquisition; verify file order is consistent with the supplied data. Explicit lap identifiers are not provided in these flat files. Treat row order as the temporal proxy; do not infer lap boundaries or claim independent lap-wise testing without evidence.

**EDA figures (training portion for model-directed exploration):** class counts, distance traces for a short contiguous segment, and optionally a training-only front/left scatterplot colored by action or correlation heatmap. Full dataset integrity checks and split-support reporting are allowed, but no model/feature selection on test patterns or performance.

## 5. Research questions and hypothesis

- **RQ1 (primary):** How does held-out action-prediction performance change when inputs are represented as 24 raw channels, 4 directional summaries or 2 directional summaries?
- **RQ2 (primary):** Which of logistic regression and random forest performs better under the same data and evaluation protocol, and how does this vary with input representation?
- **RQ3 (primary):** Which classes are hardest to predict and which errors change when information is reduced?
- **RQ4 (P1):** How well can the models classify actions using only a predefined subset of 2 or 4 individual physical sensor channels?

Hypotheses (not findings): directional compression might retain much of the predictive information; the two-feature version may lose useful cues; nonlinear models may capture class boundaries more effectively. UCI describes the original investigation as testing nonlinear separability and the usefulness of history. This motivates model comparison but does not dictate our results. Do not claim the findings replicate the original authors' physical navigation tests.

The primary target is categorical action at the same sample time, `y[t]`, given distances `X[t]`. **This is not a future-action forecast.** Successful work answers the research questions accurately even if fewer features improve performance, all models struggle, or differences are small. Do not promise a performance threshold or a particular winner.

## 6. Frozen evaluation protocol (team design decisions)

### 6.1 Primary split: chronological, shared, boundary gap

The prior handoff suggested approximately 60/20/20. To avoid incompatible implementations, adopt the following exact default, based on zero-based row indices, `n=5456`, `b1=floor(0.6*n)=3273`, `b2=floor(0.8*n)=4364`. The 45-row gaps correspond to about five seconds at 9 Hz, a conservative heuristic rather than evidence that samples are independent. These are team choices, not instructor requirements.

| Partition | Python slice (end exclusive) | Rows |
|---|---|---:|
| Train | `[0:3228]` | 3,228 |
| Gap 1 | `[3228:3273]` | 45 |
| Validation | `[3273:4319]` | 1,046 |
| Gap 2 | `[4319:4364]` | 45 |
| Test | `[4364:5456]` | 1,092 |
| Total | | 5,456 |

Save an explicit split manifest with every `row_id` and partition, including gaps. No shuffling, no independently randomized split for each representation. Report actual class support in each partition and assert no overlap. A temporal split can reduce local leakage but cannot demonstrate independent routes or rooms; repeated circuits may contain similar patterns. The gap is not a guarantee against dependence.

**Protocol gate:** Confirm all classes occur in training before fitting. If validation or test has absent classes, show supports; preserve the predeclared fixed-label macro-F1 and explicitly note absent-class behavior. Balanced accuracy is averaged over classes present in the true labels. If the split cannot support meaningful training (e.g., missing training class), stop and agree on a documented blocked alternative before inspecting test performance; retain and describe the original split issue. Do not choose boundaries to improve test scores. If chronological ordering cannot be established, describe the actual ordering limitation and do not call it a verified time split.

### 6.2 Model set and small fixed tuning grid

All models use the same training and validation rows and input configurations. Fixed seed `42`. Use scikit-learn. The grid below is intentionally small; no long randomized or exhaustive searches.

| ID | Estimator | Hyperparameters / preprocessing |
|---|---|---|
| `dummy` | `DummyClassifier(strategy="most_frequent")` | Train only; independent of features; include same baseline for all representations |
| `logreg` | `Pipeline(StandardScaler(), LogisticRegression(...))` | `C` in `[0.1, 1.0, 10.0]`; `solver="lbfgs"`, `max_iter=2000`; L2 default; no explicit deprecated `multi_class` argument; unweighted |
| `rf` | `RandomForestClassifier` | `n_estimators=150`, `max_depth` in `[6, 12, None]`, `min_samples_leaf` in `[1, 5]`, `random_state=42`, `n_jobs` configurable; unweighted; remaining settings recorded |

Selection: maximize validation macro-F1 independently for each model/feature representation with identical candidate grids; on exact ties choose the simpler candidate (smaller `C`; shallower depth then larger `min_samples_leaf`). Store every candidate's parameters and validation score. If logistic regression fails to converge, document and fix solver/iterations using training and validation only. If runtime is constrained, before test evaluation freeze a reduced grid or fixed defaults (`C=1`, RF depth 12, leaf 5, 100 trees) for every representation and record the change. Do not introduce class weighting unless documented as a separate validation-only experiment.

For simplicity, retain the selected model fitted on training rows; no train+validation refit in the default protocol. This makes the exact same fitted model and preprocessing reproducible. Do not use validation data to fit preprocessing. Freeze feature definitions and parameters before running the test. Test once for the chosen configurations, then use predictions for post-hoc interpretation only. A bug fix must be documented and all affected runs regenerated; never tune based on test results.

### 6.3 Experiment grid

| Feature set ID | Inputs | Dummy | Logistic | RF |
|---|---:|---|---|---|
| `raw24` | 24 original channels | ✓ | ✓ | ✓ |
| `dir4` | 4 derived minima | ✓ | ✓ | ✓ |
| `dir2` | 2 derived minima | ✓ | ✓ | ✓ |

Nine evaluation records (six nontrivial models plus three identical baseline evaluations). Test rows and label order are identical. The dummy model's test predictions should be identical across representations; use that as a QA check. Do not compare feature sets using different splits, different tuning budgets, or training metrics.

### 6.4 Metrics and calculations

Primary metric: **macro-F1 across the fixed four labels**, `f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)`. It equally weights each action class. If a class has zero true support, state the fixed-label convention and do not imply its performance was measured. Report class support beside per-class statistics.

For each class `c`: precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2·precision·recall/(precision+recall). Use zero for undefined values in the machine-readable output and flag zero support. Macro-F1 = sum of the four class F1 scores / 4. Accuracy = number correct / number of test rows. Balanced accuracy = mean recall for classes with true support. Record raw confusion matrix counts and row-normalized recall matrix (rows true, columns predicted; absent rows marked N/A in plots).

For each model and reduced representation, report `delta_F1_pp = 100*(F1_reduced - F1_raw24)` (percentage points, not percent relative change). A positive value indicates improvement on this held-out sample; a negative value indicates loss. Feature-count reduction is `(24-k)/24*100`, i.e. 83.33% for four input features and 91.67% for two. These numbers describe input dimensions, not transducers removed, measured computational savings, or safety performance. If reporting “small difference,” state the actual difference; do not claim statistical equivalence or a minimum hardware requirement.

No independent-sample confidence intervals, hypothesis tests or significance claims without an appropriate dependence-aware method. If time permits, a blocked resampling sensitivity analysis can be informative, but it is not necessary for the MVP. No required performance cutoff. Treat results as descriptive for the recorded sequence.

## 7. Engineering analysis and optional experiments

### P0: main figures and conclusions

1. **Primary figure:** grouped bars of test macro-F1 for logistic regression and random forest across raw24, dir4 and dir2. Include the common majority baseline as a labeled horizontal reference. Y-axis 0–1 (or 0–100%, consistently); annotate values from `metrics.csv`.
2. **Error analysis:** row-normalized confusion matrices for the same chosen model across raw24 and dir2 (choose model by validation score or predeclare RF, not by whichever test looks better). Annotate with count/support; state which classes gain or lose recall. If slide space permits, show dir4 too; otherwise keep in appendix.
3. **EDA/context:** simple sensor-ring or directional-input schematic; optional training-only scatterplot or class counts. An explanatory diagram is not experimental evidence.
4. **Conclusion:** give the observed performance tradeoff, whether model family mattered, how individual actions changed, what cannot be established, and a concrete next step.

A random forest can represent nonlinear boundaries; that is a plausible reason for differences, not an experimentally demonstrated cause. Correlated sensors may be redundant; do not interpret model importance as physical causality. Four directional summaries can preserve obstacle minima while discarding other spatial information. A lower-dimensional representation may also be easier to model; do not assume performance must decrease monotonically with input dimension.

### P1: literal physical-channel subset study (recommended if core is finished)

The most meaningful optional extension is a simple, **predeclared raw-channel ablation**. This adds two representations without any new dataset or architecture. Use the UCI raw sensor angles and verify which sign corresponds to the left side from original documentation or by matching directional group minima. US1 is front, US13 back, and US7/US19 are lateral. Default `raw4_fixed = [US1, US7, US13, US19]`, `raw2_fixed = [US1, verified left lateral channel]`. If the left channel cannot be verified, either select a documented fixed front-plus-lateral pair without calling it left, or skip raw2. Record the chosen channels before test evaluation. The 4-channel set contains both lateral sides, irrespective of sign convention. Reuse the same model grid, split and metrics; if time is limited run RF only for both subsets, with the same validation-only grid as the core RF. Freeze whether the extension is included before opening its test results; do not iterate based on test outcomes.

This contrasts genuine single-channel measurements with directional minima. It still measures offline predictive ability under a subset of recorded channels, not whether physical sensor removal permits safe closed-loop navigation. Do not use directional minima as a surrogate for individual sensors. If included, show a five-category comparison: raw24, dir4, dir2, raw4_fixed, raw2_fixed, with clear labels distinguishing raw vs derived.

### P2: optional course-related follow-up (choose at most one)

- Train-only correlation visualization or permutation importance on validation data (correlated features limit interpretation).
- Depth-limited decision tree as a transparent nonlinear comparator.
- A time-aware sensitivity run using a second predeclared blocked validation scheme, explicitly separated from the frozen test; avoid randomly shuffling adjacent rows as primary evidence.
- Simple past-input feature extension: compare instantaneous directional features with causal lagged inputs at `t-1`, `t-3` or a fixed past window. Never use future samples or labels, and ensure lag windows do not cross split/gap boundaries; compare all candidates on the same valid rows. Only attempt if required results and talk are complete.

## 8. Repository implementation contract

Inspect the existing repository first. Do not replace existing conventions unnecessarily or create a second repo. The following is a proposed small structure, not a claim about what currently exists.

```text
<existing-repo>/
├── README.md                  # overview, setup, commands, dataset citation
├── docs/
│   └── PROJECT_PLAN.md        # this document; canonical project decisions
├── requirements.txt           # actual tested versions; or existing pyproject
├── .gitignore
├── data/
│   └── raw/                   # source files unchanged, provenance manifest
├── src/
│   ├── data.py                # loader, assertions, feature representations, split
│   ├── models.py              # estimators, tuning grids, metrics
│   ├── run_experiments.py     # single CLI entrypoint, train/val/test phases
│   └── plots.py               # figures from saved artifacts
├── notebooks/                 # optional EDA/interpretation, no duplicate logic
├── tests/                     # small tests for alignment, split and metrics
├── results/
│   ├── data_audit.json
│   ├── split_manifest.csv
│   ├── validation_metrics.csv
│   ├── selected_params.json
│   ├── metrics.csv
│   ├── predictions.csv
│   ├── class_metrics.csv
│   ├── confusion_matrices.csv
│   ├── run_manifest.json
│   └── figures/
└── presentation/              # final slide export, supporting figures/notes
```

Keep implementation lean: Python 3.10+ or existing compatible course environment, NumPy, pandas, scikit-learn, Matplotlib (optional seaborn/Jupyter). No GPU. Use repo-root-relative paths or explicit CLI arguments; do not hardcode a member's local paths. Pin or record the exact tested package versions after running. Respect the team's existing environment tooling (e.g., uv if already configured). Do not commit virtual environments or large redundant artifacts. The small UCI data can be tracked with proper attribution if team agrees, or use a documented acquisition script; never silently depend on inaccessible local data.

### Proposed run sequence

Actual command names may be adapted to the existing repository; update README to match executed commands. Implement validation and test stages separately to avoid accidentally tuning on held-out results.

```bash
# From repo root, using existing environment if already configured
python -m pip install -r requirements.txt
python -m src.run_experiments --stage audit
python -m src.run_experiments --stage validate
# Review/freeze selected parameters and feature definitions before opening test
python -m src.run_experiments --stage test
python -m src.plots
```

Prefer a single orchestrator with small reusable functions. If a notebook is chosen instead, clear outputs and run top-to-bottom from a fresh kernel, and retain an equivalent reproducible procedure. Neither a complicated package structure nor full CI is needed.

### Stable artifact schemas

| Artifact | Required fields / contents |
|---|---|
| `data_audit.json` | paths, source links, hashes, shapes, separator, feature names, label checks, finite checks, class counts by partition, discrepancy log |
| `split_manifest.csv` | `row_id,partition`; every original row exactly once |
| `validation_metrics.csv` | `feature_set,model,candidate_id,params_json,macro_f1,accuracy,balanced_accuracy,n_train,n_val,seed` |
| `selected_params.json` | per feature-set/model frozen choices and selection criterion, feature definitions, split hash, seed |
| `metrics.csv` | `split,feature_set,n_features,model,macro_f1,accuracy,balanced_accuracy,n_samples,seed,params_json`; test rows required; scores stored as 0–1 |
| `predictions.csv` | `split,row_id,feature_set,model,y_true,y_pred`; one row per prediction; exactly 1,092 test rows per successful configuration under default split |
| `class_metrics.csv` | `split,feature_set,model,action,precision,recall,f1,support` |
| `confusion_matrices.csv` | `split,feature_set,model,true_action,pred_action,count,row_fraction`; absent-row fractions null/N/A |
| `run_manifest.json` | date, git commit if available, Python/library versions, random seed, split/data hashes, config, runtime and documented deviations |

Use the same label order in all tables, figures and metrics. Do not hand-edit numeric outputs; regenerate them. If an experiment failed, record failure separately instead of inventing a result or filling a score with zero. Any result shown in slides must be traceable to saved metrics/predictions.

### Lightweight verification tests

- Loader verifies expected shapes, labels, alignment, two directional columns, finite values and no header loss.
- Split manifest has every row exactly once; chronological order and gaps respected; no partition overlap; same test indices across every configuration.
- Scaling pipeline fit on train only; selected hyperparameters depend only on validation. No target feature, future row, or row ID included as predictor.
- For each configuration, confusion counts sum to test size; metrics independently recomputed from saved predictions agree; baseline predictions identical across representations.
- All required model configurations complete; no warning or missing class hidden. Figure data match metrics and slide claims.
- Run on a second team member's environment or fresh clean environment if possible. At minimum rerun the documented command and check outputs exist and are consistent.

## 9. Team coordination and execution order

Assign owners immediately. The integration lead is one of the three members; names are not yet supplied. Keep one shared split and one shared source of experiment results. Avoid three separate notebooks implementing their own loaders or random splits.

| Owner | Workstream | Exact handoff |
|---|---|---|
| A — Data & QA | Acquire and verify files; schema, common split, EDA; review validation leakage | `src/data.py`, raw files or acquisition instructions, `data_audit.json`, `split_manifest.csv`, one EDA figure |
| B — Modeling & integration | Baseline, logistic, RF; tune on validation; freeze; run test; save artifacts; maintain reproducible entrypoint | `src/models.py`, `src/run_experiments.py`, selected parameters and all metrics/predictions, README run instructions |
| C — Engineering interpretation & presentation | Review UCI descriptions; draft visuals and narrative now; generate final plots from B's artifacts; slides and peer-grading check | `src/plots.py` or equivalent, core figures, slide PDF, Q&A notes, schedule/peer-grading confirmation |

A must publish schema and split before B runs models; B can scaffold estimators concurrently. C can draft slides 1–2 and limitations without numerical results, plus plot templates consuming the artifact schema. All members review final claims and practice Q&A. Use small branches/commits, no edits to the same files without coordination. One person integrates and regenerates the final outputs. If someone already has code, reconcile it to this protocol rather than rewriting unnecessarily.

### Suggested work budget and accelerated milestones

It is now Dec 6, not the earlier 1.5-week planning window. The following is a proposed critical path, not a promise of completion time. Work in parallel and avoid optional experiments until all P0 items are secured.

| Window (relative to kickoff) | Goal | Exit gate |
|---|---|---|
| First 30–45 min | Check assigned presentation and peer grading; inspect repo; assign owners; download data | Shared plan committed, source files available, confirmed or explicitly unresolved logistics |
| Next 1–2 hours | A completes data audit/split; B scaffolds models; C drafts slides | Loader and split tested, class supports recorded, draft talk structure |
| Next 1–2 hours | Run validation grid and freeze choices; run test; produce metrics | Complete P0 experiment outputs and validation trace |
| Next 1–2 hours | Generate and review figures; quantify tradeoffs; prepare presentation | Main plot, error plot, actual conclusions and limitations |
| By evening Dec 6 / early Dec 7 | Integrate, reproduce, export PDF, rehearse twice | Five-minute talk ready even if presentation is Dec 7 |
| Before actual assigned slot | Submit or send required materials; confirm equipment; grade assigned teams | Course logistics complete |

If time is extremely limited: retain dummy, logistic, and RF with fixed parameters on all three inputs; skip tuning beyond minimal validation, all P1/P2 work, and elaborate EDA. If a split or data failure occurs, prioritize correcting it over adding models. If results are weak, explain them; do not change test boundaries or hide results. If slide deck time is tight, use four slides instead of five. No live demo required by the supplied instructions.

## 10. Five-minute presentation and Q&A

Use five slides, with exact planned total of 300 seconds; rehearse to about 4:40–4:50 for buffer. Show at most two main results graphics. Keep supporting tables and detailed hyperparameters in backup slides, if desired. The title can be engaging but the subtitle and first slide must make the distinction between features and sensors.

| Slide | Time | Content / visual |
|---|---:|---|
| 1 — Engineering question | 40 s | Robot wall-following, why sensing detail matters, what action prediction means, primary question |
| 2 — Data & experiment | 60 s | 5,456 observations, 24 raw vs 4/2 derived minima, four actions, chronological split, dummy/logistic/RF; simple diagram |
| 3 — Main results | 90 s | Actual held-out macro-F1 grouped bars, baseline, key numerical differences in percentage points; model comparison |
| 4 — Error analysis | 60 s | Confusion matrices or class recall change; interpret one specific observed error; raw subset result only if completed and central |
| 5 — Conclusion | 50 s | Answer RQ1–3, quantify tradeoff, state offline/derived-feature limits, propose future raw-sensor and physical validation; credit dataset |
| Total | 300 s | 5 minutes |

Team can have one speaker or split speaking time; confirm preference together. If three speakers, practice transitions; do not spend the Q&A window finishing the presentation. Export PDF, verify no clipping, tiny text or missing plots, store local copy, and share a working link if using professor's laptop.

### Anticipated Q&A

- **Are the 2/4 features really 2/4 sensors?** No. They are directional minima computed from original readings. A raw-subset study, if completed, is separately labeled.
- **Does this show fewer sensors are safe?** No. Offline classification is not a closed-loop robot test. Need trials with physical layouts, obstacle coverage, trajectories and safety/collision outcomes.
- **Why a chronological split?** Measurements are sequential and adjacent rows can be similar. A common holdout with a gap reduces direct leakage but same-room circuits limit external generalization.
- **Why macro-F1?** Treats each of four classes equally, with accuracy and class support for context.
- **Why not deep learning?** The project goal is model and information comparison; simple linear and nonlinear approaches align with the announcement and allow faster interpretation.
- **How did you avoid overfitting?** Train-only fitting, small validation grid, frozen test, identical indices, saved metrics. No selection from the test.
- **Why might a smaller representation outperform raw24?** Redundancy/noise and simplification are possible explanations; our measured comparison does not establish causation.
- **What is the minimum number of sensors?** Cannot establish a universal number from these data. State the best observed tradeoff under our tested representations, not an untested minimum.
- **What is the relation to reinforcement learning?** Recorded-action supervised classification; no reward, state transition model, learned policy optimization or deployment claim.

## 11. Definition of done and final verification

Before presenting, check every P0 item:

- [ ] Team assignment, actual presentation slot and two peer-grading assignments verified; check CourseWorks for separate submission rules.
- [ ] Original dataset attributed; raw file hashes and schema validated; no fabricated rows.
- [ ] Common split manifest, class supports and gap recorded; all models use same rows; no test leakage.
- [ ] Baseline/logistic/RF across raw24/dir4/dir2 run successfully or any failure explicitly disclosed.
- [ ] Validation choices frozen and stored; test predictions and metrics saved; metrics independently checked.
- [ ] Main figure and error-analysis figure regenerated from saved artifacts; labels and units accurate.
- [ ] Research questions answered using actual numerical outputs; hypotheses not reported as facts.
- [ ] Physical sensor vs derived input distinction explicit; no safety or generalization overclaims.
- [ ] README setup/run instructions match working repo; team members know how to reproduce results.
- [ ] Presentation PDF/Slides link accessible, readable, local backup ready; two-minute Q&A prepared.
- [ ] Five-minute presentation rehearsed; source credits visible.

**Stop condition:** Once P0 is complete, do not jeopardize it for P1/P2. Prefer a complete modest analysis and clear talk over a half-built complex study.

## 12. Instructions for subsequent development chats

1. Read `docs/PROJECT_PLAN.md` (this document) and existing README, code, data and git status. Identify what is complete and what is missing before writing code.
2. Preserve existing working files and conventions. Focus only on assigned workstream; reuse shared schema and split utilities. Do not create independent splits or unrelated projects.
3. Start with data audit and actual file contents, then implement train/validation pipeline, then freeze and evaluate. Do not access test metrics until choices are frozen.
4. Execute and validate the code locally when possible. Report exact commands, generated artifacts, tests, errors and unresolved blockers. No invented accuracy, figures or claims.
5. Record any justified changes to defaults in this document's decision log; notify other teammates. Do not silently change split, primary metric, class order, or feature definitions.
6. Use the results artifacts as the sole numerical source for the presentation. Explain what the models predict and what they do not demonstrate.

### Decision log (append new entries)

| Date | Decision | Reason / owner |
|---|---|---|
| Nov 22–23 | Selected UCI wall-following topic | Real engineering data, manageable comparative study |
| Nov 23 | Reframed 24/4/2 as raw vs derived features, not hardware counts | UCI dataset description |
| Dec 6 | Simple baseline/logistic/RF core; raw subset P1; no deep learning or simulation | Course announcement and near deadline |
| Dec 6 | Shared exact chronological split with 45-row gaps, fixed macro-F1 and small validation grids | Reproducibility and leakage mitigation; proposed team default, not instructor mandate |
| Dec 6 | Prepare by Dec 7 pending assigned slot; include peer grading check | Latest reminder says tomorrow; official site lists Dec 8/10; sheet access denied |
| Dec 6 | One canonical repo workflow and saved predictions/results | Consistent collaboration and auditable presentation |

## 13. References and verification status

- **[S1]** Official MECE 4520 Fall 2026 course site, <https://changyaochen.github.io/MECE4520/> (rechecked Dec 6, 2026: final project 40%, five-minute presentation, Dec 8/10 dates).
- **[S2]** Official course repository, <https://github.com/changyaochen/MECE4520> (reviewed for earlier handoff; website is current schedule authority).
- **[S3]** Peer-grading assignment spreadsheet, <https://docs.google.com/spreadsheets/d/10qAtZCrUtlNsoafbYhxgVh24hsQXgmtTk_z_hRseC7M/edit?usp=sharing> (provided in [A2]; attempted read Dec 6 returned permission denied, assignments not verified).
- **[L]** `data_science_lectures.zip`, supplied lecture archive; slide references summarized in §§2–3 and the previous handoff. Lecture 13 and later PDFs are missing from supplied archive. Prior handoff: `MECE4520_Final_Project_Handoff_Robot_Sensor_Reduction.md`, Nov 23, 2026.
- **[A1]** Vlad's Thanksgiving project-scope clarification supplied by the user in this chat and the previous conversation. Broad scope, class models, coherent story, simpler methods, five-minute talk and two-minute Q&A.
- **[A2]** Changyao's presentation reminder supplied by the user Dec 6. Five minutes plus two minutes Q&A, USB-C/HDMI or emailed PDF/Slides link, two peer-grading assignments. Original send date not confirmed; quoted message says tomorrow.
- **[D1]** Freire, A., Veloso, M., & Barreto, G. (2009). *Wall-Following Robot Navigation Data* [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data>, <https://doi.org/10.24432/C57C8W>. CC BY 4.0. Rechecked Dec 6: dataset size, rate, three aligned representations, labels and sensor angles.

**Verification limits:** This document is a development plan, not completed analysis. No dataset files have been loaded or models run for this revision; actual file delimiters, class counts by split, and all performance values must be checked in the repository. The existing repo has not been inspected or modified. The exact presentation slot, peer assignments and any additional submission requirements remain unverified. Team roles, schedule, gap, grid, seeds, artifact schemas and optional experiments are recommended implementation decisions; the course does not prescribe them. Instructor communications take precedence.
