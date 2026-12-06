# Phase 2 — Exploratory Data Analysis (EDA)

**Project:** MECE4520 — How Many Sensors Does a Robot Actually Need?  
**Depends on:** `docs/PROJECT_PLAN.md` and a successful Phase 1 audit.  
**Status:** Implementation verified with 14 offline regression tests and a separate full-size synthetic CLI run. The original UCI data were successfully acquired and audited on Andres's G14, but are not available in the implementation environment. Run the acceptance commands below on the team laptop before drawing research conclusions.

## 1. Purpose and scope

Use the training portion of the UCI wall-following robot data to understand what the input measurements contain and why the three representations might differ in action predictability. Answer these exploratory questions:

- Are the recorded navigation classes balanced? Does label support vary across the chronological partitions?
- How do raw ultrasonic and derived directional measurements vary? Are any channels constant or strongly correlated?
- Are front/left measurements associated with particular recorded actions?
- How do the distances and labels evolve over a short continuous training segment?
- Does reducing the input representation cause more exact input repetitions, including identical inputs associated with different recorded actions?

This stage does not train or tune any classifier. It does not perform feature selection, alter the split, remove duplicates, scale inputs, infer lap boundaries, or analyze held-out input patterns. PCA, further temporal analysis and physical sensor subsets are deferred; complete the core model comparison first. This is consistent with the short presentation and the instructor's preference for simple, interpretable methods.

**Important distinction:** `raw24` contains 24 raw sensor channels. `dir4` and `dir2` are directional summaries derived from the original sensors, not data from a robot with four or two physically installed sensors. See the original dataset documentation: <https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data> and DOI <https://doi.org/10.24432/C57C8W>. Attribute Freire, Veloso & Barreto (2009), CC BY 4.0. Units are intentionally not asserted in plots unless independently established.

## 2. Install files (from repository root)

| File | Operation | Responsibility |
| --- | --- | --- |
| `config/eda.yaml` | Add | Plot resolution, predetermined training trace window, and scatter/trace features |
| `src/eda.py` | Add | Numerical EDA tables, figures and artifact manifest |
| `src/data.py` | Replace with supplied superset | Preserve Phase 1 functions; add `load_verified_datasets()` for EDA and future models |
| `src/run_experiments.py` | Replace | Preserve `audit` stage and add `eda` stage |
| `tests/test_eda.py` | Add | Synthetic regression tests |
| `docs/PHASE2_EDA.md` | Add | This development handoff |

Retain the existing `config/project.yaml`, `src/download_data.py`, `tests/test_data.py`, `requirements.txt`, `.gitignore`, and Phase 1 outputs. If teammates edited either replacement file, merge the new changes rather than overwriting their work. No new top-level directories, dependencies, or changes to global Python are required. All generated artifacts belong under `results/eda/`. The optional CLI argument `--eda-config` accepts an alternative YAML path; the default is `config/eda.yaml` relative to the repository root.

## 3. Environment and execution

Use the isolated shell that passed Phase 1 on the G14. If already inside that shell with `.venv` active, skip the first two commands. From the repo root, in a normal shell:

```bash
env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" PATH="/usr/bin:/bin" /bin/bash --noprofile --norc
source .venv/bin/activate
```

Inside the isolated shell:

```bash
python -m pip check
python -m unittest discover -s tests -v
python -m src.run_experiments --stage eda
```

Expected: `No broken requirements found.`, 14 tests passing, and `EDA PASSED: 3228 training rows; 7 tables; 8 figures`. The numerical ambiguity summary will depend on the actual dataset; do not copy synthetic fixture values into the presentation. The code uses Matplotlib's noninteractive Agg backend, so no `DISPLAY` or GUI is needed. Do not install dependencies globally; if a new teammate needs the existing requirements, use `python -m pip --require-virtualenv install -r requirements.txt` in their own virtual environment.

There is no need to redownload data or regenerate the split if Phase 1 passed. The EDA stage requires `results/data_audit.json`, `results/split_manifest.csv`, and the original three files under `sources/raw/`. It fails if the audit, saved split, source bytes, schemas, labels, sampling rate, or current split settings differ from the verified Phase 1 record. It checks that the canonical manifest also exactly matches the frozen chronological split. Investigate any mismatch before running the audit again; do not casually re-audit changed files or change boundaries. If the pipeline exits nonzero, do not use stale outputs from previous runs.

## 4. Frozen analysis protocol

| Partition | Zero-based slice | Rows | EDA use |
| --- | --- | ---: | --- |
| Train | `[0:3228]` | 3228 | All detailed feature statistics, correlations, plots and ambiguity |
| Gap 1 | `[3228:3273]` | 45 | Label support metadata only |
| Validation | `[3273:4319]` | 1046 | Label support metadata only |
| Gap 2 | `[4319:4364]` | 45 | Label support metadata only |
| Test | `[4364:5456]` | 1092 | Label support metadata only |

The 45-row gaps correspond to nominally 5 seconds at the source's documented 9 Hz; they do not establish independence. Full original files are loaded for integrity validation only. `run_eda()` selects training row IDs from the verified manifest and passes only training DataFrames to `build_tables()` and `save_figures()`. Held-out label counts come from the existing audit and must not influence feature selection, tuning, or split changes. The chronological split is not an independent-room or independent-lap experiment.

## 5. Output contract

```text
results/eda/
├── eda_manifest.json
├── tables/
│   ├── class_support.csv
│   ├── feature_statistics.csv
│   ├── feature_by_action.csv
│   ├── correlation_raw24.csv
│   ├── correlation_dir4.csv
│   ├── correlation_dir2.csv
│   └── input_ambiguity.csv
└── figures/
    ├── class_distribution.png
    ├── feature_distributions_raw24.png
    ├── feature_distributions_dir4.png
    ├── feature_distributions_dir2.png
    ├── sensor_correlation.png
    ├── directional_scatter.png
    ├── sensor_trace.png
    └── input_ambiguity.png
```

The manifest records the training count, source hashes, split hash, plot settings, EDA config hash, package versions and SHA-256 for the 15 generated artifacts. The stage generates files in a temporary directory before publication; the new manifest is written last. Older files can remain after a failed run, so successful exit status plus matching manifest and inputs are required. The source data and Phase 1 audit artifacts are read-only in this stage. Figures are PNG, 160 DPI by default. CSVs preserve full numerical precision as serialized by pandas, rather than rounding before calculations.

| Table | Columns / meaning |
| --- | --- |
| `class_support.csv` | partition, action, count, partition_rows, fraction; zero classes explicit; includes gaps |
| `feature_statistics.csv` | representation, feature, count, mean, std (sample SD), min, 25%, 50%, 75%, max; training only |
| `feature_by_action.csv` | representation, action, feature, count, mean, std, median, min, max; training only |
| `correlation_*.csv` | feature row label followed by one column per input feature; Pearson r; undefined values left blank in CSV |
| `input_ambiguity.csv` | one row per representation; see definitions below |

Figure interpretation:

- `class_distribution.png`: compare proportions for train, validation and test, not model performance. The full table also lists gap counts. Missing or rare classes should be documented for later metric interpretation, never fixed by moving the boundaries.
- `feature_distributions_*.png`: training box plots of each feature. Whiskers and points follow Matplotlib's default boxplot conventions (1.5 IQR). Points outside the whiskers are not evidence of sensor failure and should not be automatically removed.
- `sensor_correlation.png`: signed Pearson correlation between raw training channels; color scale fixed to [-1, 1]. Undefined correlations are blank. Correlation does not establish redundancy for predicting labels or causation; low Pearson correlation also does not imply independence.
- `directional_scatter.png`: training front/left directional feature plane colored by recorded action. Overlap motivates model comparisons but does not establish a particular classifier's score or nonlinear separability conclusively.
- `sensor_trace.png`: first 180 training samples by default, nominal time `row_id / sample_rate_hz`. The lower panel shows recorded categorical actions; the step lines are display conventions, not continuous trajectories. The window is fixed in YAML, not selected from test results.
- `input_ambiguity.png`: proportion of training observations belonging to exact-input groups with more than one distinct action. This is not the percentage of inevitable prediction errors.

### Input ambiguity definitions

For each representation, group training rows by **exact equality of the parsed input vector**, excluding the `action` and `row_id`. Do not round or bin input features. Let `n_g` be the number of observations sharing input vector `g`; let `n_gc` be the number assigned action `c`; let `N` be the training row count.

| Output column | Definition |
| --- | --- |
| `representation`, `feature_count`, `rows` | Input identifier, feature dimension, N |
| `unique_input_vectors` | Number of distinct input vectors G |
| `duplicate_input_rows` | N - G; repeated vectors after the first occurrence |
| `duplicate_full_rows` | Number of repeated (input vector, action) rows after first occurrence |
| `conflicting_input_vectors` | Count of groups containing more than one action |
| `rows_in_conflicting_groups` | Sum of n_g for conflicting groups; includes all rows in those groups |
| `conflicting_row_fraction` | rows_in_conflicting_groups / N |
| `minimum_in_sample_lookup_errors` | Sum over groups of (n_g - max_c n_gc) |
| `in_sample_lookup_accuracy_ceiling` | 1 - minimum_in_sample_lookup_errors / N |

The last statistic is the best possible agreement with **these same finite training rows** for an unrestricted deterministic lookup using only these exact inputs. It is not a held-out accuracy estimate, a generalization guarantee, a bound on future performance, or a bound on macro-F1. Unique vectors can be memorized, so 100% for raw24 would not establish that the real navigation problem is perfectly predictable. Conflicts can arise from unobserved context, history, quantization or other factors; we cannot attribute them to a particular mechanism using this dataset alone. A zero-conflict result does not establish no information loss. Do not delete repeated rows; all are part of the sequence and the original aligned experimental sample.

## 6. Verification and regression tests

Run the complete suite. Seven Phase 1 tests remain unchanged; seven new tests check exact ambiguity arithmetic, stale split hash rejection, stale source hash rejection, changed split settings, training trace bounds, full exports and holdout isolation, and undefined constant-feature correlations. The holdout isolation test changes all non-training input values while preserving the labels and split, re-audits synthetic data, and asserts all EDA artifacts remain byte-identical. Source hashes change as expected. All test fixtures are temporary, artificial and excluded from research outputs.

The assistant tested the complete suite with Python 3.13 and the direct dependency versions pinned in Phase 1. A separate 5,456-row synthetic run also passed the exact project split and CLI. These checks verify code behavior, not real dataset statistics or reproducibility across operating systems. The G14's already verified Python 3.12.3 environment remains the target.

Inspect actual outputs:

```bash
ls -lh results/eda/figures results/eda/tables
cat results/eda/tables/input_ambiguity.csv
cat results/eda/tables/class_support.csv
head -n 6 results/eda/tables/feature_statistics.csv
python - <<'PY'
import json
from pathlib import Path
from src.data import file_sha256
root = Path('results/eda')
report = json.loads((root / 'eda_manifest.json').read_text())
audit = json.loads(Path('results/data_audit.json').read_text())
assert report['status'] == 'passed'
assert report['analysis_partition'] == 'train'
assert report['training_rows'] == 3228
assert report['split_sha256'] == audit['split_sha256']
assert report['source_sha256'] == {k: v['sha256'] for k, v in audit['representations'].items()}
assert report['eda_config_sha256'] == file_sha256(Path('config/eda.yaml'))
assert len(report['artifacts']) == 15
for name, digest in report['artifacts'].items():
    assert file_sha256(root / name) == digest, name
print('EDA manifest and all 15 artifact hashes verified')
PY
```

## 7. Acceptance and next steps

- [ ] All 14 tests pass in the isolated environment.
- [ ] EDA command succeeds on actual UCI data with 3,228 training rows.
- [ ] All 7 CSV tables, 8 PNG figures and manifest exist, with hashes matching.
- [ ] Training class support and statistics checked for unexpected ranges/constant inputs; any issue documented without silently removing data.
- [ ] Ambiguity table reviewed with the definitions above; no claims about physical sensor removal or test performance.
- [ ] Review figures; select at most one or two useful EDA visuals for the five-minute presentation. The final model comparison should receive most of the presentation time.
- [ ] Commit the implementation and real generated outputs (do not commit fixtures or virtual environment).

```bash
git status --short
git add config/eda.yaml src/data.py src/eda.py src/run_experiments.py tests/test_eda.py docs/PHASE2_EDA.md
git add results/eda/
git commit -m "Implement training-only exploratory sensor analysis"
```

Phase 3 (shared partitioning) was implemented and verified during Phase 1; no new split stage is required. Phase 4 will fit dummy majority, logistic regression (scaling within the training pipeline), and random forest models on all three representations. Future scripts should import `load_verified_datasets(config)` rather than independently splitting or trusting stale files. The function returns `(frames, manifest, audit)` and preserves the existing `load_datasets(config)` interface. Use manifest IDs to select each split and configured feature lists to exclude labels/row IDs. Follow the frozen protocol in `PROJECT_PLAN.md` for validation/tuning and final held-out evaluation. Do not use the EDA test-support table to tune any model.

Share `results/eda/tables/class_support.csv`, `input_ambiguity.csv`, and the relevant real figures with the team after successful execution, along with the EDA manifest. The next development chat should review those outputs, record only supported findings, and proceed promptly to the core model experiments rather than adding optional EDA.
