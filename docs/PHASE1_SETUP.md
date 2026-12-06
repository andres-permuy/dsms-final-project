# Phase 1 — Environment, source acquisition and validation

**Project:** MECE4520 — How Many Sensors Does a Robot Actually Need?

**Status:** Implementation supplied; seven offline tests pass in Python 3.13.5. Original UCI files could not be downloaded in the assistant environment (DNS/network restriction). The real-data acceptance gate below must be run on a team laptop. No model training or actual dataset statistics have been produced yet.

## 1. Scope and ownership

This increment implements the data-acquisition and integrity portions of Phase 1 in `PROJECT_PLAN.md` and moves the shared chronological split forward from the later split phase to avoid duplicated team work. EDA, model fitting, tuning, test predictions and figures remain later work. `sources/raw/` replaces the plan's proposed `data/raw/` to match the team's preferred folder names. Keep the existing README, LICENSE and PROJECT_PLAN.md. This file supplements those documents rather than overwriting them.

| File | Owner / purpose |
| --- | --- |
| `requirements.txt` | Environment: direct Python dependencies for data, modeling and plots |
| `.gitignore` | Environment caches, downloadable raw data and large future model artifacts |
| `config/project.yaml` | Canonical data schema, UCI attribution, paths, frozen split and seed |
| `src/data.py` | Reusable config, hashing, dataset parser, alignment and split utilities |
| `src/download_data.py` | Source retrieval from official ZIP, non-overwriting extraction and provenance |
| `src/run_experiments.py` | Audit entrypoint; later validation/test stages will be added here |
| `tests/test_data.py` | Offline synthetic regression checks, using temporary files only |
| `docs/PHASE1_SETUP.md` | Setup, execution and acceptance procedure |

`tests/` is the one additional top-level folder recommended to keep tests out of production modules. `src/` is a Python namespace package and does not require an empty `__init__.py`. Run the module commands from the repository root; do not invoke them as `python src/...py`. The configuration resolves paths relative to the repository rather than anyone's personal home directory.

## 2. Install and verify the environment (all members)

From the G14:

```bash
cd "$HOME/Desktop/Columbia Stuff/Data Science for Mechanical Systems/dsms-final-project"
mkdir -p src config sources results tests docs
python3 --version
```

Use Python 3.11 or 3.12 (3.13 also worked in the verification environment). The requirements are pinned to the direct package versions available in that environment; the installation itself and Python 3.11/3.12 have not been tested there. If using an existing Python 3.11.10 managed by pyenv, use that executable rather than replacing system Python. Do not mix globally installed packages and the project environment. If `venv` is missing on Ubuntu and using the distro interpreter, install its matching `python3-venv` package (`sudo apt install python3-venv`); this is conditional, not a mandatory installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
python -m pip check
python -c 'import numpy, pandas, yaml, sklearn, matplotlib; print("Imports OK")'
```

An alternative for a team member who already uses `uv`:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python -c 'import numpy, pandas, yaml, sklearn, matplotlib; print("Imports OK")'
```

Use one environment approach, not both. No ROS, Docker, GPU, external database, Jupyter, system service, `ucimlrepo` package or shell installation script is required. Python's standard library handles the download, archive, SHA-256, JSON, CLI and tests. `requirements.txt` is sufficient for this small non-distributed project; a `pyproject.toml` could be introduced if the repo becomes an installable package. The pinned requirements are not a complete transitive lockfile; use `python -m pip freeze` if an exact environment snapshot is needed. Future run manifests should record actual library versions.

## 3. Run offline tests first

```bash
python -m unittest discover -s tests -v
```

Expected: seven tests pass. Fixtures are synthetic, created and destroyed in temporary directories. They do not populate `sources/raw/` or `results/` and must not be used as research data. The tests cover full-sized synthetic files and the exact split, wrong labels, inconsistent directional features, nonfinite/invalid values, malformed rows, whitespace separators, missing training classes and ZIP acquisition/provenance integrity. The ZIP test uses a local `file://` URL rather than the real network.

## 4. Download the actual dataset

```bash
python -m src.download_data
ls -lh sources/raw
```

The script downloads the official UCI archive only if required files are missing. It never overwrites existing originals, verifies any existing files against the archive if filling missing files, extracts only the expected data members by name, and writes `download_manifest.json` with retrieval time, citation and SHA-256 hashes. Subsequent calls with all files present are offline no-ops.

If network access, certificate validation or ZIP layout prevents the download, open the [official UCI dataset page](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) in a browser and select Download. Extract the three original `.data` files directly into `sources/raw/`, unchanged. Do not convert them to Excel or CSV, reorder, deduplicate, round, or add headers. The audit can operate on manually acquired files without a download manifest; it will explicitly mark their retrieval date and origin as not independently verified. Do not create a fictitious manifest. If needed, keep a note with the actual source URL and retrieval date. If a prior manifest exists and a hash differs, investigate before replacing any files.

Expected original names:

```text
sources/raw/sensor_readings_24.data
sources/raw/sensor_readings_4.data
sources/raw/sensor_readings_2.data
```

Dataset citation: Freire, A., Veloso, M., & Barreto, G. (2009). *Wall-Following Robot Navigation Data* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57C8W. License: CC BY 4.0. See https://creativecommons.org/licenses/by/4.0/.

## 5. Run the real-data audit

```bash
python -m src.run_experiments --stage audit
```

The loader detects comma vs whitespace-separated records, validates every field, keeps all 5,456 observations in original order, and preserves legitimate duplicates. It checks 24, 4 and 2 numeric feature columns plus the action label, finite features, all four known labels, identical labels row-by-row, and matching front/left directional values between the four- and two-feature files within an absolute tolerance of `1e-8`. The UCI documentation establishes that the representations describe the same time steps; raw24 label alignment alone cannot independently verify physical acquisition order within repeated labels. No independent timestamps or lap IDs are asserted. The reduced representations are derived features, not fewer installed sensors.

The audit produces:

```text
results/data_audit.json
results/split_manifest.csv
```

The JSON includes file hashes, schema, detected separator, class counts, min/max per feature, number of duplicate rows, provenance, alignment checks, split settings, per-partition class supports, runtime Python/library versions, and split SHA-256. It reports warnings for absent holdout classes but fails if a training class is absent. The manifest uses `row_id,partition` with one row for every original observation.

Expected split (not an observed real-data result; derived from the frozen plan):

| Partition | Zero-based end-exclusive bounds | Rows |
| --- | --- | ---: |
| train | [0:3228] | 3228 |
| gap1 | [3228:3273] | 45 |
| validation | [3273:4319] | 1046 |
| gap2 | [4319:4364] | 45 |
| test | [4364:5456] | 1092 |

The chronological fractions are 0.60 and 0.80 and the gap is 45 rows (approximately five seconds at UCI's stated 9 Hz sampling rate). The split intentionally precedes modeling. Do not adjust its boundaries to improve held-out metrics. If a required check fails, stop and inspect; existing results from a previous successful audit may still exist and are stale until the current command succeeds. Do not report unverified real class counts. Only use class supports from the held-out partitions for integrity/reporting; model-directed EDA uses training data only.

Check the output manually:

```bash
head -n 6 results/split_manifest.csv
wc -l results/split_manifest.csv   # expected 5457 including header
python - <<'PY'
import json
from pathlib import Path
from src.data import file_sha256
report = json.loads(Path('results/data_audit.json').read_text())
assert report['status'] == 'passed'
assert report['split_sha256'] == file_sha256(Path('results/split_manifest.csv'))
for partition, info in report['partitions'].items():
    print(partition, info['rows'], info['class_counts'])
print('Warnings:', report['warnings'])
PY
```

## 6. Acceptance criteria and handoff

- [ ] Dependencies install and imports succeed on the team machine.
- [ ] Seven offline tests pass.
- [ ] Three original UCI files exist and real-data audit exits successfully.
- [ ] Audit confirms expected shapes, matching labels and shared directional features, and finite measurements.
- [ ] Manifest includes all 5,456 rows and the exact predetermined partition sizes; all training classes present.
- [ ] No unexplained discrepancy or stale source hash. If validation/test has a missing class, record the limitation; do not silently change boundaries.
- [ ] Review audit JSON and share the audit and split with the team.

Once these gates pass, the next work is **training-only exploratory data analysis** using the already shared split, followed by estimator development. The model implementation should import `load_config`, `load_datasets` and `build_split` from `src.data` rather than implementing separate loaders or independent splits. Use the saved manifest as the canonical record and verify its hash and data provenance before modeling. `load_datasets` returns a dictionary keyed `raw24`, `dir4`, `dir2`, each a pandas dataframe with `row_id` as index and `action` as the last column; select predictors using the feature list from YAML rather than accidentally passing `row_id` or `action` into a classifier. Exclude both gap partitions from every fit/evaluation. Later configuration changes should add estimator options under `config/` without hardcoding experimental settings in Python.

## 7. Repository integration

Review and commit the provided files and verified audit outputs; raw data is ignored by design and teammates acquire it using the script. Audit outputs are small and deliberately trackable. The `.gitignore` does not blanket-ignore the `results/` directory. If one already exists, merge the supplied rules rather than overwrite it. Empty directories are not tracked by Git, and the scripts create the raw/results directories when needed.

```bash
git status --short
git add .gitignore requirements.txt config/project.yaml src/data.py \
    src/download_data.py src/run_experiments.py tests/test_data.py docs/PHASE1_SETUP.md
# Only after the real-data audit has passed:
git add results/data_audit.json results/split_manifest.csv
git commit -m "Implement dataset acquisition and validation pipeline"
```

Suggested additions to the decision log in `docs/PROJECT_PLAN.md`: source data lives in `sources/raw/`; use requirements.txt and YAML; common split is generated in Phase 1 instead of Phase 3; add offline unittest checks; commit small audit/split outputs while original data is fetched reproducibly. Record actual local verification and any deviations from the frozen split. Link this setup guide from the existing README instead of overwriting that file.
