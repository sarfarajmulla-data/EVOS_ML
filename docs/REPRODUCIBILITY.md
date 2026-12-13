# Reproducibility

PowerShell, from the repository root (Python 3.11 or newer):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

Stations (needs git, no key):

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/openchargemap/ocm-export.git data/raw/open_charge_map/ocm-export
git -C data/raw/open_charge_map/ocm-export sparse-checkout set data/IN
.\.venv\Scripts\python scripts/sync_stations.py
```

The export changes over time. This build used revision
`8e3bedca48ca94807d96b2f5e7ee02cffe63ae54`. With a key in `.env`
(`OPEN_CHARGE_MAP_API_KEY`), use `--source api` instead.

Train and evaluate (downloads MP-EVData, about 25 MB; takes about 10 minutes; use a new directory so the
saved model is not overwritten):

```powershell
.\.venv\Scripts\python scripts/train_final.py --output-dir artifacts/audit_runs/repeat
```

Predict, serve, test:

```powershell
.\.venv\Scripts\python scripts/predict.py --station mpev:A3 --last-observed 2024-12-15T12:00
.\.venv\Scripts\python scripts/start_api.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
```

The saved model in `artifacts/final/` was built with scikit-learn 1.10.0 and
loads only with that release line, which needs **Python 3.12 or newer**. On
Python 3.11 the code and tests work, but train your own model file first.

The seed is 42. A second full run matched every metric to within floating-point
rounding (relative difference about 5e-15). The artifact hash differs each time
because the bundle stores its training time. The model file is about 53 MB (GitHub warns above 50 MB
and rejects above 100 MB). Model provenance, package versions and the artifact SHA-256 are
in `artifacts/final/evaluation.json`. Joblib files can run code when loaded:
load only artifacts you built or trust.

Profiling the source workbook:

```powershell
.\.venv\Scripts\python -c "import json; from pathlib import Path; from evos_ml.data_processing.mp_evdata import inspect_workbook; print(json.dumps(inspect_workbook(Path('data/raw/mp_evdata/station-level-load-profile-15min.xlsx')), indent=2))"
```
