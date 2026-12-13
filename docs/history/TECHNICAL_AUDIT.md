# EVOS ML Technical Audit

## Executive conclusion

The repository is a reproducible research prototype with separate, source-
specific experiments. It is suitable for API integration testing and further
research, but the MP-EVData A1 model is **not ready for operational forecasting
or control**: on its only available forward day, the learned model is much
worse than persistence. GridCharge and IEEE forecast reported session-start
energy, not station power, and their observed gains are modest and period-
dependent.

The audit preserved the original benchmark artifacts, corrected evaluation to
match API output bounds, strengthened timestamp validation, added daily
reliability diagnostics, and updated the integration documentation. No
unrelated files were removed.

## Scope and baseline

Reviewed data acquisition and profiling, source cleaning and aggregation,
feature generation, chronological validation and holdouts, baselines and
estimators, serialized artifacts, FastAPI routes and schemas, tests, CI, and
the project documentation. The main implementation is in
[forecasting.py](../src/evos_ml/training/forecasting.py),
[daily_sessions.py](../src/evos_ml/training/daily_sessions.py),
[session_energy.py](../src/evos_ml/api/session_energy.py), and the source
adapters under [ingestion/](../src/evos_ml/ingestion/).

Before changes, `pytest -q` passed **37 tests** and `ruff check .` passed. The
original GridCharge and IEEE report/model SHA-256 values were checked before
and after the isolated audit runs and remained byte-identical. The original
A1 report and model were not overwritten; the API-aligned A1 run was written
under a separate ignored output root.

## Findings

| Severity | Finding and evidence | Impact | Correction/status |
|---|---|---|---|
| High | **A1 forward skill is poor.** The 2025-01-01 holdout has only 96 quarter-hour observations. HGB MAE is 60.13 kW; persistence MAE is 4.12 kW. For A2, the pooled model MAE is 113.33 kW versus 9.03 kW for persistence. | No evidence of useful A1 operational accuracy, multi-day skill, or generalization to new periods/sites. | Kept the model and target unchanged; prominently report the limitation. Do not use the learned forecast for operational decisions. |
| Medium | **The API could not verify history chronology.** A1 accepted 672 numeric values plus one final timestamp; daily session-energy endpoints accepted 28 numbers plus one date. Neither request could reveal gaps or reversed observations within its array. | Lags and rolling features could be assigned to irregular or misordered observations while still passing length checks. | Both contracts now require dated values/timestamps and reject gaps, duplicates, misordering, or an end-date mismatch. The API still trusts that the caller's values belong to the named source. |
| Medium | **A1 report metrics did not match inference post-processing.** Inference bounds outputs to `[0, 5000]` kW, but model evaluation scored raw outputs. One forward A1 HGB prediction was `-31.32 kW`. | Reported metrics did not exactly describe the values returned by the API. | Training validation and evaluation now apply the same bounds; the corrected run selected the same HGB configuration and has an API-aligned MAE of 60.13 kW. The original 0.1.0 report/model remain unchanged; the corrected artifact is 0.2.0. |
| Medium | **Daily reliability reports were too aggregate.** The original reports included total and monthly scores but not candidate holdout comparisons, weekday/weekend, demand-level, or residual-tail summaries. | Average metrics hid time- and demand-dependent errors; uncertainty could be overstated. | Added candidate, monthly, weekday/weekend, rank-based demand-quartile, and residual-distribution metrics, plus date-level actuals/predictions/errors. Explicitly report no calibrated prediction intervals. |
| Medium | **Experiment runners wrote to fixed report/model paths.** A rerun could silently replace a benchmark. | Reproduction risked erasing the evidence the audit was meant to preserve. | A1 and expanded runners now accept `--output-root` and refuse to overwrite expected outputs. An attempted default expanded rerun was verified to stop before acquisition/training. |
| Medium | **Health reported only A1 availability.** GridCharge and IEEE have independent model routes and artifacts. | A green health response did not describe whether those model-backed routes were available. | `/health` retains liveness and A1 fields and adds per-dataset session-energy availability, selected model, and version. |
| Low | **GridCharge profiling hard-coded the default revision.** The acquisition function accepts a revision, while the profile reported the module constant. | A caller selecting another revision could publish incorrect provenance. | The target builder accepts the selected revision, and the runner passes the acquired manifest value. |
| Low | **Architecture documentation lagged implementation.** It omitted the GridCharge/IEEE experiments and separate routes. | Maintainers and backend integrators could misunderstand the actual service surface. | Updated architecture, dataset, evaluation, beginner-facing, and integration documentation. |

### Scientific and data-integrity review

- Daily feature construction uses only the preceding 28 consecutive source
  dates: lags, trailing means, same-weekday history, and calendar encodings.
  Missing dates split source segments; they are not zero-filled or crossed by
  feature windows.
- Daily validation folds precede the final test windows and are now required
  to be ordered and non-overlapping. Model selection remains based on
  chronological validation MAE. Final deployed models are refit after
  evaluation; test observations do not enter model selection.
- The holdouts are rolling one-step evaluations: a newly observed day can be
  included in the next day's history. They do not measure a multi-day forecast
  issued once.
- MP-EVData lag features are historical, and calendar features use the
  forecast timestamp. Profiles are checked for a regular 15-minute grid.
  A1/A2 rows are combined only where their timestamps align; A2 is not used as
  a future feature for A1 inference.
- GridCharge exact-row duplicates are removed; IEEE duplicate and interval
  validity checks use full-second timestamps. GridCharge, IEEE, Scotland,
  Zenodo, Jiaxing, Beijing, and MP-EVData retain separate targets and
  experiments. Documented event overlap prevents treating sampled shared
  Scotland/Zenodo/GridCharge events as independent datasets.
- No reliable, source-aligned holiday calendar was established for both daily
  datasets; no holiday feature was fabricated. Observed weather is not used
  where issue-time availability or geographic alignment is not defensible.
  ACN-Data remains blocked pending registered API credentials. Open Charge Map
  is enrichment only and no API key is required or embedded by this project.

## Original versus corrected and audited results

### MP-EVData A1

| Model/result | Original report | API-aligned rerun |
|---|---:|---:|
| Selected algorithm | Histogram Gradient Boosting | Histogram Gradient Boosting |
| Mean rolling-fold validation MAE | 60.1146 kW | 60.1146 kW |
| 2025-01-01 HGB MAE | 60.4557 kW (raw) | 60.1295 kW |
| HGB RMSE / WAPE / R² | 81.0965 / 741.1251% / -2.4942 | 81.0335 / 737.1255% / -2.4888 |
| 2025-01-01 persistence MAE | 4.1208 kW | 4.1208 kW |

The clipping correction is small and does not change the conclusion: the
learned model substantially underperforms persistence on the only available
forward day. The holdout may reflect a holiday or regime shift; one day cannot
establish which.

### GridCharge and IEEE

The original selected models and headline metrics were reproduced unchanged in
isolated audit output directories.

| Source and selected model | Selected MAE / RMSE | WAPE / R² | Strongest simple baseline on holdout |
|---|---:|---:|---:|
| GridCharge, Extra Trees | 13,234.57 / 21,704.35 kWh/day | 14.09% / 0.119 | Four-week same-weekday mean: MAE 13,534.65 kWh/day |
| IEEE, Random Forest | 497.56 / 733.66 kWh/day | 11.83% / 0.157 | Four-week same-weekday mean: MAE 538.10 kWh/day |

GridCharge's selected model is only **2.2%** better in MAE than its strongest
simple baseline on the final period; June MAE rises to 20,234.85 kWh/day, and
the largest absolute error is 149,237.32 kWh. IEEE's selected Random Forest
is **7.5%** better than its strongest simple baseline in MAE, but Extra Trees
has a lower retrospective holdout MAE (462.40 kWh/day). It remains unselected
because Random Forest won on validation (332.42 versus 337.28 kWh/day).
Changing models after observing that test ranking would be holdout tuning.

Weekday/weekend and demand-quartile results vary substantially, especially on
the short IEEE holdout. These are descriptive slices, not independent samples
or selection criteria. No formal statistical significance test is claimed:
daily errors are serially dependent, and each source has only one final
chronological test period. Neither measured improvement is established as
statistically significant or operationally stable.

## API and integration readiness

The A1, GridCharge, and IEEE serialized models were loaded through the current
FastAPI routes and each returned a successful prediction using real,
chronologically contiguous source histories. Metadata and health routes also
returned successfully. Invalid/gapped histories and non-finite A1 predictions
are covered by tests. See [INTEGRATION_GUIDE.md](./INTEGRATION_GUIDE.md) for
request shapes, units, errors, and Node.js examples.

The new A1 request requires a timestamp paired with every load value; daily
requests now use 28 `{date, session_start_energy_kwh}` objects. Existing
clients using the old array-only request bodies must be updated before they
can call these endpoints. The service validates submitted chronology but
cannot establish source provenance or fetch live telemetry. The Node.js
backend was not present in this repository, so a real backend-to-service
deployment was not exercised. Pass forecasts into EVOS's deterministic
mathematical engine as estimates; do not replace its operational or safety
calculations with ML output.

**Readiness decision:** ready for controlled backend integration testing and
research use, **not** ready for autonomous charging, grid control, or
high-accuracy operational forecasts. The A1 learned model must not be presented
as better than persistence. GridCharge and IEEE outputs are separate
source-specific daily session-energy research forecasts, not station power.

## Final verification

- `pytest -q`: **45 passed**.
- `ruff check .`: passed.
- Reproduced the A1 workflow using
  `python scripts/run_experiment.py --output-root artifacts/audit_runs/a1-api-bounds`.
- Reproduced GridCharge and IEEE using
  `python scripts/run_expanded_experiments.py --output-root artifacts/audit_runs/audit-v2`.
- Loaded the A1, GridCharge, and IEEE serialized models through their FastAPI
  routes using real, contiguous source histories. Health, metadata, and
  prediction requests returned HTTP 200; gapped histories and non-finite A1
  model output are covered by regression tests.
- Confirmed the default expanded runner refuses to overwrite an existing
  benchmark. Original GridCharge and IEEE reports/models retained identical
  SHA-256 checksums before and after the isolated rerun.
- No dependencies were added, no raw data/model artifacts were added to Git,
  and no unrelated files were removed.

## Changes and deliberate non-changes

Implemented: API chronology validation for both input frequencies; explicit
non-finite prediction errors; API-aligned A1 output bounds in evaluation;
daily candidate and reliability diagnostics; validation-window ordering
checks; safe, isolated experiment output roots; accurate GridCharge revision
provenance; per-model health status; and updated documentation.

Left unchanged: source-specific targets and dataset boundaries, original
validation/test dates, model-selection rules and selected daily models, original
benchmark artifacts, the EVOS mathematical engine, and external repositories.
No deep-learning model, holiday data, cross-dataset training, prediction
interval, or unsupported current-to-power conversion was introduced.
