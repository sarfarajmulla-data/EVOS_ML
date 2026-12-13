# EVOS repository and product architecture findings

Static read only. No code run, no data or artifacts on disk, no git history. Metric values come from the ML repo's own docs.
App paths are relative to `DesignEVOS-main/`, ML paths to `Evol_ML/`.

## 1. What the app does and what it expects of a forecast

React/Vite workspace plus stateless Node API for EV depot operations (readiness, charger allocation, energy dispatch, battery health, carbon, alerts, scenarios, driver view). Fleet, chargers and telemetry are simulated. No database, auth or hardware link (`docs/LIMITATIONS.md`).

**The `profile-baseline 0.1 (not a trained model)` claim is true** (`src/services/index.ts:22-23`, shown on the Forecasts page):
- `forecastSeries` (`src/lib/sim.ts:511`) does not forecast. It relabels the simulator's own `flows.load` or `flows.pv`.
- "Observed" history is that same value times a sine/cosine wobble (`sim.ts:515,519`). It is synthetic.
- Bounds are a heuristic, `base*(0.05+0.018*hoursAhead)` plus a constant (`sim.ts:516`). The UI says they are not statistical.
- Demand = `baseLoadAt` step profile (`sim.ts:170`) + scheduled charging + synthetic pre-now charging (`sim.ts:175`).
- `validationMetrics()` returns null. `getBackend()` always returns the mock adapter.
- The scheduler confidence uses a constant `forecastCertainty: 0.5` (`backend/core/engine.mjs:36,166-171`).

**Data shape the app uses**
- A fixed 96-step, 15-minute demo day with NOW = step 40 (`sim.ts:4-5`).
- Per step: `{t, observed?, forecast?, lo?, hi?}` in kW, for `kind = "demand" | "pv"`.
- The page shows horizons out to the end of that day, so it needs a **multi-step** series with intervals.
- Documented future contract (`docs/FULL_STACK_DATA_MAPPING.md:36`): `GET /api/v1/estimates?kind=demand|pv&runId=` with nullable observed, estimate, lower/upper, plus method/version. Status "proposed", labelled "not ML".
- The same doc requires ISO-8601 timestamps **with explicit timezone** (line 20).
- Live parameters feed only `solarMult`, `tariffINR`, `carbonG` into the sim (`src/lib/store.tsx:74-91`). No load history is fetched or stored.

**Fit with the ML API: none today.** A search of the app for the ML routes, port 8000 and `predicted_load` finds nothing.

| App needs | ML offers |
|---|---|
| Multi-step to end of day | One step (15 min) |
| lo/hi intervals | Point value only |
| Demand and PV | A1 station kW only, no PV |
| Timezone-explicit times | Rejects timezone-aware times (`api/schemas.py:23`) |
| Depot history (does not exist) | Requires exactly 672 A1 points |
| Demo depot site | Station `Literal["A1"]`, a taxi demonstration station in MP-EVData (`schemas.py:13`) |

## 2. ML module map (`src/evos_ml/`)

| Path | Role |
|---|---|
| `ingestion/figshare.py`, `jiaxing.py`, `scotland.py`, `gridcharge.py`, `ieee.py` | Download, checksum, build targets |
| `ingestion/zenodo_demand.py`, `beijing.py` | Profiling only as far as the runners show |
| `ingestion/nasa_power.py`, `pvgis.py`, `open_charge_map.py`, `india_stations.py`, `http.py` | Enrichment clients; none feed a model in the training code read |
| `data_processing/mp_evdata.py` | A1 workbook loader and inspector |
| `training/forecasting.py` | 15-minute one-step experiment (MP-EVData, Jiaxing, Scotland) |
| `training/daily_sessions.py` | Daily session-energy experiment (GridCharge, IEEE) |
| `api/main.py`, `schemas.py` | FastAPI app, A1 routes |
| `api/session_energy*.py` | Daily-energy routes |

Scripts: `run_experiment.py` (A1), `run_jiaxing_experiment.py`, `run_scotland_experiment.py`, `run_expanded_experiments.py`, `download_data.py`, `start_api.py` (127.0.0.1:8000). Tests in `tests/`; CI runs ruff and pytest on Python 3.11-3.14. Not run in this audit (scikit-learn is not installed for the default `python`).

## 3. Routes and artifact loading

| Route | Note |
|---|---|
| `GET /health` | A1 plus per-dataset daily model status |
| `GET /v1/model`, `/metadata` | A1 metadata; 503 if unavailable |
| `POST /v1/predict`, `/predict` | A1 next 15 min |
| `POST /predict/batch` | Up to 100; no `/v1` alias |
| `GET /v1/session-energy/{gridcharge,ieee}/model` | Daily metadata |
| `POST /v1/session-energy/{gridcharge,ieee}/predict` | 28 dated days, next-day kWh |

- A1: `EVOS_ML_MODEL_PATH`, default `artifacts/models/mp_evdata_a1.joblib`, cached `joblib.load`, structural checks (`api/main.py:36-85`). Paths are relative to the working directory.
- A present but incompatible A1 file fails startup (`main.py:40-44`). This is documented and deliberate.
- Daily: `EVOS_ML_GRIDCHARGE_MODEL_PATH`, `EVOS_ML_IEEE_MODEL_PATH`, lazy load, exact feature-list check (`session_energy.py:25-90`).
- `joblib.load` executes pickle code, so artifacts must be trusted. No sklearn version is stored or checked.
- No auth on the API; localhost bind only.
- Docs say artifacts and data are produced by the runners and are git-ignored. None exist here, so model routes would return 503.

## 4. Reusable parts

- `build_supervised_frame` / `build_api_features` (`forecasting.py:106-168`): lag alignment checked by hand, training and inference agree.
- `build_daily_supervised_frame` (`daily_sessions.py:58-99`): does not bridge date gaps.
- Daily selection loop (`daily_sessions.py:286-360`): ordered non-overlapping folds, pre-test selection, baselines can win. This is the better template for any new experiment.
- Request validation (timestamps, finiteness, continuity) in both schema files.
- Checksummed acquisition, `ingestion/http.py` retry/cache, no-overwrite guard in `run_experiment.py:32-41`.
- App side: `ForecastingService` interface (`services/index.ts:144-150`) is the seam for an adapter. `backend/connectors/sources.mjs` shows the connector pattern.

## 5. Why HGB has 60 kW MAE when persistence has 4 kW

**Inference from reported metrics (data not on disk): a near-idle one-day holdout after a high-load history, not feature leakage.**

Source figures: `docs/MODEL_EVALUATION.md:47-65`.
- WAPE = sum|error| / sum|actual|, so mean actual = MAE / WAPE. 4.1208/0.505172 = **8.2 kW**. HGB (60.13/7.371) and seasonal (252.92/31.006) give the same 8.2.
- Previous-day seasonal MAE is 253 kW, so 2024-12-31 ran at roughly 260 kW. Load on 2025-01-01 collapsed to near zero.
- Persistence RMSE 19.3 against MAE 4.1, with R2 0.80, suggests mostly idle intervals with a few bursts.
- The holdout is just the 96 rows outside 2024 (`MODEL_EVALUATION.md:13-14,37-38`). Cause unknown: holiday, outage, partial export or placeholder zeros. **Check the raw rows first.**
- HGB predicts absolute kW. `lag_96`, `lag_672`, `rolling_mean_96` and calendar features (`forecasting.py:25-36,127-136`) all still point to a busy day, so it keeps predicting load. Persistence adapts after one step.
- Squared-error training also predicts a conditional mean while selection scores MAE.
- The 60.11 rolling-fold MAE and 60.13 holdout MAE being nearly equal is a coincidence of level: relative error is 737% on the holdout.
- On the 2024 folds HGB does beat persistence (60.1 vs 73.1 kW). One day of 96 points cannot overturn or confirm that.

Suggested next steps: inspect the 96 rows; hold out several weeks; try target `y[t+1] - y[t]` and an absolute-error loss; report skill against persistence per regime.

## 6. Correctness and leakage concerns in training code

No future value enters a feature: `lag_1 = y[t]`, `target = y[t+1]`, other lags are correct offsets (`forecasting.py:122-137`, matches `:151-164`). Problems are in evaluation and selection.

1. **"Separate" validation window is not separate.** Fold 3 is 75-85% (`forecasting.py:80`); validation is 70-85% (`:171-190`, scored `:394-403`) and overlaps the folds used to pick the config. `MODEL_EVALUATION.md:56` calls 57.29 kW "separate".
2. **Likely random early stopping inside HGB.** No `early_stopping` is set (`:67-79,356,396`). scikit-learn's default `"auto"` turns it on above 10,000 rows with a random validation split, so a shuffled time series would decide the iteration count and blur the `max_iter` grid. Based on sklearn's documented default; not verified against an installed version.
3. **Unequal tuning.** HGB gets 27 configs, RF and ET one each (`:49-79,343-365`). The winner is the minimum of 27 on the same folds that rank the families (`:383-393`), which favours HGB by construction.
4. **Holdout reused.** The same day was scored for 0.1.0, 0.2.0 and the A1-only run (`MODEL_EVALUATION.md:74-101`). It is no longer untouched.
5. **5000 "kW" clip applied to kWh/bin targets** (`:39-40,83-93`), used by Jiaxing and Scotland via `train_experiment`. Bundle key is `prediction_output_bounds_kw` (`:582`). The bound also ignores station capacity available in metadata.
6. **Unfair side-by-side test scores in the no-holdout path.** Selected model is refit on train+validation, other candidates on train only (`:397,441-444,556-564`). Affects Jiaxing.
7. **A2 pooling is hard-coded** (`scripts/run_experiment.py:55`), with no A1-only switch, so the A1-only figures (`MODEL_EVALUATION.md:87-101`) cannot be reproduced from the runner. (Validation metrics also predate the final refit, `:302-306,439`; that is expected practice.)
8. **Silent gaps.** `load_power_series` checks NaN before `reindex`, which can then create NaN (`mp_evdata.py:74-81`). `build_supervised_frame` catches it later with a less specific error.
9. **Short histories.** The guard is 673 rows (`:119`); tiny folds or splits are only caught if empty.
10. **Pooling A2 shows no benefit** (57.29 vs 57.18 kW A1-only) and A2 holdout MAE is 113 vs 9 for persistence (`MODEL_EVALUATION.md:56-71`). Do not treat pooling as validated.

Not audited line by line: ingestion target construction, `download_data.py`, tests' assertions.

## 7. Duplication and architecture problems

- Two parallel training stacks: regressor factory, `_metrics`, baselines, bundle writing and API loader are each written twice, with different unit keys, clipping and versioning (`0.2.0` vs `0.1.0`).
- `train_experiment` (`forecasting.py:252-678`) does features, selection, refit, holdout, plots, serialization and reporting in one function with repeated baseline branches.
- Model dispatch is repeated if/elif (`main.py:204-215`, `session_energy.py:171-178`).
- `api` imports from `training`, so serving pulls in matplotlib (`forecasting.py:12,22-23`).
- `run_jiaxing_experiment.py:18-19` and `run_scotland_experiment.py:18-19` use fixed output paths with no overwrite guard, unlike the other two runners.
- Versions disagree: package `0.1.0` (`pyproject.toml`), API `0.2.0` (`main.py:49`).
- The `Evos_ML/` subfolder is empty.
- Product gap, the main one: models forecast public third-party stations or session-start energy, none of which is the app's depot site demand or PV.

## 8. Recommended integration order

1. Decide the target the product needs (depot site demand, multi-step, with intervals) and where its history will come from. Without history no trained model can serve this app.
2. Until then keep the honest "profile baseline" label.
3. Any adapter should sit behind `ForecastingService` / the Node API, return nulls rather than invented values, and carry `method/version` and provenance.
4. Do not wire the A1 model into the demo depot: wrong site, wrong horizon, and no demonstrated forward skill.
