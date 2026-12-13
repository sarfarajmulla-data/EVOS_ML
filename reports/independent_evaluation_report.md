# Independent evaluation and leakage audit: evos-mh-1.0.0

Scope: read-only audit of `artifacts/final/`, the training and serving code, and MP-EVData.
No code, data, artifact or selection decision was changed, and no full training was run.
The test period (Nov-Dec 2024) had already been viewed. Every refit or blend below is a
diagnostic, not a candidate, and none of it should be used to tune or reselect the model.

## Verdict

**Findings 1-2 apply to v1 only; v2 inputs are as-of-T (see "v2 re-audit" at the end).**
The arithmetic is correct and reproducible. The claim "beats the three stated baselines on
Nov-Dec 2024" is true. It is overstated as evidence of live forecasting skill: the input series
contains information from after the issue time, a live client cannot build those inputs, and
the margin over a simple combination of the baselines is small.

## Findings, ranked

### 1. CRITICAL: the input series looks ahead

The publisher's `data_process_charging.py` produces the series in two leaking steps. My
reconstruction of it from `charging session.xlsx` matches the workbook for all 8 stations
(correlation >= 0.999997, mean absolute difference <= 0.03 kW; one A1 bin differs by 17.9 kW).

* **Rate leak.** A session's kW is energy / (disconnect - connect). Neither is known while the
  car is connected.
* **Forward shift.** Each 900 s chunk, counted from the connect time, is put wholly in the bin
  where the chunk *starts*. The bin "now" therefore holds energy from up to 15 minutes later,
  which overlaps the first target interval. This is worse than even spreading alone.

Test period (issue time T = end of the current bin):

| Station | Median / p90 session (min) | `now_kw` from sessions unfinished at T | `now_kw` energy physically after T | Target kW from sessions already connected at T, 15/30/45/60 min |
|---|---|---|---|---|
| A1 | 45 / 72 | 92% | 40% | 68 / 40 / 19 / 7% |
| A2 | 47 / 77 | 94% | 44% | 71 / 44 / 24 / 10% |
| A3 | 87 / 153 | 95% | 30% | 83 / 68 / 54 / 42% |
| A4 | 110 / 149 | 95% | 30% | 87 / 74 / 61 / 48% |
| A5 | 156 / 404 | 98% | 24% | 92 / 84 / 77 / 70% |
| A6 | 166 / 430 | 98% | 34% | 94 / 87 / 81 / 75% |
| A9 | 45 / 52 | 95% | 47% | 66 / 33 / 4 / 0% |
| A10 | 54 / 90 | 94% | 43% | 73 / 48 / 27 / 13% |

Effect, measured with the same 20-tree diagnostic forest throughout, targets unchanged:

| Inputs (refit on the same kind of inputs) | Pooled MAE kW | 15-min MAE kW | Ratio to published persistence | Ratio to persistence on the same inputs |
|---|---|---|---|---|
| Published series | 76.0 | 54.5 | 0.685 | 0.685 |
| Forward shift removed, true session rates | 79.2 | 62.9 | 0.733 | 0.685 |
| Forward shift removed and unfinished sessions at a historical station rate | 81.9 | 69.1 | 0.822 | 0.669 |

* The **relative** result survives: persistence degrades too, so the model's ratio to it barely moves.
* The **absolute** MAE/WAPE is optimistic, most at 15 minutes (+27% with both fixes).
* Limits: the unfinished-session rate is a crude station-wide constant (pre-November mean), and
  the targets are still the shifted published series. Real metered power would give a different,
  unknown number. This is an estimate of sensitivity, not a corrected score.

### 2. CRITICAL (operational): the evaluated inputs cannot be built live

The saved model, fed inputs that would be known at the issue time (no refit):

| | Pooled MAE kW | 15 / 30 / 45 / 60 min MAE kW |
|---|---|---|
| As published (reported) | 73.8 | 53.2 / 73.1 / 83.0 / 86.1 |
| Causal inputs, same model | 89.7 (+22%) | 79.9 / 87.4 / 92.1 / 99.3 |

Feature code parity between training and serving is exact, but *data* parity is not possible for
session-derived power: a client at time T does not know the energy or end time of connected cars.
The approval note says "not metered"; it should also say "not computable in real time".

### 3. HIGH: the margin over a fair simple baseline is small

A convex blend of persistence, previous day and previous week, with weights chosen per station and
horizon on the Aug-Oct validation folds only:

| Test | Ratio to persistence | Pooled MAE | 15 / 30 / 45 / 60 min |
|---|---|---|---|
| Blend of 3 baselines | 0.710 | 78.2 | 65.2 / 78.4 / 83.8 / 85.2 |
| Random forest | 0.670 | 73.8 | 53.2 / 73.1 / 83.0 / 86.1 |

* The forest's gain is mainly at 15-30 minutes. At 45 minutes it is about level; at 60 minutes
  the blend has the lower pooled MAE.
* Station-mean MAE ratio forest/blend: 0.95, 95% CI 0.934-0.962 (7-day circular block bootstrap).
  The forest is worse at A10 (CI 1.01-1.05), level at A5 (1.00-1.05), barely better at A4 (0.81-0.997).
* "A third lower than persistence" is a station-mean of ratios against a weak baseline at 30-60 min.
  Pooled, previous day (103 kW) beats persistence (161 kW); against it the forest is 0.71 / 0.80 / 0.84
  at 30 / 45 / 60 minutes.
* The same holds with causal inputs: diagnostic forest 81.9 kW against causal blend 89.7 kW.

Claims that are supported (same bootstrap, forest/alternative station-mean MAE ratio):
persistence 0.66-0.68; previous day 0.63-0.67; linear regression 0.77-0.79; best single baseline per
station and horizon chosen on validation 0.82-0.85. November (0.669) and December (0.672) agree.
Intervals cover only these 61 days and 8 stations; they say nothing about other seasons or sites.

### 4. MEDIUM: API accepts inputs that give wrong or implausible forecasts

Reproduced through `POST /v1/forecast/station` (first-horizon kW):

| Input | Result |
|---|---|
| A2 week, naive local stamps | 200, 1598 |
| Same instants sent as UTC (`Z`), i.e. clock shifted -8 h | 200, 761 (the offset is silently dropped) |
| Same data sent as epoch integers | 200, parsed as UTC |
| A2 history submitted as `mpev:A6` (56 kW capacity) | 200, 1598 (identical; the ID is only a gate) |
| `mpev:A6`, constant 40,000 kW | 200, 56,992 |
| Timestamps in 1990 or 2040 | 200, forecast returned with no warning |
| 672 zeros | 200, 0.3 |

`forecaster.history_series` strips the offset (`stamp.replace(tzinfo=None)`). The dataset declares
no time zone and clock time is treated as station-local, but the `/v1/forecast` contract neither says
so nor rejects offsets (the README wording found covers the legacy A1 API). The only magnitude guard
is 50,000 kW, so watts sent for a small station pass if below it, and there is no capacity check or
upper output bound. `/forecast/network` would sum any of these. NaN, negative and above-50,000
values are correctly rejected.

### 5. MEDIUM: weak or unvalidated stations

* A5 is excluded (validation ratio 1.083). Its test ratio is 1.024, and 1.16 / 1.07 against the best
  single baseline at 15 / 30 minutes. The exclusion is right.
* Eligibility compares only with persistence, so A10 is `forecast_available` although the blend beats
  the forest there. A10 has about 3 months of data and appears only in the October validation fold.
* Held-out-station test: A5 1.36 and A6 1.08 (worse than persistence). Do not claim transfer to new
  stations, and nothing here supports transfer to India.

### 6. LOW

* One city, one year, two test months, 8 usable stations. `approval.reason` says "ten hand-picked
  stations"; the model uses eight.
* A4 has 59% zero targets in the test period and A5 37%. The source cannot distinguish idle from outage.
* The workbook has no gaps, so gap handling is untested on real data (the code logic is sound).

## Checked with no problem found

* Parquet `now_kw` and targets equal the workbook exactly; baseline columns agree within 0.0004 kW
  (float32). 8 x 5,852 rows, no duplicates.
* MAE, RMSE, WAPE per horizon and per station/horizon, and MAE ratios, recompute from the parquet and
  match `evaluation.json` within 2e-6. Ratios: persistence 1.000, previous day 1.326, previous week
  1.311, linear 0.866, forest 0.670.
* Bundle SHA-256 matches. Reloaded predictions match the parquet within 0.0005 kW. 15 random issue times
  per eligible station through `forecast_station` match the parquet.
* The existing repeat run (`artifacts/audit_runs/repeat/evaluation.json`) has identical ratios.
* Splits are chronological; `period_rows` keeps all four targets before the boundary.
* Every code-level feature and baseline index is at or before t (the leak is inside the values, finding 1).
  Previous-day/week offsets are correct.
* Hyperparameters and model choice use validation folds only; per-station eligibility uses validation.
  Test is used only for the `beats_baselines_on_test` flag.
* No station-ID feature. The 7-day mean acts as a size proxy and is available at issue time.
* Station registry: all 1,872 Indian stations are `no_usage_data`; none is offered a forecast.

## Audit footprint

Added: this report and `data/raw/mp_evdata_sessions/charging session.xlsx` (figshare file 57103445,
19,709,887 bytes, MD5 `0d9018d936763de12b1ca4db6d315540`, matches the figshare API). The API returns no
licence value for the article; CC BY 4.0 rests on the publisher's page. Audit scripts and the publisher's
`data_process_charging.py` (read, not executed) are in the session scratchpad, not the repository, so
the diagnostic tables are not reproducible from the repo alone.

## v2 re-audit (evos-mh-1.1.0)

The sections above describe v1. Same rules apply. v2 was built after the test period had been seen, so its test numbers are not a first look. Nothing here is advice to retune or reselect.

**Verdict: the input look-ahead (findings 1-2) is fixed.** The accuracy figures reproduce. Two things still limit the claims (A and B).

### Verified
* **No look-ahead in model inputs or baselines.** I rebuilt "history as known at T" with separate code (finished sessions added as they end; connected cars at the running mean of finished ones). All lag and mean windows equal `AsOfView` within 1.4e-11 kW on every slot of all 8 stations, so this covers train, validation and test rows. The typical rate uses only sessions ended by T.
* Bad records: 377 zero-duration sessions and 1 non-numeric energy at A1 are dropped (about 0.001% of energy). Sub-minute sessions give rates up to 2,160 kW but carry at most 0.007% of energy. No material effect.
* Targets are identical to v1 and to the workbook. They still contain the publisher's end-of-session rate and forward shift. That is the label definition, not an input leak: `target` at t+h covers energy from about [t+h, t+h+30 min). The last rows before a split have labels fixed by sessions ending shortly after it (negligible).
* Parquet keys, `now_kw`, targets and baseline columns match my reconstruction. SHA-256 matches; the joblib on my inputs reproduces the parquet within 0.00025 kW; per-station and per-horizon MAE, RMSE and WAPE match `evaluation.json` within 3e-6. `v2_repeat` has identical validation and test summaries. Sessions, multi-horizon and forecast-API tests pass (28).

| Test (as-of inputs) | Ratio | Pooled MAE kW | 15 / 30 / 45 / 60 min |
|---|---|---|---|
| Random forest | 0.659 | 79.7 | 67.2 / 78.9 / 84.5 / 88.4 |
| Linear regression | 0.785 | 104.9 | 86.4 / 109.9 / 112.2 / 111.0 |
| Previous day | 1.056 | 110.1 | 110.1 at all |
| Previous week | 1.051 | 111.7 | 111.7 at all |
| Persistence | 1.000 | 173.3 | 110.4 / 156.4 / 196.1 / 230.2 |
| Post-hoc blend of 3 baselines, weights from validation | 0.724 | 89.6 | 81.4 / 89.9 / 92.8 / 94.2 |

Against that as-of blend the forest's station-mean MAE ratio is 0.89-0.92 (95% CI, 7-day block bootstrap), better at every horizon; level at A10 (0.97-1.01). Against persistence 0.65-0.67, previous day 0.67-0.70, linear 0.81-0.83, best single baseline 0.80-0.83. The forest beats all three baselines at every station and horizon on test.

### A. HIGH: the margin over seasonal baselines depends on how their past values are binned
Inputs and seasonal baselines now place energy where it happens, but targets keep the publisher's forward shift. The forest can learn that offset; previous-day and previous-week cannot. A day or week later the publisher-binned value is already known (only 2 sessions, both at A6, exceed 24 h), so it is also a legitimate baseline. Post-hoc reference:

| Baseline on publisher bins | Ratio | Pooled MAE | 15 / 30 / 45 / 60 min |
|---|---|---|---|
| Previous day (1.056 / 110.1 as-of) | 1.032 | 103.1 | 103.1 at all |
| Blend (day/week publisher-binned, persistence as-of) | 0.688 | 80.7 | 72.4 / 80.8 / 84.1 / 85.6 |

Against this blend the forest is essentially tied: pooled 79.7 vs 80.7 kW (difference CI -3.5 to +1.9), station-mean ratio 0.954-0.999. It is better at 15 min, level at 30-45 min, worse at 60 min (+0.5 to +5.3 kW), and worse at A3 and A10. The model card's "79.7 vs 110.1 kW for the best single baseline" is correct for the baselines as defined, but should not be read as a 28% gain in skill.

### B. HIGH: serving refuses real A10 data
`max_plausible_kw` is twice the pre-test maximum (1,149 kW for A10, which only started in late September and grew). Replaying every A10 test issue time through `forecast_station`, **1,557 of 5,852 (27%) are rejected as `implausible_value`**, the first on 2024-11-28. The reported A10 and pooled metrics include these rows. No rejections or differences from the parquet in 61 sampled times at each other station, nor in A10's accepted rows.

### API findings from v1
* Fixed: UTC offsets and epoch stamps (422 for research stations), year 2040, A6 with 40,000 kW, A2 history sent as A6, unbounded output (clipped to the station limit).
* Remaining (low): station ID is still not verified in the other direction (A6 history is accepted as A2 or A4 and gives identical output); 1990 timestamps are accepted (no staleness check); published look-ahead history is accepted, which the server cannot detect (the model card warns against it). Indian-offset conversion is untested here: the bundle has no Indian station.

### Disclosures
* Station eligibility is now "beats all three baselines on validation", changed after test had been seen. A5, excluded in v1, is now served (test ratio 0.87; WAPE 36-50%; held-out 1.11). Held-out-station results remain at or worse than persistence for A5 (1.11), A6 (1.02) and A9 (1.00): no transfer claim.

## Note on version 1.2.0 (added by the main author, not the auditor)

After this audit, history at least 23 hours old was changed to use settled values.
The parity test covers it; the auditor did not re-check this version.
