# Project Explanation for a Technical Panel

## One-minute explanation

“This is a standalone EV charging machine-learning service. I acquired the
publisher's MP-EVData station-load workbook from Figshare, verified its
checksum, and profiled its measurement columns. Swapping stations use session
counts rather than power, so they were excluded from the kW task. For station
A1, I compared persistence baselines, Random Forest, Extra Trees, and Histogram
Gradient Boosting using three expanding chronological validation windows and a
forward holdout. Histogram Gradient Boosting had the lowest mean fold MAE
(60.11 kW), but on the only available later day, 2025-01-01, its API-aligned
MAE was 60.13 kW while persistence's was 4.12 kW. A2 observations are included in final
fitting, but pooling did not improve the separate validation-window MAE. This
one-day result is a warning, not evidence of
deployment readiness or broad generalization. Jiaxing transactions are handled
in a separate exploratory experiment with an explicitly different
session-start energy target and weak held-out skill. The local A1 model is
served through FastAPI; incompatible dataset targets are not mixed or loaded
into that API. A separate ChargePlaceScotland experiment uses recorded
session-start energy and a Jan–Feb 2025 holdout; it beats persistence for that
different target but is not a station-load forecast.”

## Why these sources?

MP-EVData provides a direct 15-minute station-level profile. Beijing and
Jiaxing provide transaction schemas and different coverage, so they require
separate analysis; session energy and duration do not automatically equal
observed station power. IEEE is catalogued but its downloadable CSV link was
not exposed in the accessible page. India and Open Charge Map provide
infrastructure context, not charging-demand labels. NASA POWER and PVGIS
provide environmental or modelled-solar context, not measured charging or
solar output. Details and acquisition limits are in
[`DATASETS.md`](./DATASETS.md).

## How is accuracy measured?

Three expanding-origin windows (45-55%, 60-70%, 75-85% of the supervised
timeline) select among persistence, tree models, and 27 gradient-boosting
configurations. Because late-2024 observations were inspected during
development, the later available day, 2025-01-01 (96 intervals), is reported as
a limited forward diagnostic rather than a clean independent test. On A1,
selected Histogram Gradient Boosting achieved API-aligned MAE 60.13 kW,
RMSE 81.03 kW, WAPE 737.13%, and R² -2.489; persistence achieved MAE 4.12 kW.
A2's pooled model MAE was 113.33 kW compared with 9.03 kW for persistence. Both results
are poor for the learned model. One day is not enough to distinguish a holiday
effect from a broader regime shift. Actual/predicted, model-comparison, and
error-distribution plots are generated with the report.

The separate Jiaxing pilot predicts session-start energy, not interval energy
or station load. Its test WAPE is 137.46% and R² is 0.063, so it is reported
as an exploratory result with weak predictive skill, not as an operational
model. The ChargePlaceScotland experiment predicts the reported session kWh
associated with starts in each 15-minute bin. On Jan–Feb 2025 its Extra Trees
model achieved MAE 132.39 kWh/bin and WAPE 16.25%, versus persistence MAE
178.35 kWh/bin and WAPE 21.89%. This result belongs only to that
recorded-session target and does not address the poor A1 power forecast.

## Questions and honest answers

**Why Histogram Gradient Boosting?** It had the lowest mean MAE across the
three chronological validation windows among tested baselines and three
scikit-learn tree models. It was not selected using the 2025 forward
diagnostic.

**Did you use all the datasets to train one model?** No. Their schemas, units,
locations, licenses, and time ranges differ. Combining them without a shared
valid target would be misleading. The separate Scotland experiment uses its
own target, train/holdout split, artifact, and metrics.

**Does session kWh tell you station kW?** Not by itself. Energy divided by
duration gives average session power, not a measured interval station load. A
valid conversion needs explicit assumptions and must be reported as an estimate.

**Can this model make a week-ahead forecast?** No. It predicts one interval
ahead and expects fresh observations for the next rolling forecast.

**Does it know when a charger is available?** No. It has no live equipment
status and should never be used as an availability source.

**Why not use deep learning?** One year's single-station profile does not
justify a complex architecture. A reproducible tree model and honest time-based
evaluation are easier to inspect.

**What if the model file is missing?** Health reports the unavailable model and
prediction/metadata routes return HTTP 503; no fallback fake value is returned.

**What about API credentials?** They belong in a private environment variable,
never source control or chat. Any credential pasted into a chat should be
revoked and reissued.
