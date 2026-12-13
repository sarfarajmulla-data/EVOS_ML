# Machine Learning, Simply Explained

## Regression, features, and target

Regression means predicting a number. For this experiment the **target** is
the A1 station's next 15-minute load value in kW. **Features** are information
known when that forecast is issued: recent historical load and the calendar
position of the future interval.

The model uses latest load, lags one hour, one day and one week in the past,
one-hour and one-day rolling averages, and sine/cosine encodings for time of
day and week. These encodings describe repeating calendar cycles without
pretending time is a straight line. No tariff, weather, charger status or
future load value is included.

## Baselines and candidate models

- **Persistence** predicts that the next interval equals the latest observation.
- **Previous-day seasonal** predicts the value at the same time one day ago.
- **Random Forest** trains many decision trees on different samples/features
  and averages their numeric predictions. A tree makes a sequence of simple
  threshold decisions; averaging trees usually reduces the instability of one
  tree.
- **Extra Trees** is another randomized tree ensemble. It provides a useful
  structured-data comparison with the same feature inputs.
- **Histogram Gradient Boosting** builds small trees in sequence, each learning
  patterns remaining after earlier trees. It is included as a compact
  non-forest comparison.

The experiment uses fixed seeds and bounded tree size. Candidate models and
HGB configurations are compared on three expanding chronological validation
windows; the lowest mean fold MAE determines selection. The later forward
diagnostic is not used to choose the model. If a persistence model wins, that
baseline itself is serialized and used by the API rather than forcing a more
complex model into the experiment.

## Why time is split chronologically

A random split would mix earlier and later intervals. A model could then learn
from the future while being evaluated as if it were forecasting that future.
Rolling-origin folds use expanding historical windows and disjoint future
validation periods. The final model is refit on the available training
history, and the next available date is reported separately as a limited
forward diagnostic. Forecasts are rolling one-step ahead: after each step,
the next real observation may be available, as it would be in a continuously
updated service.

## Metrics

- **MAE**: average absolute forecast miss, in kW. Smaller is better.
- **RMSE**: square root of the average squared miss, in kW; large misses count
  more heavily.
- **WAPE**: total absolute error divided by total absolute observed load. It
  shows overall error relative to total demand.
- **R²**: fraction of target variation explained relative to predicting the
  mean. It is supplementary and can be negative.

The held-out values are computed from real source observations and saved with
the serialized model. Unit tests use small synthetic arrays only to verify
functions; they are not training evidence.

## Model output

The API requires the latest 672 measured A1 intervals (seven days) because the
feature set includes a week lag. It returns one 15-minute forecast. It cannot
predict for another station, infer battery state, report availability, schedule
charging, or guarantee grid safety.

## Separate daily session-energy experiments

GridCharge and IEEE are independent daily targets. Each model forecasts the sum
of source-reported session kWh assigned to the date a session starts. This is
not the day's delivered energy or station power. The model's inputs use the
previous 28 consecutive daily target values: lags at 1, 7, 14, 21, and 28 days,
7- and 28-day means, a four-week same-weekday mean, and calendar encodings.
That feature design is why the daily API requires 28 values rather than an
arbitrary shorter history.

Missing dates split the training time series; the model never treats a date
missing from the source as zero. The API accepts 28 explicit date/value
observations and checks their order, continuity, and end date before feature
construction. This verifies the submitted timestamps, but cannot independently
prove that a caller's values came from the dataset. On the existing final
holdouts, GridCharge's selected model only narrowly beats the strongest simple
baseline, while IEEE's selected Random Forest has modest skill and loses to an
Extra Trees candidate on retrospective test metrics. The selected model is not
changed based on those holdout comparisons.

The evaluation reports include errors over time, month and weekday/weekend
metrics, and rank-based low-to-high demand groups. These groups describe
holdout behavior and are not used in model selection. No prediction intervals
are claimed: the available data does not yet support calibrated coverage
across future seasons and regimes.
