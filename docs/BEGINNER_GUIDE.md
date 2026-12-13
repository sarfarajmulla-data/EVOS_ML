# Beginner's guide

## The question we answer

"How much power will this charging station draw in the next four 15-minute
slots?" Power is in **kW**. Energy is in **kWh**. Using 5 kWh during a quarter
of an hour means an average power of 5 / 0.25 = 20 kW.

## Words

* **Regression:** predicting a number (not a category).
* **Target:** the number we want: the station's kW 15, 30, 45 and 60 minutes ahead.
* **Feature:** a clue known *now* that helps guess the target.
* **Training data:** past moments where we know both the clues and what happened.
* **Baseline:** a very simple rule. A model must beat it to be worth using.

## The clues

Imagine it is 12:00 and the last finished slot shows 200 kW.

| Clue | Example |
|---|---|
| Power now, 15 minutes ago, 1 hour ago | 200, 190, 150 kW |
| Yesterday at the times we are predicting | 260 kW at 12:15, 300 kW at 13:00 |
| The same day last week at those times | 250, 280 kW |
| Average of the last hour and last day | 180, 140 kW |
| Average of the last week (station size) | 160 kW |
| Hour of day, day of week, weekend | 12:15, Tuesday, no |

One station draws 10 kW and another 1,000 kW. So every power clue is divided by
the station's weekly average, and the model predicts the **change** from now in
the same units. "200 kW now, weekly average 160, predicted change +0.25" means
200 + 0.25 x 160 = **240 kW**. Predicting the change helped slightly: validation
error ratio 0.688, against 0.693 when predicting the level (lower is better).

## What was "known now"?

The data lists charging sessions: plug-in time, unplug time, energy. While a car
is still plugged in you do not know when it will leave or how much it will take.
So, to build the history as it looked at 12:00:

* cars that had already left: use their real average power;
* cars still connected: assume the average power of earlier finished sessions.

For anything 23 hours old or more, the cars have left, so the final figure is
used. Using the finished numbers for *recent* slots would be cheating, like reading tomorrow's
newspaper. Our first version did exactly that by accident; an independent review
caught it and the model was rebuilt.

## A decision tree

A tree asks yes/no questions until it reaches an answer:

```
Was yesterday's next hour much higher than now?
  yes -> Is it before 14:00?
           yes -> change = +0.30
           no  -> change = +0.10
  no  -> change = -0.05
```

It learns which questions to ask by splitting the training examples into groups
whose targets are as similar as possible.

## A Random Forest

We grow 100 trees. Each sees a random half of the training examples and, at
each split, a random half of the clues, so the trees make different mistakes.
The forecast is their **average**: if three trees said +0.20, +0.30 and +0.25,
the answer is +0.25. Each leaf stores four changes, one per future slot, so one
forest produces all four predictions at once. No later prediction uses a real
value from the future.

## Splitting by time

We never shuffle. The model learns from the past and is tested on later months:

```
Jan ............ Jul | Aug | Sep | Oct | Nov  Dec
train               | val | val | val |
train (longer)............. | ... choose the model using Aug, Sep, Oct
train Jan-Oct ------------------------- | TEST once
```

Shuffling would let the model peek at 3 pm to "predict" 2 pm.

## Error

If the truth is 100 kW and we said 90, the absolute error is 10 kW. **MAE** is
the average of those. **RMSE** punishes big misses more. **WAPE** is total error
divided by total demand. To compare big and small stations we also use
*our MAE divided by the MAE of "same as now"*: below 1 is better than that rule.

## The baselines

* **Persistence:** the future equals now.
* **Previous day / week:** the future equals the same time yesterday / last week.

On the November-December test (lower is better):

| Method | Average error (kW) | Ratio to persistence |
|---|---|---|
| Persistence | 173 | 1.00 |
| Previous day | 103 | 1.03 |
| Previous week | 106 | 1.03 |
| Linear Regression | 104 | 0.78 |
| **Random Forest** | **79** | **0.66** |

The two columns average differently: kW is dominated by big stations, the ratio
counts every station equally.

A smarter simple rule, a weighted mix of "now", "yesterday" and "last week",
reached 81 kW in a later review. So the forest is clearly better than any single
rule, but only about level with that mix.

## Why can a model lose to persistence?

* Load can stay flat for a while, so "same as now" is very good 15 minutes ahead.
* Small stations are jumpy: at residential station A5 (about 8 kW) one car
  arriving changes everything. When A5 was left out of training, the forest did
  worse there than persistence.
* The test can be broken. The earlier A1 experiment scored 60 kW against
  persistence's 4 kW because its test day, 1 January 2025, contained only the
  leftover ends of December sessions (average about 8 kW instead of 270 kW).

## What you can honestly say to a panel

"I forecast a station's next hour with a Random Forest. On two unseen months its
average error was 79 kW, against 103 kW for the best simple rule, 'same time
yesterday'. A weighted mix of simple rules gets close to 81 kW, so the gain from
machine learning here is small beyond 15 minutes. The data is from eight usable stations in one Chinese city, and the
kW values are calculated from charging sessions, not read from meters. So this is
a research result, not proof it works in India. All 1,872 Indian stations I found
are listed, and none gets a made-up forecast."
