# Data Sources and Their Limits

These twelve inspected inputs have different purposes and are kept in separate
adapters or experiments. An infrastructure listing or weather model is not a
measured charging-demand label. MP-EVData A1 is the station-load forecast.
Jiaxing and ChargePlaceScotland have separate transaction-derived targets that
must not be interpreted as measured station load.

| # | Source | Acquired/verified access | Proper use here | Important limit |
|---|---|---|---|---|
| 1 | [MP-EVData](https://doi.org/10.6084/m9.figshare.29882366.v3) | Figshare article 29882366 v3; verified workbook and session files | 15-minute and hourly published station power profiles; session data for schema investigation | Ten stations in Shanghai, 2024; A10 is partial-year. A7/A8 profiles are counts, not kW. Figshare reports no license. Synthetic data is generated separately by code; do not mix it with the original profiles. |
| 2 | [Beijing city-scale dataset](https://doi.org/10.6084/m9.figshare.31952289.v2) | Figshare article 31952289 v2; station Parquet table and separate Jan/Jul 2025 order Parquet files | Station/infrastructure and transaction analytics; inspect whether a valid interval energy target exists | It is two sampled months, not continuous year coverage. January includes a 328,047.62 kWh record lasting 7 seconds on a gun rated 240 kW, inconsistent with the rated power and duration; it is a data-quality anomaly and is not used for a forecast. Coordinates are anonymized. Order files are large. License metadata is empty. |
| 3 | [Jiaxing transactions](https://doi.org/10.1038/s41597-025-04982-1) | Paper data-availability resolves to Figshare article 28182251 v3; archive checksum verified | Session behaviour and a separate post-77 session-start energy pilot | 441,077 transactions, 2019-12-31 through 2021-12-31; 92 distinct charging-post IDs, 13 distinct `Location Information` values, and 3 districts. Five rows have end time not after start. The pilot target is session kWh assigned by start time, not interval energy or measured kW. No battery capacity/state-of-charge inference. Figshare record reports no license. |
| 4 | [IEEE EV charging transactions](https://ieee-pes-data-sharing.org/datasets/detail/c903145b-3ba7-4fd3-ac1b-7727abf79e73) | Associated Figshare article 22495141 v1; CSV and companion code publisher-checksummed | Separate daily session-start energy experiment using `Demand` | 72,856 rows; 13 exact duplicates removed; 47 non-positive intervals excluded using full-second timestamps. Of 530 records with equal minute-precision timestamps, 500 have positive second-resolution intervals and are retained. The CSV does not reliably identify a city/region. Figshare API license is empty although IEEE catalogue states CC BY 4.0. |
| 5 | [India station directory](https://ev-charging-stations-api.vercel.app/) | API `GET /v1/stations`; sample page validated | Station, connector and rated-power enrichment | Third-party BEE-derived snapshot dated 2025-10-26, not a live/official BEE availability, price or demand feed. The sample is paginated and cached. |
| 6 | [Open Charge Map](https://openchargemap.org/) | API adapter implemented for `/poi` and `/referencedata`; no API request was made because a key is not available in the process environment | Infrastructure enrichment only | Requires `OPEN_CHARGE_MAP_API_KEY` from a secure local environment. A key pasted into chat is not copied into files or sent onward. Station listings are not proof of live availability and are not demand labels. Responses are cached for 24 hours and bounded to 100 results per request. |
| 7 | [NASA POWER](https://power.larc.nasa.gov/) | Official hourly API endpoint verified; one Shanghai city-centre day requested | Environmental context after a station coordinate/time alignment is verified | Gridded environmental estimates, not station telemetry or measured solar output. The current one-day sample is for endpoint/schema validation only, not a training feature. |
| 8 | [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/en/) | Official v5.3 series endpoint verified; a modelled 2020 hourly sample requested | PV scenario context after coordinate, period and system settings are selected | Modelled output, not measured inverter generation. Do not join into 2024 charging data without defensible time and geography alignment. |
| 9 | [ChargePlaceScotland session records](https://doi.org/10.5281/zenodo.19645933) | Zenodo record v2; CC BY 4.0; 75.7 MB master archive checksum-verified | Separate recorded session-start-energy forecast | 3,965,772 records across 3,357 CPIDs (2022-10-01–2025-04-30); 64 calendar dates have no records, including all of March 2025. `Consumed(kWh)` is session energy, not interval-delivered energy or station kW. 101,357 `Duration` values do not match the simple duration format and are not used in the target. |
| 10 | [GridCharge](https://huggingface.co/datasets/djordjebatic/GridCharge) | All 33 raw monthly session CSVs acquired at pinned revision `fd70bf347d6cf8596b7e45d9658cb6d3fd55b7a0`; CC BY 4.0; each Git blob verified | Separate daily aggregate of reported session-start energy across source CP IDs | 4,828,929 raw rows, 5,448 CP IDs, 2022-10-01–2025-07-31; 27,189 exact duplicate rows removed and 44 dates have no records. A reproducible 330-event sample matched 256 keys in the earlier ChargePlaceScotland source; do not treat the releases as independent combined training data. Timestamps are timezone-naive with undocumented source timezone. `Consumed(kWh)` is session energy, not station power. Processed connector time series is estimated and not used. |
| 11 | [Scotland demand release](https://doi.org/10.5281/zenodo.18727698) | Zenodo record; selected master, Glasgow, weather and CPID archives verified against publisher checksums; CC BY 4.0 | Profile-only; the daily Glasgow table contains `daily_sessions` and observed weather fields | Master has 4,010,149 rows and 3,455 CPIDs (2022-10-01–2025-04-30); Glasgow table has 43,807 CPID-days and 96 CPIDs. A 500-row key sample matched 477 records in the earlier ChargePlaceScotland archive after normalizing the time field. It is not treated as an independent training source; weather is not guaranteed known at forecast issue time. |
| 12 | [ACN-Data](https://ev.caltech.edu/dataset) | Official API access checked; unauthenticated request returned HTTP 401; requires registration and token | Potential separate EVSE-current/session experiment after account access | No data acquired because no registered token was available. Current is not power; no voltage is invented to derive kW. |

## Additional dataset experiment

The ChargePlaceScotland archive is stored locally as
`data/raw/scotland/master_file_scotland.zip` and has the publisher-listed MD5
`a8346bf6ae9dd1efd76bab11d62fc26f`. The reproducible acquisition and
aggregation code is in `src/evos_ml/ingestion/scotland.py`; run
`python scripts/run_scotland_experiment.py` to regenerate the separate
experiment.

The experiment uses only a continuous session-start-energy series from
2024-02-08 through 2025-02-28. Training ends on 2024-12-31; the forward
holdout is 2025-01-01 through 2025-02-28. The source gap from 2024-02-04 to
2024-02-07 is excluded by starting later, and the missing March 2025 month is
outside the holdout. The pipeline rejects missing dates within the selected
window instead of treating absent source days as zero demand. The target is
total reported session kWh assigned to the quarter-hour in which sessions
start. An empty interval means no session start was recorded, not proof that no
real charging occurred or that all sessions were captured. It is not a metered
station-load or interval-energy target, and its artifact is not served by the
MP-EVData API.

The two-month holdout shows useful skill for this specific target
(Extra Trees MAE `132.39 kWh/bin`, WAPE `16.25%`; previous-interval persistence
MAE `178.35 kWh/bin`, WAPE `21.89%`). It does not improve or validate the
MP-EVData station-power forecast. The selected records are only a subset of the
full source period; see `artifacts/reports/scotland_session_start_energy.json`
after a local run for the exact windows and counts.

## Reproducible source checks

Run:

```bash
python scripts/download_data.py
```

The script continues after an individual source fails and writes
`artifacts/reports/source_status.json`. It keeps raw responses separate from
processed data. Beijing Parquet files are read through their Parquet metadata
and row groups; the dataset is never merged into another source. API cache files
are local and excluded from Git.

The Jiaxing pilot can be reproduced independently with
`python scripts/run_jiaxing_experiment.py`. Its weak held-out performance
(WAPE above 100% and R² near zero) is reported as a limitation, not a successful
operational demand model.

The ChargePlaceScotland session-start-energy pilot can be reproduced with
`python scripts/run_scotland_experiment.py`. It acquires a versioned archive,
checks the publisher checksum, streams the large CSV in bounded chunks, and
writes a separate local model/report. Its target and metrics are not comparable
to MP-EVData station kW.

The GridCharge and IEEE daily session-energy experiments, along with the
profile-only Zenodo 18727698 comparison, are reproduced by
`python scripts/run_expanded_experiments.py --output-root artifacts/audit_runs/<new-run>`.
Choose a new output root for each run; the runner refuses to overwrite existing
reports/models. The command acquires the public
source files and the earlier ChargePlaceScotland archive used for overlap
checks, records version/checksum evidence, profiles quality and missing dates,
then trains and evaluates the two supported targets independently.
GridCharge session rows are exactly deduplicated across monthly files. IEEE
interval checks use the source's full-second `StartDay`/`StartTime` and
`EndDay`/`EndTime` fields rather than its rounded minute-only convenience
columns. The Zenodo release is not concatenated with the earlier Scotland
source because a deterministic sample confirms shared records.

## Other candidates researched

- [EV Watts](https://livewire.energy.gov/ds/evwatts/evwatts.public) offers
  public US vehicle-session, trip, and EVSE records. Its session-level
  observations may support a separate behavioral experiment, but do not
  provide the same continuous A1 station-power target.
- [Low Carbon London EV load profiles](https://www.data.gov.uk/dataset/6d9b5710-68d4-451a-bd1a-3d2bc332b5a6/low-carbon-london-electric-vehicle-load-profiles1)
  advertises ten-minute EV activity profiles, but the listing reports no
  license. Do not train on or redistribute it until the data provider clarifies
  permitted reuse.
- [ACN-Data](https://ev.caltech.edu/dataset) has measured EVSE time-series and
  session observations, but obtaining data requires registration/access setup
  and it represents other sites and populations. It would need a separate
  experiment and source-specific evaluation.

Open Charge Map:

1. Revoke any key that was pasted into a chat or other public/recorded channel.
2. Set a newly issued key in the local process environment as
   `OPEN_CHARGE_MAP_API_KEY`, or in a private local `.env` copied from
   `.env.example`.
3. Keep `.env` untracked; the code reads the key into an HTTP header, excludes
   it from cache keys, and does not print it.

Do not treat the sample Shanghai coordinates used to verify environmental API
responses as exact locations of MP-EVData stations. They are illustrative
city-centre inputs only.
