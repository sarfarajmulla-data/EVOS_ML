# Dataset research report: EV charging demand forecasting (India)

Checked 2026-12-13. Target: average charging power (kW) per station per 15-minute interval.
"Unverified" means not checked. No large data files were downloaded and no xlsx/csv/parquet data was opened.

## 0. Headline

- MP-EVData: real sessions, **not AI-synthesised**, but **not metered**. The 15-min kW is computed from session energy.
- Open Charge Map: an official GitHub export exists with India POIs and needs no key. It is about 8 months old.
- No public metered 15-minute station-level power dataset was found for India. This is a limited web search, not proof that none exists.

## 1. MP-EVData

Sources:
- Record: https://doi.org/10.6084/m9.figshare.29882366 and https://api.figshare.com/v2/articles/29882366 (version 3, 2025-08-19)
- Data descriptor: Liu et al., Scientific Data 13, 924 (2026), https://doi.org/10.1038/s41597-026-07273-5 (published 2026-04-21)

### 1.1 Measured or generated?

| Evidence | Quote |
|---|---|
| Data Records | "Each xlsx file contains only the original, real-world data collected from the ten stations" |
| Data Records | Synthetic data "is not provided as pre-generated static files in the dataset folder" (only VAE, GAN, DDPM, GMM code) |
| Methods | Raw records have three fields: "Charged_Energy (kWh), Connection_Time, and Disconnection_Time" |
| Methods | The pipeline aims "To convert this discrete event data into continuous station-level load profiles" |

The record description advertises a "parallel, high-fidelity synthetic dataset". That is the generator code, not the published sheets.

The published code (`data_process_charging.py`) shows how the kW is made:
- `energy / (disconnect - connect)` is applied as constant power over the whole connected time.
- Idle plugged-in time is therefore included. Peaks are flattened and load is smeared, likely most at residential AC stations (A5, A6).
- Each 15-min chunk is counted from the connection time and credited to the slot where it starts. This can shift energy earlier by up to one slot.
- Whether the published xlsx files were produced by exactly this script is unverified (it reads per-station CSVs).

**Correct label: session-derived average kW per 15 minutes, not meter readings.**

### 1.2 kW or counts?

| Stations | Type | Unit (paper Tables 2 and 3) |
|---|---|---|
| A1, A2 | Taxi | kW |
| A3, A4 | Bus depot | kW |
| A5, A6 | Residential AC | kW |
| A7, A8 | Battery swap | **swap transactions per interval, not kW** |
| A9, A10 | Heavy truck | kW (but see below) |

- Table 3 is computed from the 1 h data. The 15-min sheet units were not checked in the file.
- Conflict: the Methods text says the same load pipeline is applied to swap stations, while Table 3 and `data_process_swaping.py` give counts.
- Conflict on A9: the paper treats it as kW, but the swap-count script and `calculate_stats.py` file list include A9. **Check A9 and the sheet headers after download.**

### 1.3 Other facts
- Location: Shanghai; 10 stations; calendar year 2024; A10 starts September 2024.
- Source: a city public charging monitoring platform. Stations were hand-picked as "representative".
- Licence: data CC BY 4.0 (paper "Data availability" and the figshare web page). The article itself is CC BY-NC-ND 4.0. The figshare API `license` field returned null.

### 1.4 Files (download URL = https://ndownloader.figshare.com/files/ID)

| File (actual name) | Bytes | ID |
|---|---|---|
| charging session.xlsx | 19,709,887 | 57103445 |
| station-level load Profile 15min.xlsx | 5,305,814 | 57103451 |
| station-level load Profile 1h.xlsx | 1,357,733 | 57103439 |
| price.xlsx | 32,754 | 57103421 |
| README.md | 3,125 | 57105062 |

The record also holds about 58 code, figure and text files (IDs 57103424 to 57103589), each under 800 KB. The API record URL lists them all.

## 2. Open Charge Map

### 2.1 Official export
- Repo: https://github.com/openchargemap/ocm-export (branch `main`)
- India folder: https://github.com/openchargemap/ocm-export/tree/main/data/IN
- One POI: `https://raw.githubusercontent.com/openchargemap/ocm-export/main/data/IN/OCM-<id>.json`
- Lookup tables: https://raw.githubusercontent.com/openchargemap/ocm-export/main/data/referencedata.json
- Layout: `data/<ISO2>/OCM-<id>.json`, one file per POI. No combined India file.
- India: **1,872 files**, 2.24 MB (GitHub tree API). No API key needed.
- Whole repo: about 356 MB (GitHub `size`). Use a sparse checkout of `data/IN` plus `referencedata.json`.
- Freshness: last commit 2026-04-22 (also for `data/IN`); earlier ones 2025-09-04 and 2025-06-24. Refresh is manual (`git push` is commented out in `refresh.bat`) and the README calls it "experimental".
- Licence: no LICENSE file in the repo. README: provider ID 1 (OCM contributors) uses the OCM licence (CC BY 4.0 per referencedata); others "vary". Filter on `DataProviderID` and check each provider's `License`.
- Three sampled India POIs were all provider 1. The provider mix across all 1,872 is unverified.
- Fields seen: ID, UUID, AddressInfo, OperatorID, UsageTypeID, Connections (ConnectionTypeID, PowerKW, Quantity, sometimes absent), NumberOfPoints, StatusTypeID, DateCreated, DateLastVerified. **No usage or load data.**
- Terms (https://openchargemap.org/about/terms): Data Provider attribution with licence terms must be visible to the end user; user-contributed data is CC BY 4.0.

### 2.2 API `/v3/poi`
Spec: https://raw.githubusercontent.com/openchargemap/ocm-docs/master/Model/schema/ocm-openapi-spec.yaml

| Item | Finding |
|---|---|
| Key | **Required**. A keyless request returned HTTP 403. Send `X-API-Key` header or `key=`; free registration. |
| Country filter | `countrycode=IN`, or `countryid=106` |
| maxresults | Default 100. No documented hard maximum. The export uses 1000. |
| Pagination | `greaterthanid` with `sortby=id_asc` (how the export pages); `modifiedsince` for updates. No offset parameter seen. |
| Rate limit | No number published. Fair use: no duplicate queries, throttle, custom user-agent; automated bans possible. |
| Open data only | `opendata=true` |

### 2.3 Other India station lists (locations only, no load)

| Source | Size | Licence | Note |
|---|---|---|---|
| https://github.com/reclaimchennai/india-ev-charging-dataset (`data/charging_stations.csv`) | 30,601 stations, compiled 2026-12-01 | ODbL 1.0 (per README) | Third-party merge of 12 sources; upstream permissions unverified |
| https://ev-charging-stations-api.vercel.app/ (`/v1/stations`, `/v1/meta`) | 29,184 stations, 39,640 chargers, BEE snapshot 2025-10-26 | BEE publishes no licence; code MIT | Third party; 100 requests per 900 s; no status or prices |

## 3. Real station-level power or interval energy

### 3.1 India

| Candidate | Finding |
|---|---|
| IIT Hyderabad, 4 stations, March 2023, https://github.com/adhiksuresh/ev-charging-station-analytics | **Measured** 15-min smart meters (cumulative kWh). Public files are only daily and hour-of-day totals. Raw data "available on reasonable request" from the Smart Grid Lab. Repo licence MIT. |
| CEA monthly EV charging reports, e.g. https://cea.nic.in/wp-content/uploads/ev_charging_rep/2026/04/EV_Report__Dec_2025.pdf | Monthly state/DISCOM consumption totals (from search summary; PDF not opened). Not station level. |
| BEE, data.gov.in, state portals, Indian operators | No public interval load dataset found. Portals were not searched exhaustively. |

The most promising route to real Indian data is a request to the IIT Hyderabad Smart Grid Lab (4 stations, short period).

### 3.2 Worldwide

| Dataset | Measured or derived | Resolution, coverage | Licence | Download |
|---|---|---|---|---|
| ACN-Data (section 4) | **Measured** current per session (`chargingCurrent`); session kWh | Time series per EVSE, US workplace sites | Registration; "educational and research purposes" only | API with token |
| MP-EVData (section 1) | Derived from sessions | 15 min, 10 stations, 2024 | CC BY 4.0 | section 1.4 |
| GridCharge (section 4) | Derived from sessions | 30 min, Scotland | CC BY 4.0 | Hugging Face |
| SwEVUL https://zenodo.org/records/23449383 | Derived: status snapshots x rated power | 5 min, Switzerland, 2022-12 to 2025-12 | CC BY-NC 4.0 | 1.46 GB zip on the record |
| CENERGETIC https://zenodo.org/records/4399670 | Measured vs simulated unclear; includes an aggregator of charging stations | 15 min, one week, 2019 | CC BY-NC-ND 4.0 | `15min-Data_V7.xlsx`, 13 MB |
| EV-MAHP https://zenodo.org/records/15556192 | Measured power and harmonics | One AC point, Madrid, about 3 months | CC BY 4.0 | `EV-MAHP.xlsx`, 15 MB |

No openly licensed, multi-station, metered 15-minute public-charging power dataset was found.

## 4. Status checks

| Dataset | Access | Licence | Contents | Suitability for 15-min station kW |
|---|---|---|---|---|
| Beijing, https://api.figshare.com/v2/articles/31952289 | Open | Data CC BY 4.0 (web page; API null); article CC BY-NC-ND | 8.544 M sessions, 8,553 public stations, **January and July 2025 only** | Good after aggregation (derived). Scale is large; no continuous year. |
| Jiaxing, https://api.figshare.com/v2/articles/28182251 | Open | Same split as Beijing | 441,077 sessions, 13 stations, two years | Good after aggregation (derived). Best history length with session times. |
| IEEE listing (Korea), https://ieee-pes-data-sharing.org/datasets/detail/c903145b-3ba7-4fd3-ac1b-7727abf79e73 | Open | CC BY 4.0 (listing) | 72,856 sessions, 2,119 chargers; listing time scale [1 hr, 1 day) | Session data, not 15-min load. Mostly usable for behaviour features; check timestamps. |
| GridCharge, https://huggingface.co/datasets/djordjebatic/GridCharge | Open, not gated | CC BY 4.0 | 5 M+ sessions; per-connector 30-min series with energy, occupancy, carbon; 5,553 files | 30-min only. Rebuild 15-min from `sessions/*.csv` if their timestamps allow (unverified). |
| ChargePlace Scotland, https://doi.org/10.5281/zenodo.19645933 | Open | CC BY 4.0 | Sessions 2022 to 2025, charge point metadata, weather; 6 zips, about 355 MB | Derive from sessions. Field list unverified (zips not opened). |
| India station API | Open, no key | see 2.3 | Static directory | Static features only; no target. |
| NASA POWER, https://power.larc.nasa.gov/docs/services/api/temporal/hourly/ | Open, live call worked | Free; cite per https://power.larc.nasa.gov/docs/referencing/ | Hourly weather | Feature only. Default time is Local Solar Time, not IST: request `time-standard=UTC` and convert. |
| PVGIS, https://re.jrc.ec.europa.eu/api/v5_3/seriescalc | Open, live call worked for India (2023) | Reuse terms unverified | Hourly irradiance and PV (ERA5 in test) | Feature only. Limit 30 calls/s per IP. Historical, so check year coverage. |
| ACN-Data, https://ev.caltech.edu/dataset | Account and token | Research/education use; no open licence seen | connectionTime, disconnectTime, doneChargingTime, kWhDelivered, chargingCurrent, pilotSignal, siteID | Good for method work. Current needs an assumed voltage to give kW. US workplace behaviour. |

Field notes:
- Beijing: `station_id` per the paper; other names are those used in `code.ipynb`, which predates the current parquet upload (the released schema is only a figure in the paper). Confirm after download: charge_start_time, charge_end_time, total_elec_kwh, total_elec_money, total_service_money, charging_gun_num, dc_charging_gun_num, station_total_power_kw, construction_site, grid_x, grid_y.
  - Files: https://ndownloader.figshare.com/files/65342043 (stations, 151 KB), .../65342046 (Jan, 58 MB), .../65342049 (Jul, 190 MB).
- Jiaxing (paper Table 4): User ID, Charging Post ID, order creation, start, end and payment times, Transaction Power (kWh), costs, end cause, temperature, humidity, precipitation, location category. How posts map to the 13 stations is unverified.
  - File: https://ndownloader.figshare.com/files/52886138 (`Dataset.zip`, 14.9 MB).
- Korea file: https://ndownloader.figshare.com/files/39952252 (`ChargingRecords.csv`, 7.6 MB; record 22495141).

## 5. Recommendations

1. Primary training set: Jiaxing (long history) or MP-EVData (ready-made 15-min). Both are derived from sessions and Chinese.
2. State in the project docs that the target is session-derived average kW, and use one aggregation rule across all datasets.
3. Drop or model separately MP-EVData A7/A8; hold A9 until its unit is confirmed.
4. For India, use station lists and weather as features only. No Indian ground truth means India accuracy cannot be validated yet.
5. Ask IIT Hyderabad for raw meter data as the India hold-out.

## 6. Limitations
- Licences and fields come from record pages, papers and code, not from opened data files.
- From this machine, Python calls to PMC and the EU JRC failed TLS verification ("self-signed certificate in certificate chain" / missing issuer). The browser pane reached PVGIS. A project pipeline may hit the same error; fix the trust store, do not disable verification.
- Search coverage was limited; Dundee, Perth, Palo Alto, ElaadNL, KEPCO and Urban EV benchmarks were not examined.
