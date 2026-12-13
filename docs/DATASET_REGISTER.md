# Dataset register

Checked 13 December 2026. Sources and quotes are in
[the research report](../reports/dataset_research_report.md). "Unverified" means
nobody opened the file or page needed to confirm it.

## Used

| Dataset | Region, period | Fields used | Licence | Use | Limits |
|---|---|---|---|---|---|
| [MP-EVData](https://doi.org/10.6084/m9.figshare.29882366) | Shanghai, 10 stations, 2024 | 15-minute `power` for A1-A6, A9, A10 | CC BY 4.0 per publisher paper and web page (API licence field empty) | Training and evaluation | kW is **computed from sessions** (energy spread evenly over plug-in time), not metered. A7/A8 are swap counts and excluded. A10 starts 27 Sep 2024. 1 Jan 2025 holds only the tail of 2024 sessions and is excluded. |
| [MP-EVData sessions](https://doi.org/10.6084/m9.figshare.29882366), `charging session.xlsx` | Same stations, 2024 | Connect time, disconnect time, energy | As above | History as known at issue time | MD5 checked; session times assumed station-local |
| [OCM export](https://github.com/openchargemap/ocm-export) | India, snapshot 22 Apr 2026 | 1,872 station records | All records are provider 1, "Open Charge Map Contributors", CC BY 4.0. Show attribution. | Station registry only | No usage or load data; manual, possibly incomplete snapshot |

## Studied, not used by the final model

| Dataset | Region, period | Data | Licence | Why not used |
|---|---|---|---|---|
| [Jiaxing](https://api.figshare.com/v2/articles/28182251) | China, about 2 years, 13 stations | 441,077 sessions | CC BY 4.0 (web page) | Best candidate for a second derived-load source; needs session-to-interval construction and a post-to-station check |
| [Beijing](https://api.figshare.com/v2/articles/31952289) | China, Jan and Jul 2025 | 8.5 M sessions, 8,553 stations | CC BY 4.0 (web page) | Two separate months; large; one 328 MWh, 7-second record noted earlier |
| [GridCharge](https://huggingface.co/datasets/djordjebatic/GridCharge) | Scotland | Sessions and 30-minute series | CC BY 4.0 | 30-minute, derived. Shares events with ChargePlaceScotland, so the two are not independent |
| [ChargePlaceScotland](https://doi.org/10.5281/zenodo.19645933) | Scotland, 2022-2025 | Sessions | CC BY 4.0 | Sessions only |
| [IEEE listing](https://ieee-pes-data-sharing.org/datasets/detail/c903145b-3ba7-4fd3-ac1b-7727abf79e73) | Korea per listing; the CSV itself gives no location | 72,856 sessions | CC BY 4.0 (listing) | Sessions only |
| [ACN-Data](https://ev.caltech.edu/dataset) | US workplaces | Measured charging current | Registration; education and research only | No account or token |
| [India station API](https://ev-charging-stations-api.vercel.app/) | India, BEE snapshot 26 Oct 2025 | Directory, about 29,000 stations | No data licence published | Third party; no load; identities not matched to OCM |
| NASA POWER, PVGIS | Global, hourly | Weather, modelled solar | Free with citation / unverified | Not charging load; forecast-time weather not available in history |
| [IIT Hyderabad study](https://github.com/adhiksuresh/ev-charging-station-analytics) | India, March 2023, 4 stations | Smart-meter data; only daily and hourly totals public | Repo MIT; raw data on request | Interval data not public |

The publisher's synthetic-data generator code for MP-EVData was not run.

## Raw files

Raw files live in `data/raw/` (git-ignored, never edited). The MP-EVData
workbook is checked against Figshare's MD5
`dd37b02f418562d04779ac53bdfa9131`. The OCM export revision is recorded in
`artifacts/final/station_sync.json`.
