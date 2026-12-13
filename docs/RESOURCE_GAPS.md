# Resource gaps

## 1. Measured interval load from Indian stations (blocks everything Indian)

* **Missing:** per-station 15-minute power or interval energy from India.
* **Matters:** there is nothing to train or check an Indian forecast against.
* **Blocks:** every Indian station forecast and every Indian, state or city total.
* **Possible sources:** charge-point operators (from OCPP meter values), DISCOM
  smart meters at charging sites, IIT Hyderabad Smart Grid Lab (4 stations,
  March 2023).
* **Fields needed:** station ID, timestamp with offset, average kW or interval
  kWh, meter fault flags. At least several months per station; more stations
  from several states to test generalisation.
* **Access:** restricted or on request. No public source was found (limited search).

## 2. Verified station identity mapping

* **Missing:** a documented link from a provider's station ID to an OCM ID.
* **Matters:** without it a history cannot be attached to a registry station.
* **Blocks:** `forecast_available` for any `evos-in-*` station.
* **Source and fields:** the data provider's station list with address and OCM
  ID or other written confirmation. **Access:** unknown.

## 3. Real-time or recent telemetry

* **Missing:** the last seven days of load at prediction time.
* **Matters:** every forecast needs 672 recent intervals.
* **Blocks:** live forecasting. **Source:** operator OCPP/meter feeds.
  **Access:** restricted.

## 4. Metered data of any kind for validation

* **Missing:** a multi-station metered 15-minute public-charging dataset.
* **Matters:** MP-EVData's kW is computed from sessions and assumes constant
  power. The published values depend on each session's end, so the history had
  to be rebuilt with an assumed power for cars still connected. The targets keep
  the publisher's placement of energy. A meter would remove both assumptions.
* **Blocks:** operational approval.
* **Possible sources:** ACN-Data (measured current, US workplaces; registration
  required), operators. **Access:** registration or restricted.

## 5. Complete and current Indian station directory

* **Missing:** confirmation that the registry covers all stations. It holds
  1,872; a third-party BEE snapshot lists about 29,000.
* **Matters:** coverage percentages are relative to the registry, not to India.
* **Blocks:** any "all India" claim.
* **Source:** the OCM API (free key, registration required) for a newer sync;
  BEE for an official list. **Fields:** ID, coordinates, connectors, status,
  update date. **Access:** registration / unknown.
* **Note:** an OCM credential that was once exposed must be revoked and replaced
  before API use. No key was used in this build.

## 6. Source time zone and licence metadata

* MP-EVData declares no time zone; clock times are used as station-local.
* Figshare's API returns an empty licence field although the paper and web page
  state CC BY 4.0. Confirm before redistributing data. This repository does not
  declare its own software licence.
