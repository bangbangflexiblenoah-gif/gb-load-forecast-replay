# Frozen inputs

The [manifest](data/raw/manifest.json) records the SHA-256 of each distributed CSV. All files cover subsets of 2023–2025. Run the tests to check the hashes and date boundaries. Updated source files may differ.

- Supported by National Energy SO Open Data. [NESO historic demand](https://www.neso.energy/data-portal/historic-demand-data) provides the three original annual CSVs. The target is ND in MW. [NESO day-ahead performance](https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance) was restricted to date, period, forecast and publication time. Both are used under the [NESO Open Licence](https://www.neso.energy/data-portal/neso-open-licence).
- Weather from [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). GFS Seamless at nominal previous_day2, equal city weights for London, Birmingham, Manchester, Leeds, Bristol and Glasgow. The distributed snapshot contains the UTC hourly mean of temperature (°C), 10 m wind speed (km/h) and shortwave radiation (W/m²), rounded to two decimals and cropped to the stated period. The code interpolates between hours and carries the last forecast forward one half-hour.
- England and Wales [bank holidays](https://www.gov.uk/bank-holidays.json) were filtered to the replay years. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

Sources do not endorse this project. The MIT licence applies to project code. The daily-hour weather archive and demand snapshots cannot establish the publication time or revision history of each observation.
