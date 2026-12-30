# GB load forecast replay

Which day-ahead demand model would you choose using only the second half of 2024? Boosted trees won then. Ridge made smaller errors in 2025. This replay preserves the original choice and shows how the ranking changed.

[中文说明](GUIDE.zh-CN.md) · [Reproduce the results](#run) · [Data and attribution](DATA.md) · [Battery dispatch study](https://github.com/bangbangflexiblenoah-gif/gb-forecast-storage-lab)

## Results

Mean absolute error in MW on common half-hours from [the learned-model comparison](results/learned_scores.csv). Each target is GB National Demand. Both clock changes are included.

|Forecast|July–December 2024|2025|
|---|---:|---:|
|Same slot last week|1,832.7|2,177.8|
|Same-slot four-week median|1,901.6|2,116.1|
|Ridge per half hour|1,515.5|1,063.4|
|Boosted trees|1,197.2|1,380.4|
|Equal-weight average|1,214.1|1,116.0|
|NESO day-ahead forecast|593.1|678.7|

The development winner reduced 2025 error by approximately 35% relative to the four-week median. Changing the winner after looking at 2025 would overstate model selection performance. The weather archive begins in January 2024, so limited winter training history is one possible explanation. The experiment does not identify a cause. NESO has a different information set.

## Run

From a new checkout with Python 3.12, install the pinned packages in an isolated environment. Use the activated environment for these commands. All observations are bundled. No network is needed after installation.

~~~sh
python -m pip install -r requirements.txt
python scripts/run.py
python scripts/run_learned.py
python -m pytest -q
~~~

The scripts regenerate tables and figures in results/. Use a separate checkout to preserve the originals. The [standalone scores](results/scores.csv) cover **all** of 2024 for development. The learned models use only July–December in 2024. Both use the same 17,520 evaluation rows in 2025. The [alignment table](results/baseline_alignment.csv) shows when a training feature and the separately scored baseline differ after a spring clock change.

## Method and boundaries

- Use Europe/London wall-clock slots to compare weeks. Join by delivery date and settlement period to keep repeated autumn times distinct. The weekly model falls back to two weeks back for missing spring slots. The median uses available weeks.
- The feature cutoff is D−2. The learned models refit each month. The [feature comparison](results/value_of_information.csv) adds calendar, holidays, temperature, wind and sunshine to recent demand.
- The [NESO historic catalogue](https://www.neso.energy/data-portal/historic-demand-data) describes a 21-day lag and possible revisions. This is a retrospective **fast-feedback assumption** using final observations. Historical availability is unverified. The linked dispatch experiment separately evaluates a D+23 rule with older load inputs.
- Archived weather has a nominal 48-hour lead without publication timestamps per run. For the last half-hour the last hourly forecast is carried forward. No later observations enter the snapshot. The operator comparison checks the publication day only.
- Scores are for research. They are sensitive to seasonal coverage, software versions and the information set. The dates have already been examined. This release contains no later evaluation year.

Code by Yinuo Huang with AI assistance, under MIT. Data retain their source licences. Supported by National Energy SO Open Data.
