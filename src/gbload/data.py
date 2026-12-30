"""Load the NESO files and put every half hour on two clocks: UTC, and the UK wall clock.

A settlement day has 48 half hours, except 46 in March and 50 in October when the clocks change.
`period` counts from local midnight, so the UTC time is local midnight (in UTC) + (period - 1) * 30 min.
`slot` is the wall-clock half hour, 0 = 00:00 ... 47 = 23:30. People follow the wall clock, so
"same time last week" compares slots, not periods.
"""
from __future__ import annotations

import pathlib

import pandas as pd

RAW = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"
YEARS = (2023, 2024, 2025)


def add_clocks(df: pd.DataFrame) -> pd.DataFrame:
    """Needs columns `date` (midnight, no time zone) and `period`; adds `utc` and `slot`."""
    df = df.copy()
    midnight = df["date"].dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    df["utc"] = midnight + pd.to_timedelta((df["period"] - 1) * 30, unit="min")
    local = df["utc"].dt.tz_convert("Europe/London")
    df["slot"] = local.dt.hour * 2 + local.dt.minute // 30
    return df


def load_demand(years=YEARS) -> pd.DataFrame:
    """National Demand (ND, MW), one row per half hour."""
    parts = [pd.read_csv(RAW / f"{y}.csv", usecols=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND"]) for y in years]
    df = pd.concat(parts, ignore_index=True)
    df.columns = ["date", "period", "mw"]
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    return add_clocks(df).sort_values("utc", ignore_index=True)


def load_neso_forecast() -> pd.DataFrame:
    """NESO's own day-ahead forecast. `published` is always on the day before.

    Kept from 2023. In the file, the clock-change days 2021-10-31 and 2022-10-30 repeat some
    period numbers, so their half hours cannot be matched safely.
    """
    df = pd.read_csv(RAW / "neso_day_ahead.csv", encoding="utf-8-sig",
                     usecols=["Date", "Settlement_Period", "Demand_Forecast", "Publish_Datetime"])
    df.columns = ["date", "period", "neso_mw", "published"]
    df["date"] = pd.to_datetime(df["date"])
    df["published"] = pd.to_datetime(df["published"]).dt.tz_localize(None)
    return df[df["date"] >= "2023-01-01"].reset_index(drop=True)


def by_slot(demand: pd.DataFrame) -> pd.DataFrame:
    """Table with one row per day and 48 columns (slots).

    March clock change: two slots do not exist, so they are NaN.
    October clock change: two slots happen twice, so they hold the average.
    """
    return demand.pivot_table(index="date", columns="slot", values="mw", aggfunc="mean").reindex(columns=range(48))
