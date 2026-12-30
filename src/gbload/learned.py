"""Models that learn from weather forecasts, holidays and recent demand.

Every row is one half hour of day D. Demand columns stop at D-2, and weather columns are the forecast
at nominal lead 48 h. Models are refitted monthly with final demand through D-2.
Availability of those vintages is assumed, not observed.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import RAW, by_slot

DEMAND = ["last_week", "median_4_weeks", "two_days_ago", "level_change"]
CALENDAR = ["saturday", "sunday", "monday", "season_sin", "season_cos"]
HOLIDAY = ["holiday", "holiday_last_week", "after_holiday", "christmas_break"]
TEMPERATURE = ["cold", "warm", "cold_last_week", "warm_last_week"]
WIND_SUN = ["wind", "wind_last_week", "sun", "sun_last_week"]
GROUPS = {"recent demand": DEMAND, "+ calendar": CALENDAR, "+ holidays": HOLIDAY,
          "+ temperature": TEMPERATURE, "+ wind and sun": WIND_SUN}
ALL = [c for g in GROUPS.values() for c in g]


def load_weather() -> pd.DataFrame:
    w = pd.read_csv(RAW / "weather_forecast_48h.csv", parse_dates=["utc"]).set_index("utc").tz_localize("UTC")
    # Buildings react slowly, so use a trailing 24-hour mean next to the hour itself.
    slow = w["temp_c"].rolling(24, min_periods=24).mean()
    felt = 0.5 * w["temp_c"] + 0.5 * slow
    out = pd.DataFrame({"cold": (15.5 - felt).clip(lower=0), "warm": (felt - 18).clip(lower=0),
                        "wind": w["wind_kmh"], "sun": w["sun_wm2"]})
    half = out.resample("30min").interpolate()
    # Close the public snapshot at 23:30 using only the final 23:00 forecast.
    half.loc[half.index[-1] + pd.Timedelta(minutes=30)] = half.iloc[-1]
    return half


def make_features(demand: pd.DataFrame) -> pd.DataFrame:
    """demand: rows with date, period, utc, slot, mw. mw of a day is never used in that day's own features."""
    table = by_slot(demand).ffill(axis=1)
    f = demand[["date", "period", "utc", "slot", "mw"]].copy()

    def back(days):
        idx = table.index.get_indexer(f["date"] - pd.Timedelta(days=days))
        v = table.to_numpy()[idx, f["slot"]]
        return np.where(idx < 0, np.nan, v)

    f["last_week"] = back(7)
    f["median_4_weeks"] = np.median([back(7 * k) for k in (1, 2, 3, 4)], axis=0)
    f["two_days_ago"] = back(2)
    daily = table.mean(axis=1)
    recent = daily.rolling(7).mean()                     # last 7 complete days against the 7 before
    f["level_change"] = f["date"].map((recent - recent.shift(7)).shift(2, freq="D"))

    dow, doy = f["date"].dt.day_of_week, f["date"].dt.day_of_year
    f["monday"], f["saturday"], f["sunday"] = (dow == 0) * 1.0, (dow == 5) * 1.0, (dow == 6) * 1.0
    f["season_sin"], f["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    hol = set(pd.to_datetime(pd.read_csv(RAW / "bank_holidays_england_wales.csv")["date"]))
    for name, shift in (("holiday", 0), ("holiday_last_week", 7), ("after_holiday", 1)):
        f[name] = (f["date"] - pd.Timedelta(days=shift)).isin(hol) * 1.0
    md = f["date"].dt.month * 100 + f["date"].dt.day
    f["christmas_break"] = ((md >= 1224) | (md <= 101)) * 1.0

    w = load_weather()
    now = w.reindex(f["utc"])
    week = w.reindex(f["utc"] - pd.Timedelta(days=7))
    for c in ("cold", "warm", "wind", "sun"):
        f[c], f[f"{c}_last_week"] = now[c].to_numpy(), week[c].to_numpy()
    return f


def _ridge(train, test, cols, alpha=3.0):
    """One linear model for each of the 48 slots."""
    out = pd.Series(index=test.index, dtype=float)
    for s, part in test.groupby("slot"):
        tr = train[train["slot"] == s]
        out[part.index] = make_pipeline(StandardScaler(), Ridge(alpha)).fit(tr[cols], tr["mw"]).predict(part[cols])
    return out


def _trees(train, test, cols):
    """One boosted-tree model for all slots. It learns the change from last week, because trees cannot extrapolate."""
    c = cols + ["slot"]
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=60, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.7, random_state=0, n_jobs=4, verbose=-1)
    m.fit(train[c], train["mw"] - train["last_week"])
    return pd.Series(m.predict(test[c]), index=test.index) + test["last_week"]


KINDS = {"ridge": _ridge, "trees": _trees}


def forecast(features: pd.DataFrame, start: str, end: str, kind: str, cols=ALL) -> pd.Series:
    """Walk forward month by month. Returns one forecast per row between start and end."""
    ready = features.dropna(subset=ALL)
    parts = []
    test = ready[ready["date"].between(start, end)]
    for month, block in test.groupby(test["date"].dt.to_period("M")):
        first = block["date"].min()
        train = ready[ready["date"] <= first - pd.Timedelta(days=2)]
        parts.append(KINDS[kind](train, block, list(cols)))
    return pd.concat(parts)
