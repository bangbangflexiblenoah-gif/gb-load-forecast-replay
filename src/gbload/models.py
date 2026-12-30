"""Forecast models. A model is a function (history, day) -> 48 numbers in MW, one per slot.

`history` is the by_slot table cut off two days before `day`, because the forecast is made in the
morning of the day before, when that day is not finished yet. The backtest does the cutting, so a
model cannot see the future by accident.

To add your own model: write a function here and put it in MODELS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _weeks_back(history: pd.DataFrame, day: pd.Timestamp, weeks) -> np.ndarray:
    days = [day - pd.Timedelta(weeks=w) for w in weeks]
    return history.reindex(days).to_numpy()


def last_week(history: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
    """Same weekday and time, one week ago. If that slot did not exist, two weeks ago."""
    one, two = _weeks_back(history, day, (1, 2))
    return np.where(np.isnan(one), two, one)


def median_4_weeks(history: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
    """Median of the same weekday and time over the last four weeks."""
    return np.nanmedian(_weeks_back(history, day, (1, 2, 3, 4)), axis=0)


MODELS = {"last_week": last_week, "median_4_weeks": median_4_weeks}
