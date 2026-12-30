"""Rolling day-ahead backtest and scores."""
from __future__ import annotations

import pandas as pd

from .data import by_slot
from .models import MODELS

INFO_GAP = pd.Timedelta(days=2)      # newest complete day a forecaster has on the morning before


def run(demand: pd.DataFrame, start: str, end: str, models=None) -> pd.DataFrame:
    """Forecast every day from start to end. Returns the demand rows plus one column per model."""
    table = by_slot(demand)
    out = demand[demand["date"].between(start, end)].copy()
    for name, model in (models or MODELS).items():
        preds = {}
        for day in out["date"].unique():
            preds[day] = model(table.loc[:day - INFO_GAP], day)
        out[name] = [preds[d][s] for d, s in zip(out["date"], out["slot"])]
    return out


def align_baselines(demand: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach the standalone benchmarks after prediction. Retain the original inputs for auditing.

    A wall-clock slot can occur twice. Date and period identify a single physical half hour.
    """
    keys = ["date", "period"]
    baseline = run(demand, predictions["date"].min(), predictions["date"].max())
    renamed = predictions.rename(columns={name: f"feature_{name}" for name in MODELS})
    return renamed.merge(baseline[keys + list(MODELS)], on=keys, how="left", validate="one_to_one")


def score(result: pd.DataFrame, columns) -> pd.DataFrame:
    """MAE, bias (forecast - actual), MAPE, and the error of the daily peak height. MW unless marked."""
    rows = {}
    peak = result.groupby("date")["mw"].max()
    for c in columns:
        e = result[c] - result["mw"]
        rows[c] = {"mae": e.abs().mean(), "bias": e.mean(), "mape_pct": 100 * (e.abs() / result["mw"]).mean(),
                   "peak_mae": (result.groupby("date")[c].max() - peak).abs().mean()}
    return pd.DataFrame(rows).T
