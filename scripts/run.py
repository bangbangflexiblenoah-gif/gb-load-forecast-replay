"""Backtest every model in MODELS and compare with NESO's own forecast.

    python scripts/run.py              2024 (choose and tune here) and 2025 (held out)
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gbload.backtest import run, score  # noqa: E402
from gbload.data import load_demand, load_neso_forecast  # noqa: E402
from gbload.models import MODELS  # noqa: E402

PERIODS = {"dev_2024": ("2024-01-01", "2024-12-31"), "test_2025": ("2025-01-01", "2025-12-31")}


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    periods = dict(PERIODS)
    years = (2023, 2024, 2025)
    demand, neso = load_demand(years), load_neso_forecast()
    cols = [*MODELS, "neso_mw"]
    tables = []
    for name, (a, b) in periods.items():
        res = run(demand, a, b).merge(neso, on=["date", "period"], how="left", validate="one_to_one")
        res = res.dropna(subset=cols)                      # same half hours for everyone
        t = score(res, cols)
        t.insert(0, "half_hours", len(res))
        tables.append(pd.concat({name: t}, names=["period", "model"]))
        month = res["date"].dt.month
        monthly = pd.DataFrame({c: (res[c] - res["mw"]).abs().groupby(month).mean() for c in cols})
        monthly.to_csv(ROOT / "results" / f"monthly_{name}.csv", float_format="%.0f", lineterminator="\n")
        day = pd.DataFrame({c: (res[c] - res["mw"]).abs().groupby(res["date"]).mean() for c in cols})
        day.nlargest(10, "median_4_weeks").to_csv(ROOT / "results" / f"worst_days_{name}.csv", float_format="%.0f", lineterminator="\n")
        ax = monthly.plot(figsize=(8, 4), marker="o", ylabel="MAE (MW)", xlabel="Month", title=f"Day-ahead error by month, {name[-4:]}")
        ax.set_ylim(0)
        ax.figure.tight_layout()
        ax.figure.savefig(ROOT / "results" / f"monthly_{name}.png", dpi=150)
        plt.close(ax.figure)
    out = pd.concat(tables)
    out.to_csv(ROOT / "results" / "scores.csv", float_format="%.1f", lineterminator="\n")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
