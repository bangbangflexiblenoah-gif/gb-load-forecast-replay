"""Learned models, and how much each kind of information is worth.

    python scripts/run_learned.py              tune on July-December 2024, report 2025
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gbload.backtest import align_baselines, score  # noqa: E402
from gbload.data import load_demand, load_neso_forecast  # noqa: E402
from gbload.learned import GROUPS, forecast, make_features  # noqa: E402
from gbload.models import MODELS  # noqa: E402

PERIODS = {"dev_2024H2": ("2024-07-01", "2024-12-31"), "test_2025": ("2025-01-01", "2025-12-31")}


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    periods, years = dict(PERIODS), (2023, 2024, 2025)
    demand = load_demand(years)
    f = make_features(demand).merge(load_neso_forecast(), on=["date", "period"],
                                    how="left", validate="one_to_one")
    scores, steps, differences = [], [], []
    for name, (a, b) in periods.items():
        r = f[f["date"].between(a, b)].copy()
        cols = []
        for label, group in GROUPS.items():
            cols += group
            r[label] = forecast(f, a, b, "ridge", cols)
        r["ridge"] = r[label]
        r["trees"] = forecast(f, a, b, "trees")
        r["average"] = (r["ridge"] + r["trees"]) / 2
        # Missing local clock slots are filled differently for training. Do not score those
        # feature values as if they were forecasts from the standalone benchmark models.
        r = align_baselines(demand, r)
        names = [*MODELS, "ridge", "trees", "average", "neso_mw"]
        r = r.dropna(subset=names)
        for model in MODELS:
            feature = r["feature_" + model]
            changed = r[model] != feature
            rows = r.loc[changed, ["date", "period", "utc", "slot"]].copy()
            rows["model"] = model
            rows["feature_mw"] = feature[changed]
            rows["baseline_mw"] = r.loc[changed, model]
            differences.append(rows)
        s = score(r, names)
        s.insert(0, "half_hours", len(r))
        scores.append(pd.concat({name: s}, names=["period", "model"]))
        steps.append(score(r, list(GROUPS))["mae"].rename(name))
        if name != "dev_2024H2":
            e = pd.DataFrame({c: (r[c] - r["mw"]).abs() for c in names})
            e.groupby(r["date"].dt.month).mean().to_csv(ROOT / "results" / f"learned_monthly_{name}.csv", float_format="%.0f", lineterminator="\n")
            d = e.groupby(r["date"]).mean()
            d.nlargest(10, "average").to_csv(ROOT / "results" / f"learned_worst_days_{name}.csv", float_format="%.0f", lineterminator="\n")
            print(name, "days on which the average beats NESO:", int((d["average"] < d["neso_mw"]).sum()), "of", len(d))
    out, steps = pd.concat(scores), pd.concat(steps, axis=1)
    pd.concat(differences).sort_values(["utc", "model"]).to_csv(
        ROOT / "results" / "baseline_alignment.csv", index=False, lineterminator="\n")
    out.to_csv(ROOT / "results" / "learned_scores.csv", float_format="%.1f", lineterminator="\n")
    steps.to_csv(ROOT / "results" / "value_of_information.csv", float_format="%.0f", lineterminator="\n")
    print(out.round(1).to_string(), "\n\nMAE as information is added (ridge)\n", steps.round(0).to_string())


if __name__ == "__main__":
    main()
