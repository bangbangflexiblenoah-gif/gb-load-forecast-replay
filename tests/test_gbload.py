from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gbload.backtest import align_baselines, run, score
from gbload.data import add_clocks, by_slot, load_demand, load_neso_forecast
from gbload.models import last_week, median_4_weeks


@pytest.fixture(scope="module")
def demand():
    return load_demand((2023, 2024))


def test_clock_change_days():
    rows = [(d, p) for d, n in (("2024-03-31", 46), ("2024-10-27", 50)) for p in range(1, n + 1)]
    df = pd.DataFrame(rows, columns=["date", "period"])
    df["date"] = pd.to_datetime(df["date"])
    df = add_clocks(df)
    march, october = (g for _, g in df.groupby("date"))
    assert march["utc"].iloc[0] == pd.Timestamp("2024-03-31 00:00", tz="UTC")
    assert set(range(48)) - set(march["slot"]) == {2, 3}                       # 01:00 and 01:30 never happen
    assert october["utc"].iloc[0] == pd.Timestamp("2024-10-26 23:00", tz="UTC")
    assert october["slot"].value_counts().loc[[2, 3]].tolist() == [2, 2]       # 01:00 and 01:30 happen twice


def test_half_hours_are_continuous(demand):
    assert (demand["utc"].diff().dropna() == pd.Timedelta(minutes=30)).all()


def test_models_on_a_hand_made_table():
    days = pd.date_range("2024-01-01", periods=28)
    table = pd.DataFrame(np.repeat([[10.0], [20.0], [60.0], [30.0]], 7, axis=0).repeat(48, axis=1), index=days)
    day = pd.Timestamp("2024-01-29")
    assert (last_week(table, day) == 30).all()
    assert (median_4_weeks(table, day) == 25).all()                            # median of 10, 20, 30, 60


def test_changing_the_future_changes_nothing(demand):
    """Overwrite everything from the day before delivery: the forecast must stay the same."""
    a = run(demand, "2024-03-10", "2024-03-10")
    spoiled = demand.copy()
    spoiled.loc[spoiled["date"] >= "2024-03-09", "mw"] = 1e6
    b = run(spoiled, "2024-03-10", "2024-03-10")
    for m in ("last_week", "median_4_weeks"):
        np.testing.assert_array_equal(a[m], b[m])


def test_model_never_receives_late_days(demand):
    seen = []

    def spy(history, day):
        seen.append((day - history.index.max()).days)
        return np.zeros(48)
    run(demand, "2024-05-01", "2024-05-05", {"spy": spy})
    assert seen == [2] * 5


def test_score_by_hand():
    r = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"] * 2), "mw": [100.0, 200.0], "m": [110.0, 180.0]})
    s = score(r, ["m"]).loc["m"]
    assert (s["mae"], s["bias"], s["peak_mae"]) == (15, -5, 20)
    assert s["mape_pct"] == pytest.approx(10)


def test_neso_forecast_was_published_the_day_before():
    n = load_neso_forecast()
    assert (n["published"].dt.normalize() == n["date"] - pd.Timedelta(days=1)).all()
    assert not n.duplicated(["date", "period"]).any()


def test_by_slot_handles_the_short_day(demand):
    t = by_slot(demand)
    assert t.loc["2024-03-31"].isna().sum() == 2 and t.loc["2024-04-01"].isna().sum() == 0


def test_learned_features_ignore_late_demand():
    from gbload.learned import ALL, make_features
    d = load_demand((2023, 2024))
    day = pd.Timestamp("2024-11-20")
    spoiled = d.copy()
    spoiled.loc[spoiled["date"] >= day - pd.Timedelta(days=1), "mw"] = 1e6
    a, b = (x[x["date"] == day][ALL] for x in (make_features(d), make_features(spoiled)))
    pd.testing.assert_frame_equal(a, b)
    assert a.notna().all().all() and len(a) == 48


def test_learned_forecast_never_trains_on_late_demand():
    from gbload.learned import forecast, make_features
    d = load_demand((2023, 2024))
    d = d[d["date"] <= "2024-06-02"]
    spoiled = d.copy()
    spoiled.loc[spoiled["date"] >= "2024-05-31", "mw"] = 1e6
    a, b = (forecast(make_features(x), "2024-06-01", "2024-06-01", "ridge") for x in (d, spoiled))
    pd.testing.assert_series_equal(a, b)


def test_benchmark_alignment_keeps_training_inputs_separate():
    # The missing 01:00 on 31 March must not turn 00:30 into a weekly benchmark.
    days = pd.date_range("2024-03-10", "2024-04-07")
    rows = [(day, p) for day in days for p in range(1, 47 if day.day == 31 else 49)]
    demand = add_clocks(pd.DataFrame(rows, columns=["date", "period"]))
    demand["mw"] = 1200.0
    for day, value in [("2024-03-10", 300), ("2024-03-17", 100), ("2024-03-24", 200)]:
        demand.loc[(demand["date"] == day) & (demand["slot"] == 2), "mw"] = value
    pred = demand[(demand["date"] == "2024-04-07") & (demand["slot"] == 2)].copy()
    pred["last_week"], pred["median_4_weeks"], pred["trees"] = 1200, 250, 134
    row = align_baselines(demand, pred).iloc[0]
    assert (row.last_week, row.median_4_weeks) == (200, 200)
    assert (row.feature_last_week, row.feature_median_4_weeks, row.trees) == (1200, 250, 134)
    assert pred.iloc[0].last_week == 1200


def test_alignment_keeps_both_occurrences_of_the_autumn_clock_hour(demand):
    pred = demand[demand["date"] == "2024-10-27"].iloc[::-1].copy()
    pred["last_week"], pred["median_4_weeks"] = 0, 0
    aligned = align_baselines(demand, pred)
    assert aligned["period"].tolist() == list(range(50, 0, -1))
    assert aligned["utc"].is_unique
    assert aligned.loc[aligned["slot"] == 2, "last_week"].nunique() == 1
    with pytest.raises(pd.errors.MergeError):
        align_baselines(demand, pd.concat([pred, pred.iloc[:1]]))


def test_saved_benchmarks_match_for_the_same_2025_sample():
    # The development windows differ, so only compare the shared evaluation year.
    def published(filename):
        result = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / filename)
        shared = result[result["period"] == "test_2025"].set_index("model")
        return shared.loc[["last_week", "median_4_weeks", "neso_mw"]]

    pd.testing.assert_frame_equal(published("scores.csv"), published("learned_scores.csv"))
