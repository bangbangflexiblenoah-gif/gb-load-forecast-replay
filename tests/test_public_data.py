import csv
import pandas as pd
import hashlib
import json
from pathlib import Path

from gbload.data import YEARS, load_demand
from gbload.learned import load_weather

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_public_manifest_and_cutoff():
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf8"))
    fields = {f"{y}.csv": "SETTLEMENT_DATE" for y in (2023, 2024, 2025)}
    fields.update(
        {
            "weather_forecast_48h.csv": "utc",
            "neso_day_ahead.csv": "Date",
            "bank_holidays_england_wales.csv": "date",
        }
    )
    assert set(fields) == set(manifest) == {p.name for p in RAW.glob("*.csv")}
    for filename, key in fields.items():
        file = RAW / filename
        assert (
            hashlib.sha256(file.read_bytes()).hexdigest()
            == manifest[filename]["sha256"]
        )
        with file.open(encoding="utf-8-sig", newline="") as f:
            dates = [row[key] for row in csv.DictReader(f)]
        years = set(pd.to_datetime(dates, format="mixed").year)
        expected = {int(filename[:4])} if key == "SETTLEMENT_DATE" else set(YEARS)
        assert years and years <= expected


def test_last_weather_feature_and_target_alignment():
    assert YEARS == (2023, 2024, 2025)
    demand = load_demand()
    assert len(demand) == 52608
    w = load_weather()
    assert w.index[-1] == demand.utc.iloc[-1]
    assert w.iloc[-1].equals(w.iloc[-2])
