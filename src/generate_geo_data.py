"""Generate hotel_booking_geo_experiment.csv — a geo-experiment dataset in the
standard Google geo-test / Time-Based-Regression (TBR) format.

This is a *faithful synthetic reconstruction* (the original Business Science course
file is members-only). A known +12% lift is injected into treatment geos during the
test period, so downstream TBR analysis has a ground truth to recover.

Columns (one row per geo per day):
  date        daily calendar date
  geo         geographic market id (city/region)
  assignment  'control' or 'treatment'  (geo-level randomization)
  period      'pre' (baseline) or 'test' (campaign live in treatment geos)
  spend       marketing spend (0 except treatment geos in the test period)
  bookings    KPI / response — daily hotel bookings in that geo
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DEST = DATA / "hotel_booking_geo_experiment.csv"

N_GEOS, N_PRE, N_TEST = 40, 60, 30
TRUE_LIFT, DAILY_SPEND = 0.12, 500.0


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-01-01", periods=N_PRE + N_TEST, freq="D")
    period = np.where(np.arange(len(dates)) < N_PRE, "pre", "test")

    geos = [f"geo_{i:02d}" for i in range(1, N_GEOS + 1)]
    base_level = rng.uniform(50, 200, N_GEOS)
    assignment = np.where(np.arange(N_GEOS) % 2 == 0, "treatment", "control")  # 20/20

    dow = dates.dayofweek.values
    weekly = 1.0 + 0.25 * np.isin(dow, [4, 5]).astype(float)   # Fri/Sat busier
    trend = 1.0 + 0.001 * np.arange(len(dates))                # slow upward trend

    rows = []
    for gi, geo in enumerate(geos):
        grp = assignment[gi]
        mean = base_level[gi] * weekly * trend
        lift = np.where((period == "test") & (grp == "treatment"), 1 + TRUE_LIFT, 1.0)
        bookings = rng.poisson(mean * lift)
        spend = np.where((period == "test") & (grp == "treatment"), DAILY_SPEND, 0.0)
        for di, d in enumerate(dates):
            rows.append((d.date(), geo, grp, period[di], spend[di], int(bookings[di])))

    return pd.DataFrame(rows, columns=["date", "geo", "assignment", "period", "spend", "bookings"])


def ensure_geo_data() -> Path:
    DATA.mkdir(exist_ok=True)
    if not DEST.exists():
        generate().to_csv(DEST, index=False)
        print(f"wrote {DEST}")
    return DEST


if __name__ == "__main__":
    df = generate()
    DATA.mkdir(exist_ok=True)
    df.to_csv(DEST, index=False)
    print("wrote", DEST, "| shape:", df.shape)
    print(df.groupby(["assignment", "period"]).bookings.mean().round(1))
