"""Generate hotel_booking_geo_experiment.csv — reconstructed to match the Business
Science Learning Lab 89 geo-experiment dataset (the original course file is members-only).

Columns (one row per geo per day — a time series):
  date        daily calendar date
  geo         geographic market id (integer; think different cities)
  assignment  'control' (no ads) or 'treatment' (display ads)
  period      0 = pre-intervention (no ads yet) | 1 = experiment running (ads live)
  bookings    KPI / response — daily bookings in that geo
  cost        ad spend (0 for control and for the pre period; >0 for treated geos during the test)

Calibrated to reproduce the lab's headline numbers:
  experiment-period mean bookings ~ 718 (control) vs ~ 814 (treatment)
  average treatment effect ~ 96 ;  total cost ~ $50k ;  ROAS ~ 2.67
The geo base levels are heavily skewed (a few big-city geos), which reproduces the
wide confidence interval Matt shows (ATE 96, CI roughly [-2, 194], p ~ 0.05).
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DEST = DATA / "hotel_booking_geo_experiment.csv"

N_CONTROL, N_TREAT = 50, 50
LIFT = 0.134                 # ~+96 bookings on a ~718 base
COST_PER_GEO_DAY = 35.90     # 50 geos x 28 days x 35.90 ~ $50k
PRE_FACTOR = 0.78            # pre-period seasonally lower than the test window


def generate(seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    pre = pd.date_range("2015-01-06", "2015-02-15", freq="D")   # period 0
    exp = pd.date_range("2015-02-16", "2015-03-15", freq="D")   # period 1
    dates = pre.append(exp)
    is_exp = np.array([0] * len(pre) + [1] * len(exp))

    geos = np.arange(1, N_CONTROL + N_TREAT + 1)
    # heavily-skewed base level per geo (a few large-city geos) -> mean ~718,
    # high skew so the t-test confidence interval is wide (like the real lab data)
    base = rng.lognormal(mean=5.525, sigma=1.45, size=len(geos))
    base = base / base.mean() * 718        # fix the level (~718/geo/day) like the lab data
    # balance the arms greedily by total base (50 geos each): walk geos largest
    # first, assigning each to the arm with the smaller running total. This drives
    # the base imbalance to ~0 so the treatment lift isn't swamped by the skew.
    assignment = np.empty(len(geos), dtype=object)
    sum_c = sum_t = n_c = n_t = 0
    for idx in np.argsort(base)[::-1]:
        if n_c < N_CONTROL and (sum_c <= sum_t or n_t >= N_TREAT):
            assignment[idx], sum_c, n_c = "control", sum_c + base[idx], n_c + 1
        else:
            assignment[idx], sum_t, n_t = "treatment", sum_t + base[idx], n_t + 1

    dow = dates.dayofweek.values
    weekly = 1.0 + 0.08 * np.isin(dow, [4, 5]).astype(float)     # mild Fri/Sat lift
    season = np.where(is_exp == 1, 1.0, PRE_FACTOR) * weekly

    rows = []
    for gi, geo in enumerate(geos):
        grp = assignment[gi]
        lift = np.where((is_exp == 1) & (grp == "treatment"), 1 + LIFT, 1.0)
        lam = np.clip(base[gi] * season * lift, 1, None)
        bookings = rng.poisson(lam)
        cost = np.where((is_exp == 1) & (grp == "treatment"), COST_PER_GEO_DAY, 0.0)
        for di, d in enumerate(dates):
            rows.append((d.date(), int(geo), grp, int(is_exp[di]), int(bookings[di]), round(float(cost[di]), 2)))

    return pd.DataFrame(rows, columns=["date", "geo", "assignment", "period", "bookings", "cost"])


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
    exp = df[df.period == 1]
    m = exp.groupby("assignment").bookings.mean()
    print("wrote", DEST, "| shape:", df.shape)
    print(f"experiment-period mean bookings: control {m['control']:.1f}  treatment {m['treatment']:.1f}"
          f"  (ATE ~ {m['treatment']-m['control']:.1f})")
    print(f"total ad cost: ${exp.cost.sum():,.0f}")
