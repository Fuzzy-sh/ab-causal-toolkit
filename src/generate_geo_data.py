"""Generate hotel_booking_geo_experiment.csv — the dataset for Problem 1 (A/B test).

Reconstructed to match Business Science Learning Lab 89 (the original course file is
members-only). Calibrated to reproduce the lab's headline numbers.

WHY A GEO EXPERIMENT (from the lab):
    The business question is "does ad spend increase bookings?". Normally you'd A/B test
    at the *user* level, but Apple's privacy changes broke cookie-based conversion
    tracking, so you can no longer reliably tie a web ad to a booking per person.
    The modern workaround (used by Google, booking.com, Meta) is GEO EXPERIMENTATION:
    randomize whole geographies (cities) to control vs treatment and serve Google
    display ads (e.g. on the search "travel to Chicago") only in the treatment geos.
    The treatment is therefore administered at the geographic level.

Columns (one row per geo per day — it is a TIME SERIES):
    date        daily calendar date
    geo         geographic market id (integer; think different cities)
    assignment  'control' (no ads) or 'treatment' (display ads)
    period      0 = pre-intervention (no ads yet) | 1 = experiment running (ads live)
    bookings    KPI / response — daily bookings aggregated for that geo on that day
    cost        ad spend (0 for control and for the pre period; >0 for treated geos
                during the test). Used later to compute ROAS.

Calibration targets (the lab's numbers):
    experiment-period mean bookings ~ 718 (control) vs ~ 814 (treatment)
    average treatment effect ~ 96 ;  total cost ~ $50k ;  ROAS ~ 2.67
    a wide, near-borderline confidence interval (ad effects are noisy)
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DEST = DATA / "hotel_booking_geo_experiment.csv"

N_CONTROL, N_TREAT = 50, 50    # the lab splits geos roughly 50/50 (balance matters)
LIFT = 0.134                   # treatment lift -> ~+96 bookings on a ~718 base
COST_PER_GEO_DAY = 35.90       # 50 treated geos x 28 test days x $35.90 ~ $50k spend
PRE_FACTOR = 0.78             # pre-period seasonally lower than the test window
                              # (so even the control trends up over time -> seasonality)


def generate(seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # the lab's experiment ran ~1 month: Feb 16 - Mar 15, 2015, with a pre-period before it
    pre = pd.date_range("2015-01-06", "2015-02-15", freq="D")   # period 0 (no ads yet)
    exp = pd.date_range("2015-02-16", "2015-03-15", freq="D")   # period 1 (ads live)
    dates = pre.append(exp)
    is_exp = np.array([0] * len(pre) + [1] * len(exp))

    geos = np.arange(1, N_CONTROL + N_TREAT + 1)
    # Heavily-skewed base level per geo: a few big-city geos book far more than the rest.
    # This skew is what produces the WIDE confidence interval Matt sees (some geos swing
    # the daily totals a lot), so the t-test only just clears significance.
    base = rng.lognormal(mean=5.525, sigma=1.45, size=len(geos))
    base = base / base.mean() * 718        # fix the level (~718/geo/day) like the lab data

    # Balance the arms greedily by total base (50 geos each): walk geos largest first,
    # assigning each to whichever arm currently has the smaller running total. A geo test
    # lives or dies on balance — if a couple of giant geos land in one arm by chance, the
    # treatment lift is swamped. (The lab uses Facebook's GeoLift to pick balanced markets;
    # this greedy split is a simple stand-in that drives the base imbalance to ~0.)
    assignment = np.empty(len(geos), dtype=object)
    sum_c = sum_t = n_c = n_t = 0
    for idx in np.argsort(base)[::-1]:
        if n_c < N_CONTROL and (sum_c <= sum_t or n_t >= N_TREAT):
            assignment[idx], sum_c, n_c = "control", sum_c + base[idx], n_c + 1
        else:
            assignment[idx], sum_t, n_t = "treatment", sum_t + base[idx], n_t + 1

    # gentle weekly seasonality (Fri/Sat busier) shared across all geos
    dow = dates.dayofweek.values
    weekly = 1.0 + 0.08 * np.isin(dow, [4, 5]).astype(float)
    season = np.where(is_exp == 1, 1.0, PRE_FACTOR) * weekly

    rows = []
    for gi, geo in enumerate(geos):
        grp = assignment[gi]
        # 'assignment' and 'period' are TWO SEPARATE dimensions -> a 2x2 design:
        #   assignment = WHICH geos (control vs treatment); fixed for all time
        #   period     = WHEN (0 = pre/no-ads, 1 = campaign live); applies to all geos
        # The ads (the real intervention) happen in only ONE cell: treatment AND period 1.
        #   control geos:           never get ads (period 0 and 1)
        #   treatment, period 0:    no ads yet (just "the group that WILL be treated")
        #   treatment, period 1:    ADS ON  <-- the only place lift/cost are nonzero
        # So period==1 alone is NOT "treated" -- control geos are in period 1 too, ad-free.
        lift = np.where((is_exp == 1) & (grp == "treatment"), 1 + LIFT, 1.0)
        lam = np.clip(base[gi] * season * lift, 1, None)
        bookings = rng.poisson(lam)                       # Poisson day-to-day noise
        cost = np.where((is_exp == 1) & (grp == "treatment"), COST_PER_GEO_DAY, 0.0)
        for di, d in enumerate(dates):
            rows.append((d.date(), int(geo), grp, int(is_exp[di]),
                         int(bookings[di]), round(float(cost[di]), 2)))

    return pd.DataFrame(rows, columns=["date", "geo", "assignment", "period", "bookings", "cost"])


def ensure_geo_data() -> Path:
    """Create the CSV if it doesn't exist yet; return its path."""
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
    # output:
    #   wrote .../data/hotel_booking_geo_experiment.csv | shape: (6900, 6)
    #   experiment-period mean bookings: control 734.6  treatment 832.3  (ATE ~ 97.7)
    #   total ad cost: $50,260
    #   -> 6900 rows (100 geos x 69 days); treatment averages ~98 more bookings/day during the test.
