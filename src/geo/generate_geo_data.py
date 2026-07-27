"""Generate the synthetic geo-experiment dataset for Problem 1.

Why a geo experiment
--------------------
The business question is "does display advertising increase bookings?". The obvious design
is a user-level A/B test, but cookie deprecation and platform privacy changes broke
per-user conversion attribution: you can no longer reliably tie a web impression to a
booking for an individual. The standard workaround is to randomise **whole geographic
markets** to control or treatment and serve ads only in treated markets. The treatment is
therefore administered at the geo level, and the unit of analysis is the geo-day.

Why the data is synthetic
-------------------------
Real geo-experiment data is commercially sensitive and essentially never published. Rather
than hunt for a proxy, the scenario is simulated with the properties that make these
experiments hard in practice, all set deliberately here:

1. **Heavily skewed market sizes.** A handful of large metros book an order of magnitude
   more than the long tail. This is the dominant driver of variance and the main reason
   geo tests produce wide confidence intervals even when a real effect is present.
2. **A pre-period.** Both arms are observed before any ads run, which is what makes
   time-based regression and difference-in-differences possible as cross-checks.
3. **Shared seasonality.** A weekly cycle and a level shift between pre-period and test
   window affect both arms, so a naive before/after comparison would attribute seasonality
   to the ads.
4. **A modest true effect.** The lift is small relative to between-geo variance -- the
   realistic regime, and the one where design choices actually matter.

The true lift is fixed here and hidden from the analysis code, so the estimators in
`geo_experiment.py` can be scored against a known answer.

Schema (one row per geo per day):
    date        calendar date
    geo         market id
    assignment  'control' (never ads) or 'treatment' (ads during the test window)
    period      0 = pre-intervention, 1 = experiment running
    bookings    KPI -- daily bookings in that market
    cost        ad spend; 0 for control and for the pre-period
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
DEST = DATA / "hotel_booking_geo_experiment.csv"

# --- scenario parameters (design choices, documented rather than tuned to a target) -----
N_CONTROL, N_TREAT = 60, 60
TRUE_LIFT = 0.11               # ground truth: an 11% increase in treated markets
COST_PER_GEO_DAY = 42.00       # daily ad spend per treated market
MEAN_BOOKINGS_PER_GEO = 640    # fleet-average daily bookings per market
SKEW_SIGMA = 1.45              # lognormal sigma -- higher = more big-metro dominance
PRE_PERIOD_FACTOR = 0.82       # pre-period sits in a slower season than the test window
WEEKEND_UPLIFT = 0.08

PRE_START, PRE_END = "2024-01-08", "2024-02-25"
EXP_START, EXP_END = "2024-02-26", "2024-03-31"


def generate(seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    pre = pd.date_range(PRE_START, PRE_END, freq="D")
    exp = pd.date_range(EXP_START, EXP_END, freq="D")
    dates = pre.append(exp)
    is_exp = np.array([0] * len(pre) + [1] * len(exp))

    geos = np.arange(1, N_CONTROL + N_TREAT + 1)

    # Skewed market sizes. This single line drives most of the difficulty: a few markets
    # dominate the totals, so the variance of a difference in means is large.
    base = rng.lognormal(mean=0.0, sigma=SKEW_SIGMA, size=len(geos))
    base = base / base.mean() * MEAN_BOOKINGS_PER_GEO

    # Balance the arms greedily on market size. A geo test lives or dies on balance -- if
    # two of the largest markets land in the same arm by chance, the treatment effect is
    # swamped by the imbalance. Production systems use matched-market selection for this;
    # the greedy largest-first split is a transparent stand-in that drives the imbalance
    # close to zero and is easy to audit.
    assignment = np.empty(len(geos), dtype=object)
    sum_c = sum_t = n_c = n_t = 0
    for idx in np.argsort(base)[::-1]:
        if n_c < N_CONTROL and (sum_c <= sum_t or n_t >= N_TREAT):
            assignment[idx], sum_c, n_c = "control", sum_c + base[idx], n_c + 1
        else:
            assignment[idx], sum_t, n_t = "treatment", sum_t + base[idx], n_t + 1

    dow = dates.dayofweek.values
    weekly = 1.0 + WEEKEND_UPLIFT * np.isin(dow, [4, 5]).astype(float)
    season = np.where(is_exp == 1, 1.0, PRE_PERIOD_FACTOR) * weekly

    rows = []
    for gi, geo in enumerate(geos):
        arm = assignment[gi]
        # `assignment` and `period` are two separate dimensions -- a 2x2 design:
        #   assignment = which markets (fixed for all time)
        #   period     = when (applies to every market)
        # Ads run in exactly one cell: treatment AND period 1. Control markets are in
        # period 1 too, ad-free -- so period == 1 alone does not mean "treated".
        lift = np.where((is_exp == 1) & (arm == "treatment"), 1 + TRUE_LIFT, 1.0)
        lam = np.clip(base[gi] * season * lift, 1, None)
        bookings = rng.poisson(lam)
        cost = np.where((is_exp == 1) & (arm == "treatment"), COST_PER_GEO_DAY, 0.0)
        for di, d in enumerate(dates):
            rows.append((d.date(), int(geo), arm, int(is_exp[di]),
                         int(bookings[di]), round(float(cost[di]), 2)))

    return pd.DataFrame(rows, columns=["date", "geo", "assignment",
                                       "period", "bookings", "cost"])


def true_ate() -> float:
    """Ground-truth average treatment effect, in bookings per geo-day.

    Available because the data is simulated. Used to score the estimators, not to
    calibrate the generator -- the parameters above are set first and this follows.
    """
    return MEAN_BOOKINGS_PER_GEO * TRUE_LIFT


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
    print(f"wrote {DEST} | shape {df.shape}")
    print(f"experiment-period mean bookings/geo/day: "
          f"control {m['control']:.1f}  treatment {m['treatment']:.1f}")
    print(f"observed difference {m['treatment'] - m['control']:+.1f}  "
          f"(true ATE by construction {true_ate():.1f})")
    print(f"total ad spend ${exp.cost.sum():,.0f}")
