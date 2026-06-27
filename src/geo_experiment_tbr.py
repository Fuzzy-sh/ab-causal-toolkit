"""Geo-experiment A/B analysis via Time-Based Regression (TBR).

A geo experiment randomizes *markets* (geos) into control vs treatment, runs a
campaign in the treatment geos, and measures the booking lift. Because you can't
just compare raw means (geos differ in size), TBR builds a counterfactual:

  1. Aggregate daily bookings into two series: SUM(treatment geos), SUM(control geos).
  2. On the PRE period, fit  treatment ~ control  (control = synthetic counterfactual).
  3. In the TEST period, predict the counterfactual treatment series.
  4. Causal effect = actual - predicted, summed over the test window.

Reference: Kerman, Wang & Vaver, "Estimating Ad Effectiveness using Geo Experiments
in a Time-Based Regression Framework" (Google, 2017).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from generate_geo_data import ensure_geo_data


def main():
    df = pd.read_csv(ensure_geo_data(), parse_dates=["date"])

    agg = (df.groupby(["date", "assignment"]).bookings.sum()
             .unstack("assignment").sort_index())
    period = df.groupby("date").period.first().reindex(agg.index)
    pre, test = period == "pre", period == "test"

    # --- naive (wrong) comparison: just compare test-period means ---
    naive = df[df.period == "test"].groupby("assignment").bookings.mean()
    print(f"Naive test-period means: treatment {naive['treatment']:.1f} vs "
          f"control {naive['control']:.1f}  (+{(naive['treatment']/naive['control']-1)*100:.1f}%)"
          "  <- ignores baseline differences")

    # --- TBR ---
    reg = LinearRegression().fit(agg.loc[pre, ["control"]], agg.loc[pre, "treatment"])
    counterfactual = reg.predict(agg.loc[test, ["control"]])
    actual = agg.loc[test, "treatment"].values
    pointwise = actual - counterfactual
    cumulative = pointwise.sum()
    baseline = counterfactual.sum()
    lift_pct = cumulative / baseline * 100

    pre_resid = agg.loc[pre, "treatment"].values - reg.predict(agg.loc[pre, ["control"]])
    se = pre_resid.std(ddof=2) * np.sqrt(len(pointwise))
    z = cumulative / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))

    print("\n=== Time-Based Regression (TBR) ===")
    print(f"pre-period fit: treatment = {reg.intercept_:.1f} + {reg.coef_[0]:.3f}*control "
          f"(R^2={reg.score(agg.loc[pre,['control']], agg.loc[pre,'treatment']):.3f})")
    print(f"cumulative incremental bookings: {cumulative:,.0f}")
    print(f"counterfactual baseline        : {baseline:,.0f}")
    print(f"==> estimated lift: {lift_pct:+.1f}%   (true injected = +12.0%)   z={z:.1f}, p={p:.1e}")
    spend = df[df.assignment == "treatment"].spend.sum()
    if spend:
        print(f"    incremental bookings per $ spend: {cumulative/spend:.4f}")


if __name__ == "__main__":
    main()
