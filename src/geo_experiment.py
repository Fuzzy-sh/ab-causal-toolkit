"""Geo-experiment A/B analysis — Python port of Learning Lab 89 (script 1).

Question 1: does ad spend increase bookings?   (average treatment effect)
Question 2: by how much?                        (return on ad spend, ROAS)

Primary method (what Matt does): a two-sided t-test on experiment-period bookings,
control vs treatment. The difference in means IS the average treatment effect (ATE);
it equals the coefficient of  lm(bookings ~ assignment).  TBR is added as a bonus.

R -> Python:  t.test -> scipy.stats.ttest_ind ;  lm -> LinearRegression
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from generate_geo_data import ensure_geo_data


def main():
    df = pd.read_csv(ensure_geo_data(), parse_dates=["date"])
    pre = df[df.period == 0]
    exp = df[df.period == 1]

    # --- 1. check the experiment is set up properly (balance) ---
    print("Balance check (pre-intervention):")
    print("  rows  ", pre.assignment.value_counts().to_dict())
    print("  bookings sum", pre.groupby("assignment").bookings.sum().round(0).to_dict())

    # --- 2. experiment-period group means (raw + log) ---
    g = exp.groupby("assignment")
    summary = pd.DataFrame({
        "mean_bookings": g.bookings.mean(),
        "mean_log_bookings": g.bookings.apply(lambda s: np.log(s).mean()),
        "mean_cost": g.cost.mean(),
    })
    print("\nExperiment-period summary:")
    print(summary.round(2))

    # --- 3. two-sided t-test: difference in means = ATE ---
    ctrl = exp.loc[exp.assignment == "control", "bookings"].values
    treat = exp.loc[exp.assignment == "treatment", "bookings"].values
    t, p = stats.ttest_ind(treat, ctrl, equal_var=False)
    ate = treat.mean() - ctrl.mean()
    se = np.sqrt(treat.var(ddof=1)/len(treat) + ctrl.var(ddof=1)/len(ctrl))
    ci = (ate - 1.96 * se, ate + 1.96 * se)
    print(f"\nTwo-sided t-test:  ATE = {ate:.1f}  (95% CI [{ci[0]:.1f}, {ci[1]:.1f}])  "
          f"t = {t:.2f}  p = {p:.3f}")

    # --- 3b. lm cross-check: coef on assignment == ATE ---
    Xt = (exp.assignment == "treatment").astype(int).values.reshape(-1, 1)
    coef = LinearRegression().fit(Xt, exp.bookings.values).coef_[0]
    print(f"lm(bookings ~ assignment) treatment coefficient = {coef:.1f}  (matches the ATE)")

    # --- 4. business answer: bookings increase + ROAS ---
    n_treat_obs = len(treat)
    cost = exp.loc[exp.assignment == "treatment", "cost"].sum()
    bookings_increase = n_treat_obs * ate
    roas = bookings_increase / cost
    print(f"\nbookings increase = {n_treat_obs} obs x {ate:.1f} = ${bookings_increase:,.0f}")
    print(f"ad spend = ${cost:,.0f}   =>   ROAS = {roas:.2f}x")

    # --- 5. bonus: Time-Based Regression cross-check ---
    daily = (df.groupby(["date", "assignment"]).bookings.sum().unstack("assignment").sort_index())
    per = df.groupby("date").period.first().reindex(daily.index)
    reg = LinearRegression().fit(daily.loc[per == 0, ["control"]], daily.loc[per == 0, "treatment"])
    cf = reg.predict(daily.loc[per == 1, ["control"]])
    tbr_lift = (daily.loc[per == 1, "treatment"].values - cf).sum() / cf.sum() * 100
    print(f"\n[bonus] TBR relative lift cross-check: {tbr_lift:+.1f}%")


if __name__ == "__main__":
    main()
