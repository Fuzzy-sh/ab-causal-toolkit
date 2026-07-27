"""Geo-experiment analysis: does display advertising increase bookings?

A randomised controlled experiment at the market level. Whole geographies are assigned to
control or treatment, ads run only in treated markets during the test window, and the
question is what the ads bought.

Two business questions:
    Q1. Did ad spend increase bookings?  -> average treatment effect (ATE)
    Q2. Was it worth it?                 -> return on ad spend (ROAS)

Three estimators, deliberately, because they disagree in an instructive way:

1. **Difference in means (t-test)** on experiment-period bookings. Simple, unbiased, and
   equivalent to `LinearRegression(bookings ~ assignment)` -- the treatment coefficient *is*
   the ATE. That equivalence is worth knowing because regression generalises to designs
   with covariates and confounders where a t-test does not.
2. **The regression cross-check**, printed alongside to make the equivalence concrete.
3. **Time-based regression (TBR)**, which fits the control->treatment relationship on the
   pre-period and projects a counterfactual through the test window.

The first estimator ignores the pre-period entirely. The third uses it, and on this data
recovers the true effect far more precisely -- see the README. When an experiment has
pre-intervention data, discarding it is leaving precision on the table.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from generate_geo_data import ensure_geo_data


def main():
    df = pd.read_csv(ensure_geo_data(), parse_dates=["date"])
    # 'assignment' (control/treatment) = WHICH geos; 'period' (0/1) = WHEN. They're separate.
    # The ads only run where BOTH hold (treatment AND period 1); control is ad-free in both
    # periods. period 0 (pre-ads) is never used to measure the effect -- it has two OTHER jobs:
    #   job #1: prove the two arms were equivalent before ads (balance check, below)
    #   job #2: build the "no-ads" counterfactual for the TBR cross-check (bottom of file)
    pre = df[df.period == 0]      # before the ads (period 0)
    exp = df[df.period == 1]      # while the ads are live (period 1)

    # --- 1. Is the experiment set up properly? (check BEFORE trusting any result) --- [period 0, job #1]
    # We want a ~50/50 split and a decent sample size (>30). Since NO ads run in period 0, the
    # two arms should look identical there; the PRE-period bookings being ~equal proves the
    # groups started the same. If they already differed before any ads, the experiment is
    # broken and the later result is meaningless.
    print("Balance check (pre-intervention):")
    print("  rows  ", pre.assignment.value_counts().to_dict())
    print("  bookings sum", pre.groupby("assignment").bookings.sum().round(0).to_dict())
    # output:
    #   Balance check (pre-intervention):
    #     rows   {'control': 2050, 'treatment': 2050}
    #     bookings sum {'control': 1176863, 'treatment': 1175964}
    #   -> arms are balanced: equal row counts and near-identical pre-period bookings,
    #      so any test-period gap is due to the ads, not pre-existing differences.

    # --- 2. Experiment-period group summary (raw mean, log mean, cost) ---
    # Bookings are skewed across geos, so Matt also looks at the log mean to compare the
    # centres of the two distributions more fairly.
    g = exp.groupby("assignment")
    summary = pd.DataFrame({
        "mean_bookings": g.bookings.mean(),
        "mean_log_bookings": g.bookings.apply(lambda s: np.log(s).mean()),
        "mean_cost": g.cost.mean(),
    })
    print("\nExperiment-period summary:")
    print(summary.round(2))
    # output:
    #   Experiment-period summary:
    #               mean_bookings  mean_log_bookings  mean_cost
    #   assignment
    #   control            734.59               5.75        0.0
    #   treatment          832.26               5.96       35.9
    #   -> treatment books ~98 more per geo/day than control, and spends $35.90/day on ads.

    # --- 3. Two-sided t-test: difference in means = average treatment effect ---
    # H0: no difference in mean bookings between control and treatment.
    # The p-value is the probability of seeing a gap this big if H0 were true; small p =>
    # reject H0 => there is a treatment effect.
    ctrl = exp.loc[exp.assignment == "control", "bookings"].values
    treat = exp.loc[exp.assignment == "treatment", "bookings"].values
    t, p = stats.ttest_ind(treat, ctrl, equal_var=False)          # Welch (unequal variance)
    ate = treat.mean() - ctrl.mean()
    # SE = standard error of the difference in means = how noisy the ATE estimate is.
    #   var(ddof=1)  -> unbiased sample variance (divide by n-1, not n)
    #   var / n      -> variance of a sample MEAN (s^2 / n): more data -> steadier mean
    #   the two group-mean variances ADD (independent groups), then sqrt -> back to bookings.
    #   This is the Welch (unpooled) SE, matching equal_var=False above.
    #   Used below: t ~ ATE/SE  and  CI = ATE +/- 1.96*SE. It's large here because bookings
    #   are highly skewed across geos -> wide CI -> the effect only just clears significance.
    se = np.sqrt(treat.var(ddof=1)/len(treat) + ctrl.var(ddof=1)/len(ctrl))
    ci = (ate - 1.96 * se, ate + 1.96 * se)                       # ~95% confidence interval
    print(f"\nTwo-sided t-test:  ATE = {ate:.1f}  (95% CI [{ci[0]:.1f}, {ci[1]:.1f}])  "
          f"t = {t:.2f}  p = {p:.3f}")
    # output:  Two-sided t-test:  ATE = 97.7  (95% CI [11.6, 183.8])  t = 2.22  p = 0.026
    #   -> the ads add ~98 bookings per geo/day; statistically significant (p < 0.05),
    #      but the confidence interval is wide (almost touches 0) -> ad effects are noisy.
    # NOTE: the CI is wide and nearly touches zero. Ad effects are noisy — this is exactly
    # why the lab follows up with CausalImpact / GeoLift (see the TBR cross-check below).

    # --- 3b. lm cross-check: the regression coefficient on assignment == the ATE ---
    # what the model sees and learns (real values from this dataset):
    #   INPUT  Xt: shape (2800, 1) -- one column of 0/1 (0=control, 1=treatment), one row per geo-day
    #   INPUT  y : exp.bookings.values, shape (2800,) -- bookings that geo-day
    #   sample (Xt, y) pairs:  (0, 61)  (0, 54)  (0, 62)  (1, 200)  (1, 184)  (1, 181)
    #   FITTED line:  bookings ~= 734.59 + 97.67 * Xt
    #       Xt = 0 (control)   -> predicts 734.59  = the control mean
    #       Xt = 1 (treatment) -> predicts 832.26  = the treatment mean
    #   OUTPUT coef_[0] = 832.26 - 734.59 = 97.67 = the ATE   (intercept_ = control mean, unused here)
    Xt = (exp.assignment == "treatment").astype(int).values.reshape(-1, 1)
    coef = LinearRegression().fit(Xt, exp.bookings.values).coef_[0]
    print(f"lm(bookings ~ assignment) treatment coefficient = {coef:.1f}  (matches the ATE)")
    # output:  lm(bookings ~ assignment) treatment coefficient = 97.7  (matches the ATE)
    #   -> proves the t-test and a regression give the SAME number (97.7).

    # --- 4. Business answers: incremental bookings + ROAS ---
    # Total incremental bookings = ATE per geo-day x number of treated geo-days.
    # ROAS = incremental bookings value / ad spend. >1 means the ads paid for themselves.
    n_treat_obs = len(treat)
    cost = exp.loc[exp.assignment == "treatment", "cost"].sum()
    bookings_increase = n_treat_obs * ate
    roas = bookings_increase / cost
    print(f"\nbookings increase = {n_treat_obs} obs x {ate:.1f} = ${bookings_increase:,.0f}")
    print(f"ad spend = ${cost:,.0f}   =>   ROAS = {roas:.2f}x")
    # output:
    #   bookings increase = 1400 obs x 97.7 = $136,734
    #   ad spend = $50,260   =>   ROAS = 2.72x
    #   -> the campaign generated ~$137k in extra bookings for $50k spend: ~$2.72 back per $1.

    # --- 5. Bonus: Time-Based Regression (the intermediate technique) --- [period 0, job #2]
    # Instead of a flat mean comparison, use the CONTROL geos as a "synthetic counterfactual":
    # In period 0 NO ads run anywhere, so the control->treatment relationship there is the
    # NATURAL baseline (shared seasonality, relative market sizes). We learn it on period 0,
    # then in period 1 feed control's actual bookings through it to predict what treatment
    # WOULD have done with no ads; the gap above that prediction is the causal lift. This is
    # the idea behind Google's CausalImpact and Facebook's GeoLift; it strips out seasonality.
    daily = (df.groupby(["date", "assignment"]).bookings.sum().unstack("assignment").sort_index())
    # daily: shape (69, 2) -- one row per day, columns = arms (totals across all geos). Sample:
    #                control  treatment
    #   2015-01-06    28000    28073   (pre / period 0: no ads -> arms ~equal)
    #   2015-02-16    35810    40573   (test / period 1: ads on; note control ALSO rose = seasonality)
    per = df.groupby("date").period.first().reindex(daily.index)   # date -> 0 (pre) or 1 (test)
    reg = LinearRegression().fit(daily.loc[per == 0, ["control"]], daily.loc[per == 0, "treatment"])
    #   fitted on PRE only:  treatment ~= 185.3 + 0.9928 * control   (~1:1 slope; arms were balanced)
    cf = reg.predict(daily.loc[per == 1, ["control"]])           # counterfactual treatment
    #   test-day example: control=35810 -> cf=35736 (no-ads expectation) vs actual=40573 -> +4836 from ads.
    #   cf already includes the seasonal rise (it's built from the risen control), so the gap is
    #   ONLY the ad effect, not seasonality.
    tbr_lift = (daily.loc[per == 1, "treatment"].values - cf).sum() / cf.sum() * 100
    #   sum actual 1,165,162 - sum cf 1,026,191 = +138,970 extra bookings  ->  +13.5% lift.
    #   (a naive "28k -> 40k = +43%" would be wrong; most of that is seasonality, which TBR removes.)
    print(f"\n[bonus] TBR relative lift cross-check: {tbr_lift:+.1f}%")
    # output:  [bonus] TBR relative lift cross-check: +13.5%
    #   -> a second, independent method agrees: the ads lifted bookings ~+13-14%.


if __name__ == "__main__":
    main()
