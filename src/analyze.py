"""End-to-end runner: simulate -> analyse -> report -> save JSON.

    python src/analyze.py                 # run everything, print a report
    python src/analyze.py --save          # also write results/*.json
    python src/analyze.py --n 50000        # bigger sample

Two stories, one ground truth:
  1. Randomized A/B test  -> ab_test.py recovers the lift, with planning + guards.
  2. Confounded rollout    -> naive estimate is biased; causal.py recovers the ATE.
"""

import argparse
import json
import os

import numpy as np

import ab_test
import causal
from simulate import (
    COVARIATES,
    TRUE_ATE_REVENUE,
    TRUE_LIFT_CONV,
    simulate_observational,
    simulate_randomized,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fmt(x):
    return f"{x:+.4f}" if isinstance(x, float) else str(x)


def run_ab(n, seed):
    df = simulate_randomized(n=n, seed=seed)
    c, t = df[df.treatment == 0], df[df.treatment == 1]

    srm = ab_test.srm_check(len(c), len(t))
    conv = ab_test.proportions_ztest(
        c.converted.sum(), len(c), t.converted.sum(), len(t)
    )
    rev = ab_test.ttest_continuous(c.revenue, t.revenue)
    cuped = ab_test.cuped(df.revenue, df.prior_revenue, df.treatment)

    base_rate = float(df.converted.mean())
    planning = {
        "base_rate": base_rate,
        "n_for_1pp_lift_per_arm": ab_test.sample_size_proportions(base_rate, 0.01),
        "mde_at_current_n": ab_test.mde_proportions(base_rate, len(t)),
    }

    return {
        "ground_truth": {"conversion_lift": TRUE_LIFT_CONV, "revenue_ate": TRUE_ATE_REVENUE},
        "srm_check": srm,
        "conversion": conv,
        "revenue": rev,
        "cuped": cuped,
        "planning": planning,
    }


def run_causal(n, seed):
    df = simulate_observational(n=n, seed=seed)

    e = causal.estimate_propensity(df, COVARIATES)
    w = causal.ipw_weights(e, df.treatment)

    balance_before = causal.standardized_mean_diff(df, COVARIATES)
    balance_after = causal.standardized_mean_diff(df, COVARIATES, weights=w)

    naive = causal.naive_ate(df)
    ipw = causal.ipw_ate(df, e)
    aipw = causal.aipw_ate(df, e, COVARIATES)

    ipw_ci = causal.bootstrap_ci(
        df, lambda d: causal.ipw_ate(d, causal.estimate_propensity(d, COVARIATES))
    )
    aipw_ci = causal.bootstrap_ci(
        df,
        lambda d: causal.aipw_ate(d, causal.estimate_propensity(d, COVARIATES), COVARIATES),
    )

    return {
        "ground_truth_ate": TRUE_ATE_REVENUE,
        "balance_max_abs_smd": {
            "before_weighting": max(abs(v) for v in balance_before.values()),
            "after_weighting": max(abs(v) for v in balance_after.values()),
        },
        "balance_before": balance_before,
        "balance_after": balance_after,
        "estimates": {
            "naive_diff_in_means": naive,
            "ipw": ipw,
            "aipw_doubly_robust": aipw,
        },
        "bootstrap_ci95": {"ipw": ipw_ci, "aipw": aipw_ci},
        "bias_vs_truth": {
            "naive": naive - TRUE_ATE_REVENUE,
            "ipw": ipw - TRUE_ATE_REVENUE,
            "aipw": aipw - TRUE_ATE_REVENUE,
        },
    }


def print_report(ab, ca):
    line = "=" * 64
    print(line)
    print("A/B TEST  —  randomized experiment (new checkout)")
    print(line)
    srm = ab["srm_check"]
    print(f"SRM guard         : split {srm['observed_split']}  "
          f"p={srm['p_value']:.3f}  ->  {'FAIL' if srm['srm_detected'] else 'pass'}")
    conv = ab["conversion"]
    print(f"Conversion lift   : {conv['absolute_lift']*100:+.2f}pp  "
          f"(truth {TRUE_LIFT_CONV*100:+.2f}pp)  "
          f"95% CI [{conv['ci95'][0]*100:+.2f}, {conv['ci95'][1]*100:+.2f}]pp  "
          f"p={conv['p_value']:.4f}")
    rev = ab["revenue"]
    print(f"Revenue lift      : ${rev['absolute_lift']:+.2f}/user  "
          f"(truth ${TRUE_ATE_REVENUE:+.2f})  "
          f"95% CI [${rev['ci95'][0]:+.2f}, ${rev['ci95'][1]:+.2f}]  "
          f"p={rev['p_value']:.4f}")
    cu = ab["cuped"]
    print(f"CUPED             : variance -{cu['variance_reduction_pct']:.1f}%  "
          f"(lift ${cu['lift_raw']:+.2f} -> ${cu['lift_cuped']:+.2f})")
    pl = ab["planning"]
    print(f"Planning          : base {pl['base_rate']*100:.1f}%  "
          f"n/arm for +1pp = {pl['n_for_1pp_lift_per_arm']:,}  "
          f"MDE@current n = {pl['mde_at_current_n']*100:.3f}pp")

    print()
    print(line)
    print("CAUSAL  —  same effect, but assignment is CONFOUNDED")
    print(line)
    b = ca["balance_max_abs_smd"]
    print(f"Covariate balance : max|SMD| {b['before_weighting']:.3f} (raw) "
          f"-> {b['after_weighting']:.3f} (IPW-weighted)")
    est = ca["estimates"]
    bias = ca["bias_vs_truth"]
    ci = ca["bootstrap_ci95"]
    print(f"Truth ATE         : ${TRUE_ATE_REVENUE:.2f}")
    print(f"  naive diff      : ${est['naive_diff_in_means']:+.2f}  "
          f"(bias {bias['naive']:+.2f})   <- confounded, do not ship")
    print(f"  IPW             : ${est['ipw']:+.2f}  (bias {bias['ipw']:+.2f})  "
          f"95% CI [${ci['ipw'][0]:.2f}, ${ci['ipw'][1]:.2f}]")
    print(f"  AIPW (DR)       : ${est['aipw_doubly_robust']:+.2f}  "
          f"(bias {bias['aipw']:+.2f})  "
          f"95% CI [${ci['aipw'][0]:.2f}, ${ci['aipw'][1]:.2f}]")
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000, help="sample size per scenario")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save", action="store_true", help="write results/*.json")
    args = ap.parse_args()

    ab = run_ab(args.n, args.seed)
    ca = run_causal(args.n, args.seed)
    print_report(ab, ca)

    if args.save:
        out = os.path.join(HERE, "results")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "ab_report.json"), "w") as f:
            json.dump(ab, f, indent=2, default=float)
        with open(os.path.join(out, "causal_report.json"), "w") as f:
            json.dump(ca, f, indent=2, default=float)
        print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
