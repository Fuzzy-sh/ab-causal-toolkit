"""Synthetic experiment generator with a KNOWN ground-truth effect.

Two scenarios are produced from the same population model so the rest of the
toolkit can be validated against a number we actually control:

- ``simulate_randomized``   — a clean 50/50 A/B test. Assignment is independent
  of every covariate, so even a naive difference-in-means is unbiased. This is
  what ``ab_test.py`` analyses.

- ``simulate_observational`` — the realistic failure mode. Treatment is *not*
  randomized: desktop users and frequent buyers are more likely to receive the
  new checkout, and those same traits drive revenue. Naive comparisons are now
  confounded, and ``causal.py`` has to undo that bias to recover the true effect.

Keeping a single, explicit ground truth (``TRUE_ATE_REVENUE``) is the whole
point: a stats toolkit you can't check against a known answer is just plausible
output.
"""

import numpy as np
import pandas as pd

# Ground truth the estimators must recover.
TRUE_ATE_REVENUE = 3.0    # incremental $ revenue per user from the new checkout
TRUE_LIFT_CONV = 0.03     # +3 percentage-point conversion lift (randomized arm)

COVARIATES = ["prior_purchases", "is_desktop", "tenure_days"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _base_population(rng, n):
    """Pre-experiment covariates — everything known *before* assignment."""
    prior_purchases = rng.poisson(2.0, n)
    is_desktop = rng.binomial(1, 0.45, n)
    tenure_days = rng.gamma(shape=2.0, scale=90.0, size=n).round()
    # A pre-period revenue measurement, used later for CUPED variance reduction.
    prior_revenue = (
        15.0
        + 6.0 * prior_purchases
        + 10.0 * is_desktop
        + rng.normal(0, 8, n)
    ).clip(min=0)
    return pd.DataFrame(
        {
            "prior_purchases": prior_purchases,
            "is_desktop": is_desktop,
            "tenure_days": tenure_days,
            "prior_revenue": prior_revenue,
        }
    )


def _revenue(df, rng):
    """Outcome model. Treatment effect is additive and equal to TRUE_ATE_REVENUE."""
    return (
        20.0
        + 5.0 * df["prior_purchases"]
        + 8.0 * df["is_desktop"]
        + 0.02 * df["prior_revenue"]
        + TRUE_ATE_REVENUE * df["treatment"]
        + rng.normal(0, 12, len(df))
    ).clip(lower=0)


def simulate_randomized(n=20000, seed=7):
    """Clean A/B test: 50/50 assignment independent of all covariates."""
    rng = np.random.default_rng(seed)
    df = _base_population(rng, n)
    df["treatment"] = rng.binomial(1, 0.5, n)

    # Binary conversion outcome with an exact, known average lift.
    base_logit = -1.2 + 0.15 * df["prior_purchases"] + 0.4 * df["is_desktop"]
    p_control = _sigmoid(base_logit)
    p_treat = np.clip(p_control + TRUE_LIFT_CONV, 0, 1)
    p = np.where(df["treatment"] == 1, p_treat, p_control)
    df["converted"] = rng.binomial(1, p)

    df["revenue"] = _revenue(df, rng)
    return df


def simulate_observational(n=20000, seed=11):
    """Confounded assignment: covariates drive BOTH treatment and outcome."""
    rng = np.random.default_rng(seed)
    df = _base_population(rng, n)

    # Non-random assignment — the source of confounding.
    assign_logit = (
        -0.5
        + 0.8 * df["is_desktop"]
        + 0.25 * df["prior_purchases"]
        - 0.002 * df["tenure_days"]
    )
    e_true = _sigmoid(assign_logit)
    df["treatment"] = rng.binomial(1, e_true)
    df["propensity_true"] = e_true

    df["revenue"] = _revenue(df, rng)
    return df


if __name__ == "__main__":
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = os.path.join(here, "data")
    os.makedirs(data, exist_ok=True)
    simulate_randomized().to_csv(os.path.join(data, "experiment_randomized.csv"), index=False)
    simulate_observational().to_csv(os.path.join(data, "experiment_observational.csv"), index=False)
    print(f"Wrote sample data to {data}/")
