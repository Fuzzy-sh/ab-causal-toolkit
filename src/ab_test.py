"""Frequentist A/B test analysis for a *randomized* experiment.

Covers the parts that actually decide whether a result ships:
  - two-proportion z-test (conversion) with a proper difference CI
  - Welch's t-test (revenue) for unequal variances
  - Sample Ratio Mismatch (SRM) guard — the #1 silent-invalidation bug
  - power / sample-size / MDE planning
  - CUPED variance reduction using a pre-experiment covariate
"""

import numpy as np
from scipy import stats


def proportions_ztest(x_c, n_c, x_t, n_t, alpha=0.05):
    """Two-proportion z-test. Pooled SE for the test, unpooled SE for the CI."""
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c

    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = diff / se_pool
    pvalue = 2 * (1 - stats.norm.cdf(abs(z)))

    se_diff = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    ci = (diff - zc * se_diff, diff + zc * se_diff)

    return {
        "rate_control": p_c,
        "rate_treatment": p_t,
        "absolute_lift": diff,
        "relative_lift": diff / p_c if p_c else float("nan"),
        "z_stat": z,
        "p_value": pvalue,
        "ci95": ci,
        "significant": pvalue < alpha,
    }


def ttest_continuous(y_c, y_t, alpha=0.05):
    """Welch's t-test for a continuous metric (e.g. revenue per user)."""
    y_c, y_t = np.asarray(y_c), np.asarray(y_t)
    diff = y_t.mean() - y_c.mean()
    t, pvalue = stats.ttest_ind(y_t, y_c, equal_var=False)

    # Welch SE + Welch–Satterthwaite df for the CI.
    v_c, v_t = y_c.var(ddof=1), y_t.var(ddof=1)
    se = np.sqrt(v_c / len(y_c) + v_t / len(y_t))
    df = (v_c / len(y_c) + v_t / len(y_t)) ** 2 / (
        (v_c / len(y_c)) ** 2 / (len(y_c) - 1)
        + (v_t / len(y_t)) ** 2 / (len(y_t) - 1)
    )
    tc = stats.t.ppf(1 - alpha / 2, df)
    ci = (diff - tc * se, diff + tc * se)

    return {
        "mean_control": float(y_c.mean()),
        "mean_treatment": float(y_t.mean()),
        "absolute_lift": float(diff),
        "t_stat": float(t),
        "p_value": float(pvalue),
        "ci95": ci,
        "significant": pvalue < alpha,
    }


def srm_check(n_c, n_t, expected_ratio=0.5, alpha=0.001):
    """Sample Ratio Mismatch: chi-square test that the split matches design.

    A failing SRM means the randomizer or logging is broken and the whole
    experiment is untrustworthy — checked *before* reading any result.
    """
    total = n_c + n_t
    exp_c = total * (1 - expected_ratio)
    exp_t = total * expected_ratio
    chisq = (n_c - exp_c) ** 2 / exp_c + (n_t - exp_t) ** 2 / exp_t
    pvalue = 1 - stats.chi2.cdf(chisq, df=1)
    return {
        "observed_split": (n_c, n_t),
        "expected_split": (exp_c, exp_t),
        "chisq": chisq,
        "p_value": pvalue,
        "srm_detected": pvalue < alpha,
    }


def sample_size_proportions(p0, mde, alpha=0.05, power=0.80):
    """Per-arm sample size to detect an absolute lift ``mde`` on a base rate ``p0``."""
    p1 = p0 + mde
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p0 + p1) / 2
    n = (
        z_a * np.sqrt(2 * p_bar * (1 - p_bar))
        + z_b * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2 / (p1 - p0) ** 2
    return int(np.ceil(n))


def mde_proportions(p0, n_per_arm, alpha=0.05, power=0.80):
    """Smallest absolute lift detectable with ``n_per_arm`` users (numeric inverse)."""
    lo, hi = 1e-6, 1 - p0 - 1e-6
    for _ in range(100):
        mid = (lo + hi) / 2
        if sample_size_proportions(p0, mid, alpha, power) > n_per_arm:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cuped(y, x_pre, treatment):
    """CUPED: use a pre-experiment covariate to strip out pre-existing variance.

    Returns the variance-adjusted treatment effect and the % variance removed —
    the lever that lets a test reach significance faster without more traffic.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x_pre, dtype=float)
    t = np.asarray(treatment)

    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())

    lift_raw = y[t == 1].mean() - y[t == 0].mean()
    lift_adj = y_adj[t == 1].mean() - y_adj[t == 0].mean()
    var_reduction = 1 - np.var(y_adj, ddof=1) / np.var(y, ddof=1)

    return {
        "theta": float(theta),
        "lift_raw": float(lift_raw),
        "lift_cuped": float(lift_adj),
        "variance_reduction_pct": float(100 * var_reduction),
    }
