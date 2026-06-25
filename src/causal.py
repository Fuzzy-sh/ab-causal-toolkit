"""Causal inference for when assignment is NOT randomized.

When you can't run an A/B test (rollout already happened, ethics, cost), the
naive treated-minus-control gap is confounded. These estimators adjust for
measured covariates to recover the average treatment effect (ATE):

  - propensity scores  — P(treated | covariates), via logistic regression
  - covariate balance  — standardized mean differences, before vs after weighting
  - IPW (Hajek)        — inverse-propensity-weighted ATE
  - AIPW               — augmented IPW, doubly robust (consistent if *either*
                         the propensity model or the outcome model is right)
  - bootstrap CIs      — so the estimates come with uncertainty, not just points

All adjust only for *measured* confounders; unmeasured confounding is the
standing caveat and is called out in the report.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression


def estimate_propensity(df, covariates, treatment="treatment", clip=0.02):
    """Logistic-regression propensity scores, clipped away from 0/1 for stability."""
    X = df[covariates].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, t)
    e = model.predict_proba(X)[:, 1]
    return np.clip(e, clip, 1 - clip)


def standardized_mean_diff(df, covariates, treatment="treatment", weights=None):
    """SMD per covariate. |SMD| < 0.1 is the usual 'balanced' rule of thumb."""
    t = df[treatment].to_numpy(dtype=int)
    out = {}
    for c in covariates:
        x = df[c].to_numpy(dtype=float)
        if weights is None:
            m_t, m_c = x[t == 1].mean(), x[t == 0].mean()
            v_t, v_c = x[t == 1].var(ddof=1), x[t == 0].var(ddof=1)
        else:
            w = np.asarray(weights, dtype=float)
            m_t = np.average(x[t == 1], weights=w[t == 1])
            m_c = np.average(x[t == 0], weights=w[t == 0])
            v_t = np.average((x[t == 1] - m_t) ** 2, weights=w[t == 1])
            v_c = np.average((x[t == 0] - m_c) ** 2, weights=w[t == 0])
        pooled_sd = np.sqrt((v_t + v_c) / 2)
        out[c] = float((m_t - m_c) / pooled_sd) if pooled_sd > 0 else 0.0
    return out


def naive_ate(df, outcome="revenue", treatment="treatment"):
    """Unadjusted difference in means — biased under confounding."""
    y = df[outcome].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    return float(y[t == 1].mean() - y[t == 0].mean())


def ipw_ate(df, e, outcome="revenue", treatment="treatment"):
    """Inverse-propensity-weighted ATE (Hajek / self-normalized form)."""
    y = df[outcome].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    w_t = t / e
    w_c = (1 - t) / (1 - e)
    mu_t = np.sum(w_t * y) / np.sum(w_t)
    mu_c = np.sum(w_c * y) / np.sum(w_c)
    return float(mu_t - mu_c)


def aipw_ate(df, e, covariates, outcome="revenue", treatment="treatment"):
    """Augmented IPW (doubly robust): IPW corrected by an outcome model."""
    y = df[outcome].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    X = df[covariates].to_numpy(dtype=float)

    mu1 = LinearRegression().fit(X[t == 1], y[t == 1]).predict(X)
    mu0 = LinearRegression().fit(X[t == 0], y[t == 0]).predict(X)

    score1 = mu1 + t * (y - mu1) / e
    score0 = mu0 + (1 - t) * (y - mu0) / (1 - e)
    return float(np.mean(score1 - score0))


def ipw_weights(e, treatment):
    t = np.asarray(treatment, dtype=int)
    return t / e + (1 - t) / (1 - e)


def bootstrap_ci(df, estimator, n_boot=200, alpha=0.05, seed=0):
    """Percentile bootstrap CI. ``estimator`` maps a resampled frame -> float."""
    rng = np.random.default_rng(seed)
    n = len(df)
    idx = np.arange(n)
    estimates = []
    for _ in range(n_boot):
        sample = df.iloc[rng.choice(idx, size=n, replace=True)].reset_index(drop=True)
        try:
            estimates.append(estimator(sample))
        except Exception:
            continue
    lo, hi = np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
