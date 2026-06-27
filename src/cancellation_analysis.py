"""Hotel-cancellation analysis — Python port of Learning Lab 89, script 3 (the ADVANCED
section, and the most realistic of the three).

This is the PRE-EXPERIMENT / ASSOCIATION stage of the causal hierarchy. We are NOT applying
a treatment here. The goal is to use modelling to understand the system and DESIGN a good
experiment — because experiments cost time and money, so you want strong evidence before
running one.

Business question: "what causes cancellations, and what can we do about it?"  37% of
bookings cancel — at ~$200/night x ~3.4 nights that is roughly a $30M problem, so even a
small reduction is worth millions.

The narrowed, ACTIONABLE hypothesis: "will reducing lead time reduce cancellations?"
    Matt contrasts two candidate questions:
      - "do groups cancel more?"  -> BAD question: you can't run an experiment on it (you
        won't ban groups), so it isn't actionable.
      - "will reducing lead time reduce cancellations?" -> GOOD question: you CAN influence
        lead time (email a discount to book sooner), so it can become a real experiment.

Method (reproduced):
    1. size the problem (cancellation rate + dollar cost)
    2. feature engineering + a focused feature subset
    3. bin lead_time into 4 buckets
    4. a PENALIZED (elastic-net) logistic regression -> AUC ~0.885
       (why penalized logistic and not XGBoost/RandomForest: elastic net is robust to bad
        confounders — it shrinks/drops useless predictors — AND it returns COEFFICIENTS.
        Black-box models don't give coefficients, but the coefficients ARE what we need:
        each one is a log-odds, i.e. the risk contribution we want to read off.)
    5. read the lead-time coefficients as log-odds; exp(log-odds) = the odds/risk multiplier.
       Shifting a guest from the farthest bin to a near bin cuts cancellation risk ~a third.
    6. bootstrap confidence intervals on those log-odds (resample with replacement, refit).

A good model is the precondition for trusting any of this: AUC ~0.88 means the model is
not junk, so the coefficients we interpret are close to reality.

R -> Python:  logistic_reg(penalty, mixture) / glmnet -> LogisticRegression(elasticnet, saga)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from download_data import ensure_hotel_cancellation

# lead_time bucketed into 4 bins (bin1 = nearest = the reference category).
# bin4 (161+ days) is the "book way in advance" group most prone to cancelling.
LEAD_BINS = [-1, 18, 69, 161, 10_000]
LEAD_LABELS = ["bin1_0_18", "bin2_18_69", "bin3_69_161", "bin4_161_plus"]
# focused feature subset (Matt shrinks the data to the structurally-important drivers
# surfaced by association analysis: lead time, deposit type, market segment, country=PRT,
# prior cancellations, special requests, plus engineered fields).
NUM = ["total_of_special_requests", "previous_cancellations", "booking_changes",
       "is_repeated_guest", "adr", "total_stay", "total_guests", "different_room_assigned"]
CAT = ["market_segment", "deposit_type", "customer_type", "country_pt"]


def prepare(df):
    """Feature engineering — mirrors the lab's pre-processing."""
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df["total_stay"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    # a different room than reserved can irritate a guest -> possible cancellation driver
    df["different_room_assigned"] = (df.reserved_room_type != df.assigned_room_type).astype(int)
    # association analysis showed cancellations are heavily concentrated in Portugal,
    # so collapse country to Portugal-vs-Other rather than keep ~170 noisy categories
    df["country_pt"] = np.where(df["country"] == "PRT", "Portugal", "Other")
    df["lead_bin"] = pd.cut(df["lead_time"], bins=LEAD_BINS, labels=LEAD_LABELS)
    return df


def design_matrix(df):
    """Build the model matrix; lead bin1 is dropped as the reference category."""
    lead = pd.get_dummies(df["lead_bin"], prefix="lead")
    lead = lead.drop(columns=[c for c in lead.columns if "bin1" in c])   # bin1 = baseline
    X = pd.concat([df[NUM], lead, pd.get_dummies(df[CAT], drop_first=True)], axis=1).astype(float)
    return X


def main():
    df = prepare(pd.read_csv(ensure_hotel_cancellation()))
    y = df["is_canceled"].values

    # --- 1. how big is the problem? (is it even worth solving?) ---
    rate = y.mean()
    n_cancel = y.sum()
    cost = n_cancel * 200 * 3.4    # ~$200/night x ~3.4 nights (Matt's back-of-napkin)
    print(f"n = {len(df):,}   cancellation rate = {rate*100:.1f}%   "
          f"({n_cancel:,} cancellations ~ ${cost/1e6:.0f}M problem)")
    # output:  n = 119,390   cancellation rate = 37.0%   (44,224 cancellations ~ $30M problem)
    #   -> 37% of bookings cancel; at ~$200/night x 3.4 nights that's a ~$30M problem.

    # --- 2-4. penalized logistic regression on the feature subset ---
    X = design_matrix(df)
    cols = X.columns.tolist()
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)
    # elastic net (l1_ratio=0.5) = mix of L1 (drops useless confounders) and L2 (stability)
    model = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                               C=0.2, max_iter=300)
    model.fit(sc.transform(Xtr), ytr)
    auc = roc_auc_score(yte, model.predict_proba(sc.transform(Xte))[:, 1])
    print(f"penalized logistic regression AUC = {auc:.3f}  (model is trustworthy)")
    # output:  penalized logistic regression AUC = 0.881  (model is trustworthy)
    #   -> AUC ~0.88 is strong, so the coefficients below are reliable to interpret.

    # --- 5. lead-time risk: coefficients are log-odds; exp(log-odds) = risk multiplier ---
    coef = dict(zip(cols, model.coef_[0]))
    std = dict(zip(cols, sc.scale_))                  # de-standardize back to raw log-odds
    lead_lo = {k: coef[k] / std[k] for k in cols if k.startswith("lead_")}
    print("\nlead-time log-odds (vs the nearest 0-18 day bin):")
    for k, v in lead_lo.items():
        print(f"  {k:22s}  log-odds {v:+.2f}   ->  {np.exp(v):.2f}x risk")
    # output:
    #   lead-time log-odds (vs the nearest 0-18 day bin):
    #     lead_bin2_18_69         log-odds +1.22   ->  3.39x risk
    #     lead_bin3_69_161        log-odds +1.35   ->  3.85x risk
    #     lead_bin4_161_plus      log-odds +1.70   ->  5.45x risk
    #   -> the further ahead a guest books, the higher the cancellation risk (monotonic).
    far = lead_lo["lead_bin4_161_plus"]
    near = lead_lo["lead_bin2_18_69"]
    # the actionable result: pulling a guest's booking from 161+ days to 18-69 days out
    print(f"\nShifting a guest from 161+ days to 18-69 days: "
          f"{np.exp(far):.2f}x -> {np.exp(near):.2f}x risk  "
          f"({(1-np.exp(near)/np.exp(far))*100:.0f}% reduction)")
    # output:  Shifting a guest from 161+ days to 18-69 days: 5.45x -> 3.39x risk  (38% reduction)
    #   -> nudging guests to book closer to the stay could cut cancellation risk ~38%.

    # --- 6. bootstrap CI on the farthest-bin log-odds (how sure are we?) ---
    # resample the training rows with replacement, refit, and collect the coefficient;
    # the spread of those estimates gives a confidence interval.
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(12):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                               C=0.2, max_iter=200).fit(sc.transform(Xtr[idx]), ytr[idx])
        c = dict(zip(cols, m.coef_[0]))
        boot.append(c["lead_bin4_161_plus"] / std["lead_bin4_161_plus"])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nbootstrap 95% CI for the 161+ day log-odds: [{lo:.2f}, {hi:.2f}]  "
          f"({np.exp(lo):.1f}x - {np.exp(hi):.1f}x risk)")
    # output:  bootstrap 95% CI for the 161+ day log-odds: [1.65, 1.75]  (5.2x - 5.7x risk)
    #   -> the high-risk estimate is stable across resamples (tight CI), so we can trust it.

    # --- next step (future workshop): turn this into a real experiment ---
    # email a discount to book sooner, run a randomized controlled test, measure the uplift
    # with causal ML, and report the revenue saved. That is the INTERVENTION layer; this
    # script is the association work that justifies running it.
    print("\n=> Conclusion: lead time strongly drives cancellation, and it's actionable")
    print("   (offer discounts to book sooner). This justifies designing an experiment.")
    # output:
    #   => Conclusion: lead time strongly drives cancellation, and it's actionable
    #      (offer discounts to book sooner). This justifies designing an experiment.


if __name__ == "__main__":
    main()
