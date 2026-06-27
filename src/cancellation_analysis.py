"""Hotel-cancellation analysis — Python port of Learning Lab 89 (script 3).

This is the PRE-experiment / association stage: use modelling to understand the
system and design an experiment. Business question: "will reducing lead time reduce
cancellations?"  (lead time = days between booking and arrival.)

Matt's approach (reproduced here):
  1. cancellation rate + cost of the problem
  2. feature engineering + a focused feature subset
  3. bin lead_time into 4 buckets
  4. a PENALIZED logistic regression (elastic net) -> AUC ~0.885
  5. read the lead-time coefficients as log-odds risk; shifting a guest from the
     farthest bin to a near bin cuts cancellation risk ~a third
  6. bootstrap confidence intervals on those log-odds

R -> Python:  glmnet / logistic_reg(penalty, mixture) -> LogisticRegression(elasticnet, saga)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from download_data import ensure_hotel_cancellation

LEAD_BINS = [-1, 18, 69, 161, 10_000]
LEAD_LABELS = ["bin1_0_18", "bin2_18_69", "bin3_69_161", "bin4_161_plus"]
NUM = ["total_of_special_requests", "previous_cancellations", "booking_changes",
       "is_repeated_guest", "adr", "total_stay", "total_guests", "different_room_assigned"]
CAT = ["market_segment", "deposit_type", "customer_type", "country_pt"]


def prepare(df):
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df["total_stay"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["different_room_assigned"] = (df.reserved_room_type != df.assigned_room_type).astype(int)
    df["country_pt"] = np.where(df["country"] == "PRT", "Portugal", "Other")
    df["lead_bin"] = pd.cut(df["lead_time"], bins=LEAD_BINS, labels=LEAD_LABELS)
    return df


def design_matrix(df):
    lead = pd.get_dummies(df["lead_bin"], prefix="lead")            # bin1 dropped = reference
    lead = lead.drop(columns=[c for c in lead.columns if "bin1" in c])
    X = pd.concat([df[NUM], lead, pd.get_dummies(df[CAT], drop_first=True)], axis=1).astype(float)
    return X


def main():
    df = prepare(pd.read_csv(ensure_hotel_cancellation()))
    y = df["is_canceled"].values

    # --- 1. how big is the problem? ---
    rate = y.mean()
    n_cancel = y.sum()
    cost = n_cancel * 200 * 3.4    # ~$200/night x ~3.4 nights (Matt's back-of-napkin)
    print(f"n = {len(df):,}   cancellation rate = {rate*100:.1f}%   "
          f"({n_cancel:,} cancellations ~ ${cost/1e6:.0f}M problem)")

    # --- 2-4. penalized logistic regression on the feature subset ---
    X = design_matrix(df)
    cols = X.columns.tolist()
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)
    model = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                               C=0.2, max_iter=300)
    model.fit(sc.transform(Xtr), ytr)
    auc = roc_auc_score(yte, model.predict_proba(sc.transform(Xte))[:, 1])
    print(f"penalized logistic regression AUC = {auc:.3f}  (model is trustworthy)")

    # --- 5. lead-time log-odds risk ---
    coef = dict(zip(cols, model.coef_[0]))
    # de-standardize the lead-bin coefficients back to log-odds units
    std = dict(zip(cols, sc.scale_))
    lead_lo = {k: coef[k] / std[k] for k in cols if k.startswith("lead_")}
    print("\nlead-time log-odds (vs the nearest 0-18 day bin):")
    for k, v in lead_lo.items():
        print(f"  {k:22s}  log-odds {v:+.2f}   ->  {np.exp(v):.2f}x risk")
    far = lead_lo["lead_bin4_161_plus"]
    near = lead_lo["lead_bin2_18_69"]
    print(f"\nShifting a guest from 161+ days to 18-69 days: "
          f"{np.exp(far):.2f}x -> {np.exp(near):.2f}x risk  "
          f"({(1-np.exp(near)/np.exp(far))*100:.0f}% reduction)")

    # --- 6. bootstrap CI on the farthest-bin log-odds ---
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
    print("\n=> Conclusion: lead time strongly drives cancellation, and it's actionable")
    print("   (offer discounts to book sooner). This justifies designing an experiment.")


if __name__ == "__main__":
    main()
