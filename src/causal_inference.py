"""Causal inference on the REAL Hotel Booking Demand dataset.

Question:  does getting a *different room* than reserved change the chance a booking
           is canceled?  This is observational (you can't randomize room changes), so a
           naive comparison is confounded — we correct for it with propensity-score methods.

  Treatment T = different_room_assigned   (assigned_room_type != reserved_room_type)
  Outcome   Y = is_canceled
  Confounders X = booking attributes affecting both room reassignment and cancellation

Methods (Python equivalents of the R/tidymodels workflow):
  propensity score   sklearn LogisticRegression      (R: glm / logistic_reg)
  IPW                manual inverse-propensity weights (R: WeightIt)
  matching           1-NN on the propensity score      (R: MatchIt)
  regression adjust  LinearRegression                  (R: lm)
  doubly-robust AIPW combines the outcome + propensity models
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from download_data import ensure_hotel_cancellation

NUM = ["lead_time", "booking_changes", "previous_cancellations",
       "previous_bookings_not_canceled", "is_repeated_guest", "adults",
       "children", "babies", "required_car_parking_spaces",
       "total_of_special_requests", "adr", "days_in_waiting_list"]
CAT = ["hotel", "market_segment", "deposit_type", "customer_type"]


def smd(x, T, w=None):
    """Standardized mean difference — covariate balance diagnostic."""
    if w is None:
        mt, mc, vt, vc = x[T == 1].mean(), x[T == 0].mean(), x[T == 1].var(), x[T == 0].var()
    else:
        mt = np.average(x[T == 1], weights=w[T == 1]); mc = np.average(x[T == 0], weights=w[T == 0])
        vt = np.average((x[T == 1] - mt) ** 2, weights=w[T == 1])
        vc = np.average((x[T == 0] - mc) ** 2, weights=w[T == 0])
    return (mt - mc) / np.sqrt((vt + vc) / 2 + 1e-12)


def ipw_ate(Y, T, ps):                                   # inverse propensity weighting
    wt, wc = T / ps, (1 - T) / (1 - ps)
    return np.sum(wt * Y) / np.sum(wt) - np.sum(wc * Y) / np.sum(wc)


def matching_att(Y, T, ps):                              # 1-NN matching on propensity
    tr, co = np.where(T == 1)[0], np.where(T == 0)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(ps[co].reshape(-1, 1))
    _, idx = nn.kneighbors(ps[tr].reshape(-1, 1))
    return (Y[tr] - Y[co[idx.ravel()]]).mean()


def aipw_ate(Y, T, X, ps):                               # doubly-robust
    mu1 = LinearRegression().fit(X[T == 1], Y[T == 1]).predict(X)
    mu0 = LinearRegression().fit(X[T == 0], Y[T == 0]).predict(X)
    s1 = mu1 + T * (Y - mu1) / ps
    s0 = mu0 + (1 - T) * (Y - mu0) / (1 - ps)
    return np.mean(s1 - s0)


def main():
    df = pd.read_csv(ensure_hotel_cancellation())
    df["different_room_assigned"] = (df.reserved_room_type != df.assigned_room_type).astype(int)
    df["children"] = df["children"].fillna(0)

    T = df["different_room_assigned"].values
    Y = df["is_canceled"].values
    X = pd.concat([df[NUM], pd.get_dummies(df[CAT], drop_first=True)], axis=1).astype(float).values
    Xs = StandardScaler().fit_transform(X)

    print(f"n = {len(df):,}   treated (room changed) = {T.mean()*100:.1f}%   "
          f"cancel rate = {Y.mean()*100:.1f}%")
    print(f"\nNaive cancel-rate difference (changed - not): {(Y[T==1].mean()-Y[T==0].mean())*100:+.2f} pp"
          "  <- confounded")

    ps = np.clip(LogisticRegression(max_iter=2000).fit(Xs, T).predict_proba(Xs)[:, 1], 0.01, 0.99)
    w = T / ps + (1 - T) / (1 - ps)
    lead = df["lead_time"].values
    print(f"balance |SMD(lead_time)|: raw {abs(smd(lead,T)):.3f} -> IPW-weighted {abs(smd(lead,T,w)):.3f}")

    print("\n=== Causal effect of room reassignment on cancellation ===")
    print(f"IPW ATE              : {ipw_ate(Y,T,ps)*100:+.2f} pp")
    print(f"Matching ATT         : {matching_att(Y,T,ps)*100:+.2f} pp")
    print(f"Regression-adjusted  : {LinearRegression().fit(np.column_stack([T,Xs]),Y).coef_[0]*100:+.2f} pp")
    print(f"AIPW (doubly robust) : {aipw_ate(Y,T,Xs,ps)*100:+.2f} pp")
    print("\nLesson: the naive association is heavily confounded (room changes happen near")
    print("check-in, when guests rarely cancel). Adjustment shrinks it toward the truth.")


if __name__ == "__main__":
    main()
