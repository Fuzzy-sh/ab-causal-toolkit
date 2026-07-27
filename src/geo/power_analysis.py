"""Design analysis for the geo experiment: how many markets do you actually need?

Motivation
----------
`geo_experiment.py` analyses one experiment after the fact. The more consequential question
comes earlier: *is this design capable of detecting the effect we care about at all?* A geo
test that runs for a month, spends real money, and returns a confidence interval spanning
zero has not produced "no effect" -- it has produced no information, and that outcome is
usually predictable in advance.

The obstacle is that geo-level data breaks the textbook power formula. Standard sample-size
calculations assume roughly exchangeable units, but market sizes are heavily skewed: a
handful of metros dominate the totals, so the variance of a difference in means is driven by
which arm the big markets land in, not by the number of markets. The usual normal
approximation is therefore optimistic.

So power is estimated by **simulation** instead: re-run the whole experiment many times
under a known lift and count how often the analysis declares significance. That
automatically inherits the skew, the balancing rule, and the Poisson noise from the
generator, with no distributional assumption.

Two outputs:

* **Power curve** -- detection probability against true lift, for several market counts.
* **Minimum detectable effect (MDE)** -- the smallest lift detectable with 80% power at a
  given number of markets, which is the number to argue about before committing budget.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import generate_geo_data as gen


def simulate_once(n_per_arm: int, true_lift: float, n_days: int, rng,
                  mean_bookings: float = gen.MEAN_BOOKINGS_PER_GEO,
                  skew_sigma: float = gen.SKEW_SIGMA,
                  alpha: float = 0.05) -> tuple[bool, float]:
    """Run one synthetic experiment; return (significant?, estimated ATE).

    Mirrors the generator's structure -- skewed market sizes, size-balanced arms, Poisson
    daily counts -- but only for the experiment window, since the pre-period does not enter
    the difference-in-means estimator.
    """
    n = 2 * n_per_arm
    base = rng.lognormal(mean=0.0, sigma=skew_sigma, size=n)
    base = base / base.mean() * mean_bookings

    # same greedy size-balancing rule the generator uses
    arm = np.empty(n, dtype=int)          # 0 = control, 1 = treatment
    s0 = s1 = c0 = c1 = 0
    for idx in np.argsort(base)[::-1]:
        if c0 < n_per_arm and (s0 <= s1 or c1 >= n_per_arm):
            arm[idx], s0, c0 = 0, s0 + base[idx], c0 + 1
        else:
            arm[idx], s1, c1 = 1, s1 + base[idx], c1 + 1

    lam = base * np.where(arm == 1, 1 + true_lift, 1.0)
    draws = rng.poisson(np.repeat(lam[:, None], n_days, axis=1))   # geo x day

    ctrl = draws[arm == 0].ravel()
    treat = draws[arm == 1].ravel()
    t, p = stats.ttest_ind(treat, ctrl, equal_var=False)
    return bool(p < alpha), float(treat.mean() - ctrl.mean())


def power_at(n_per_arm: int, true_lift: float, n_sims: int = 400,
             n_days: int = 35, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    hits, ates = [], []
    for _ in range(n_sims):
        sig, ate = simulate_once(n_per_arm, true_lift, n_days, rng)
        hits.append(sig); ates.append(ate)
    return {"n_per_arm": n_per_arm, "true_lift": true_lift,
            "power": float(np.mean(hits)),
            "mean_ate": float(np.mean(ates)),
            "se_ate": float(np.std(ates))}


def power_curve(arm_sizes=(30, 60, 120, 250),
                lifts=(0.02, 0.05, 0.08, 0.11, 0.15, 0.20),
                n_sims: int = 300, n_days: int = 35) -> pd.DataFrame:
    rows = [power_at(n, l, n_sims=n_sims, n_days=n_days, seed=hash((n, l)) % 2**31)
            for n in arm_sizes for l in lifts]
    return pd.DataFrame(rows)


def mde(n_per_arm: int, target_power: float = 0.80, n_sims: int = 300,
        n_days: int = 35, lo: float = 0.01, hi: float = 0.40,
        tol: float = 0.005) -> float:
    """Smallest true lift reaching `target_power`, found by bisection on the power curve."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        p = power_at(n_per_arm, mid, n_sims=n_sims, n_days=n_days,
                     seed=hash((n_per_arm, round(mid, 4))) % 2**31)["power"]
        if p < target_power:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    print("=" * 72)
    print("DESIGN ANALYSIS — is this experiment capable of answering the question?")
    print("=" * 72)

    curve = power_curve()
    pivot = curve.pivot(index="true_lift", columns="n_per_arm", values="power")
    print("\nPower (probability of detecting the effect at alpha=0.05, 35-day test)")
    print("rows = true lift, columns = markets per arm\n")
    print(pivot.round(2).to_string())

    print("\nMinimum detectable effect at 80% power:")
    for n in (30, 60, 120, 250):
        m = mde(n)
        print(f"  {n:4d} markets/arm  ->  MDE ~ {m*100:5.1f}% lift "
              f"({m*gen.MEAN_BOOKINGS_PER_GEO:5.1f} bookings/geo/day)")

    n_used = gen.N_TREAT
    m_used = mde(n_used)
    print(f"\nThe shipped design uses {n_used} markets per arm, so it can detect roughly a "
          f"{m_used*100:.0f}% lift.")
    print(f"The true effect built into the data is {gen.TRUE_LIFT*100:.0f}% — "
          f"{'above' if gen.TRUE_LIFT > m_used else 'below'} that threshold, which is why the "
          f"headline result {'clears' if gen.TRUE_LIFT > m_used else 'fails'} significance "
          f"but only just.")

    out = Path(__file__).resolve().parents[2] / "data" / "power_curve.csv"
    curve.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
