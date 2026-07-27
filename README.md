# A/B Testing & Causal Inference Toolkit

Every data team eventually faces the same question: **"this metric moved — was it the
change, or was it the people?"**

The right method depends entirely on what you were able to randomise, and that is usually
decided by constraints outside your control. This repo works through three situations, each
validated against a **known ground-truth effect** so the estimators can be scored rather
than merely compared to one another.

| Situation | What you can randomise | Method | Where |
|---|---|---|---|
| Clean experiment | individual users | z-test / t-test, SRM guard, power & MDE, CUPED | `src/ab_test.py` |
| Randomisation impossible or broken | nothing — data is observational | propensity scores, balance diagnostics, IPW, AIPW | `src/causal.py` |
| Per-user attribution impossible | whole geographic markets | geo experiment, time-based regression, simulation power analysis | `src/geo/` |

**📓 Start here:** [`notebooks/01_ab_and_causal_walkthrough.ipynb`](notebooks/01_ab_and_causal_walkthrough.ipynb)
walks through every method with commentary and rendered output — including two
demonstrations the scripts don't show: a direct test of whether "doubly robust" is real, and
what happens when a confounder is unmeasured.

```bash
pip install -r requirements.txt
python run_all.py            # everything
python run_all.py --user     # user-level halves only
python run_all.py --geo      # geo-level half only
```

---

## Part 1 — User level

The running example is an e-commerce checkout change with a true effect we control
(**+$3.00** revenue/user, **+3pp** conversion). Every estimator is judged on whether it
recovers that number.

```
================================================================
A/B TEST  —  randomized experiment (new checkout)
================================================================
SRM guard         : split (29860, 30140)  p=0.253  ->  pass
Conversion lift   : +2.87pp  (truth +3.00pp)  95% CI [+2.11, +3.63]pp
Revenue lift      : $+3.03/user  (truth $+3.00)  95% CI [$+2.80, $+3.27]
CUPED             : variance -20.0%
Planning          : n/arm for +1pp = 35,729   MDE@current n = 1.089pp

================================================================
CAUSAL  —  same effect, but assignment is CONFOUNDED
================================================================
Covariate balance : max|SMD| 0.389 (raw) -> 0.002 (IPW-weighted)
Truth ATE         : $3.00
  naive diff      : $+6.87  (bias +3.87)   <- confounded, do not ship
  IPW             : $+3.01  (bias +0.01)  95% CI [$2.82, $3.20]
  AIPW (DR)       : $+3.00  (bias -0.00)  95% CI [$2.81, $3.18]
```

With confounded assignment the naive difference is **more than double the truth**, while
IPW and AIPW recover ~$3.00 and covariate balance improves from 0.389 to ~0.00.

**Design notes.**

- **SRM and balance before effects.** Both paths gate on a validity check — split integrity,
  covariate balance — before any effect is reported. An effect size from an invalid
  experiment is worse than no number.
- **Doubly robust by default.** AIPW stays consistent if *either* the propensity model or
  the outcome model is right, which is a sharper bet than staking everything on one.
- **Intervals, not point estimates.** Every causal estimate ships with a bootstrap CI.
- **The honest limit is in the code.** All adjustment is for *measured* confounders.
  Unmeasured confounding cannot be reweighted away — which is the whole reason a real
  experiment beats observational inference when you can run one.

## Part 2 — Geo level

Cookie deprecation broke per-user conversion attribution: you can no longer tie a web
impression to a booking for an individual. The standard workaround is to randomise **whole
markets** and serve ads only in treated ones, making the geo-day the unit of analysis.

The headline result is a cautionary one — the estimate is nearly exact, and the experiment
still fails:

```
true effect                     : 70.4 bookings/geo/day  (11% lift)

difference in means (t-test)    : ATE 71.6   95% CI [-3.1, 146.3]   p = 0.060
time-based regression (TBR)     : +11.3% lift
```

A team reading only the p-value concludes "ads don't work" and cuts the budget — on a
campaign that worked. `src/geo/power_analysis.py` shows this was predictable before spending
anything:

| Markets per arm | Minimum detectable effect (80% power) |
|---:|---:|
| 30 | 20.3% |
| 60 | **14.9%** |
| 120 | 11.5% |
| 250 | 8.5% |

The design ships **60 markets per arm → MDE ≈ 15%** against a true effect of **11%**, so
power at the real effect size is **0.36**. The experiment was a coin flip, and no amount of
careful analysis afterwards repairs that.

**Two conclusions that generalise.**

1. **Estimate power by simulation, before the experiment.** Geo data breaks textbook
   sample-size formulas: market sizes are heavily skewed, so variance is driven by which arm
   the large metros land in rather than by the market count. Re-running the whole design
   under a known lift inherits that automatically.
2. **Use the pre-period.** The t-test discards it and lands at p = 0.060. TBR fits the
   control→treatment relationship before the intervention and projects a counterfactual
   through the test window, recovering +11.3% against a true 11%. Discarding
   pre-intervention data is leaving precision on the table.

### The pre-experiment stage

`src/geo/cancellation_analysis.py` covers what comes *before* an experiment: finding a lever
worth paying to test. On the real
[Hotel Booking Demand dataset](https://www.sciencedirect.com/science/article/pii/S2352340918315191)
(Antonio, Almeida & Nunes, 2019; 119,390 bookings), 37% of bookings cancel — roughly a $30M
problem:

```
penalised logistic regression AUC ≈ 0.88
lead time 161+ days -> ~5x cancellation risk vs the nearest bin
shifting a guest 161+ days -> 18-69 days cuts risk ~38%
```

This is an **association**, not a cause, and the distinction is the point: long-lead bookings
may cancel more *because* of the lead time, or because travellers who book eleven months
ahead differ systematically. The analysis cannot separate those — which is exactly why the
next step is an experiment, and why Part 2 exists.

## Project structure

```
ab-causal-toolkit/
├── notebooks/
│   └── 01_ab_and_causal_walkthrough.ipynb   # narrated walkthrough with outputs
├── run_all.py                    # both halves, or --user / --geo
├── src/
│   ├── simulate.py               # synthetic users with a known ground-truth effect
│   ├── ab_test.py                # z-test, t-test, SRM, power/MDE, CUPED
│   ├── causal.py                 # propensity, balance, IPW, AIPW, bootstrap CIs
│   ├── analyze.py                # orchestrates part 1, prints report, saves JSON
│   └── geo/
│       ├── generate_geo_data.py  # synthetic geo experiment, true lift hidden
│       ├── geo_experiment.py     # t-test, regression equivalence, ROAS, TBR
│       ├── power_analysis.py     # simulation power curves + MDE
│       ├── cancellation_analysis.py
│       ├── download_data.py
│       └── run_geo.py
├── docs/geo_experiments.md       # extended notes on the geo half
├── data/                         # generated + downloaded datasets
└── results/                      # saved JSON reports (--save)
```

## Limitations

- **Synthetic data demonstrates methodology; it does not validate it.** Both ground-truth
  scenarios are simulations of my own construction. They show the estimators recover a
  planted effect — not that they will on real data with unmodelled structure.
- **Measured confounders only.** IPW and AIPW adjust for what is observed. Unmeasured
  confounding remains, and no amount of reweighting fixes it.
- **No geo spillover.** Markets are treated as independent. Real geos leak — people travel,
  media footprints ignore market boundaries — which biases the geo ATE toward zero.
- **The cancellation result is associational.** Bootstrap intervals quantify sampling
  uncertainty, not confounding.
- **Single scenario per method.** Power curves and bias figures are specific to these
  parameters and should be regenerated for any real design.

*Part 2 follows standard geo-experiment practice (matched-market assignment, time-based
regression counterfactuals). The cancellation dataset is the public Antonio, Almeida &
Nunes (2019) release, cited above.*

## License

MIT


## Two results worth the click

From the notebook, both checking claims rather than repeating them:

**Is "doubly robust" real?** Break each model in turn and see what survives.

| Scenario | IPW bias | AIPW bias |
|---|---:|---:|
| both models correct | +0.11 | +0.10 |
| propensity model broken | **+3.93** | **+0.11** |
| outcome model broken | +0.11 | +0.11 |
| both broken | +3.93 | +3.93 |

AIPW tolerates *either* single failure. Neither method survives both — "doubly robust" means
one of two, not assumption-free, and that last row is why the claim is worth testing.

**What unmeasured confounding does.** Hide a real confounder from the estimator:

```
IPW with all confounders observed : $+3.11   (bias +0.11)
IPW with confounders hidden       : $+6.93   (bias +3.93)
balance on the variables we DID observe: max |SMD| = 0.0006  -> looks perfectly balanced
```

The diagnostic passes and the estimate is still wrong, because balance can only ever be
checked on variables you have. This is the entire argument for randomising when you can.
