# A/B Testing & Causal Inference Toolkit

A small, production-minded toolkit for the question every data team eventually
faces: **"this metric moved — was it the change, or was it the people?"**

When you can randomize, an A/B test answers that cleanly. When you can't — the
feature already rolled out, randomization broke, or the data is observational —
a naive comparison is **confounded** and can be wildly wrong. This repo does
both halves and, crucially, **validates them against a known ground-truth
effect** so the methods are checkable, not just plausible.

The running example is an e-commerce "new checkout" change with a true effect we
control (`+$3.00` revenue/user, `+3pp` conversion). Every estimator is judged on
whether it recovers that number.

## What it does

- **A/B analysis** (`src/ab_test.py`) — two-proportion z-test (conversion) and
  Welch's t-test (revenue), each with a proper difference confidence interval.
- **Sample Ratio Mismatch guard** — a chi-square check that the traffic split
  matches design. A failing SRM means the experiment is broken; it's checked
  *before* any result is read (the most common silent-invalidation bug in real A/B).
- **Power & planning** — sample size for a target lift, and the minimum
  detectable effect (MDE) at the current sample size.
- **CUPED variance reduction** — uses a pre-experiment covariate to strip out
  pre-existing variance, reaching significance faster without more traffic
  (~20% variance removed here).
- **Causal inference** (`src/causal.py`) for non-randomized assignment:
  propensity scores, covariate-balance diagnostics (standardized mean
  differences), **IPW**, and **AIPW** (augmented IPW — doubly robust), all with
  bootstrap confidence intervals.
- **Ground-truth validation** (`src/simulate.py`, `src/analyze.py`) — two
  scenarios from one population model, so a real number exists to check against.

## Why these choices (design notes)

- **One known ground truth, end to end.** A stats toolkit you can't check
  against a controlled answer just produces confident-looking output. Here the
  naive estimate is *deliberately* biased by confounding, and the value of IPW/
  AIPW is that they recover the planted effect — provably, not rhetorically.
- **SRM and balance before effects.** Both the A/B and causal paths gate on a
  validity check first (split integrity / covariate balance) before reporting a
  number. An effect size from an invalid experiment is worse than no number.
- **Doubly robust by default.** AIPW stays consistent if *either* the propensity
  model or the outcome model is correct — a sharper bet than betting everything
  on one model being right.
- **Confidence intervals, not point estimates.** Every causal estimate ships
  with a bootstrap CI. A point estimate with no uncertainty is a decision waiting
  to go wrong.
- **The honest caveat is in the code.** All adjustment is for *measured*
  confounders; unmeasured confounding can't be fixed by reweighting, and the
  report says so. That limit is the whole reason A/B (when feasible) beats
  observational causal inference.

## Run it

```bash
pip install -r requirements.txt

# run everything, print the report (no data files needed — it's simulated):
python src/analyze.py

# also save machine-readable results to results/*.json:
python src/analyze.py --save

# bigger / smaller sample:
python src/analyze.py --n 100000
```

You can also dump the sample datasets to CSV (`data/experiment_*.csv`):

```bash
python src/simulate.py
```

## Example output

```
================================================================
A/B TEST  —  randomized experiment (new checkout)
================================================================
SRM guard         : split (29860, 30140)  p=0.253  ->  pass
Conversion lift   : +2.87pp  (truth +3.00pp)  95% CI [+2.11, +3.63]pp  p=0.0000
Revenue lift      : $+3.03/user  (truth $+3.00)  95% CI [$+2.80, $+3.27]  p=0.0000
CUPED             : variance -20.0%  (lift $+3.03 -> $+3.06)
Planning          : base 34.5%  n/arm for +1pp = 35,729  MDE@current n = 1.089pp

================================================================
CAUSAL  —  same effect, but assignment is CONFOUNDED
================================================================
Covariate balance : max|SMD| 0.389 (raw) -> 0.002 (IPW-weighted)
Truth ATE         : $3.00
  naive diff      : $+6.87  (bias +3.87)   <- confounded, do not ship
  IPW             : $+3.01  (bias +0.01)  95% CI [$2.82, $3.20]
  AIPW (DR)       : $+3.00  (bias -0.00)  95% CI [$2.81, $3.18]
================================================================
```

The takeaway is the bottom block: with confounded assignment the naive
difference is **+$6.87** — more than double the truth — while IPW and AIPW
recover **~$3.00**, and covariate balance improves from `0.389` to `~0.00`.

## Project structure

```
ab-causal-toolkit/
├── src/
│   ├── simulate.py   # synthetic data with a known ground-truth effect
│   ├── ab_test.py    # z-test, t-test, SRM, power/MDE, CUPED
│   ├── causal.py     # propensity, balance, IPW, AIPW, bootstrap CIs
│   └── analyze.py    # orchestrates, prints the report, saves JSON
├── results/          # saved JSON reports (--save)
├── data/             # optional CSV dumps of the simulated experiments
└── requirements.txt
```
