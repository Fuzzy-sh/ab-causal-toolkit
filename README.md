# Causal Inference & A/B Testing on Hotel Bookings

Two ways to answer *"did X actually cause Y?"* on real hotel-booking data — implemented
in Python (a Python translation of the R/tidymodels workflow).

| Question | Data | Can we randomize? | Method |
|---|---|---|---|
| Does a **room reassignment** cause **cancellation**? | `hotel_cancellation.csv` (real, 119k bookings) | ❌ observational | **Propensity scores** → IPW · matching · regression · doubly-robust AIPW |
| Does a **marketing campaign** lift **bookings**? | `hotel_booking_geo_experiment.csv` (geo experiment) | ✅ randomized *geos* | **Time-Based Regression (TBR)** geo-lift |

The two halves illustrate the core distinction in causal data science: when you **can**
randomize, run an experiment and read off the effect; when you **can't**, model the
treatment assignment and adjust for confounding.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` downloads the real cancellation dataset, generates the geo-experiment
dataset, and runs both analyses. Or run each piece on its own:

```bash
python src/causal_inference.py     # observational causal inference
python src/geo_experiment_tbr.py   # geo-experiment A/B test (TBR)
```

---

## 1. Causal inference — `hotel_cancellation.csv`

The real [Hotel Booking Demand dataset](https://www.sciencedirect.com/science/article/pii/S2352340918315191)
(Antonio, Almeida & Nunes, 2019), 119,390 bookings.

- **Treatment** `different_room_assigned` — guest was assigned a room type different from the one reserved
- **Outcome** `is_canceled`
- **Confounders** `lead_time`, `market_segment`, `deposit_type`, `customer_type`, `booking_changes`, `previous_cancellations`, `total_of_special_requests`, `adr`, …

**Result:** the naïve association says room-changed bookings cancel **~36 pp less** — but
that's confounded (room changes mostly happen near check-in, when guests rarely cancel).
After adjusting for confounders the effect shrinks substantially (IPW / matching / AIPW),
the textbook *correlation ≠ causation* correction. Covariate balance (standardized mean
difference) improves from ~0.47 to ~0.13 after weighting.

| Estimator | Effect on cancellation |
|---|---|
| Naïve difference | −36.2 pp |
| IPW | −29.0 pp |
| 1-NN matching | −14.0 pp |
| Regression-adjusted | −19.0 pp |
| Doubly-robust AIPW | −23.9 pp |

## 2. Geo experiment — `hotel_booking_geo_experiment.csv`

A market-level (geo) A/B test in the standard Google geo-lift format: 40 geos randomized
20/20 into control/treatment, 60 baseline days + 30 campaign days.

- **Method — Time-Based Regression (TBR):** fit `treatment ~ control` on the pre-period,
  predict the treatment counterfactual in the test period, and the gap is the causal lift
  (Kerman, Wang & Vaver, Google 2017).

**Result:** a naïve test-period comparison overstates the lift (+14%); TBR recovers
**+12.3%**, matching the **+12% ground-truth effect** injected into the data (z ≈ 25).

---

## Method ↔ tool map (R → Python)

| Step | R / tidymodels | Python (here) |
|---|---|---|
| Propensity model | `glm` / `logistic_reg` | `sklearn.LogisticRegression` |
| Inverse-propensity weighting | `WeightIt` | manual weights |
| Matching | `MatchIt` | `sklearn.NearestNeighbors` |
| Outcome / TBR regression | `lm` | `sklearn.LinearRegression` |
| A/B test statistics | `t.test` / `prop.test` | `scipy.stats` |

## Notes on the data

- `hotel_cancellation.csv` is the **real** public dataset (downloaded on first run; gitignored, ~16 MB).
- `hotel_booking_geo_experiment.csv` is a **faithful synthetic reconstruction** of the
  geo-experiment format with a **known +12% effect**, so the TBR estimate can be checked
  against ground truth. Regenerate it with `python src/generate_geo_data.py`.

## Repo layout

```
causal-ab-hotel/
├── run_all.py
├── requirements.txt
├── data/
│   └── hotel_booking_geo_experiment.csv   # generated (committed)
└── src/
    ├── download_data.py        # fetch the real cancellation dataset
    ├── generate_geo_data.py    # build the geo-experiment dataset
    ├── causal_inference.py     # propensity / IPW / matching / AIPW
    └── geo_experiment_tbr.py   # Time-Based Regression geo-lift
```
