# Causal Inference & A/B Testing on Hotel Bookings (Python)

A **Python port of Business Science's Learning Lab 89** — *"Causal Inference and A/B
Testing for Data Scientists in R (Feat. Tidymodels)"* by Matt Dancho. Two hotel data
science problems, two techniques, reproduced with `scikit-learn` / `scipy` instead of
`tidymodels`.

| # | Problem | Data | Method |
|---|---|---|---|
| 1 | Does **ad spend** increase **bookings**? | `hotel_booking_geo_experiment.csv` | **Geo experiment** → two-sided t-test (= `lm`) → ATE & ROAS (+ TBR cross-check) |
| 2 | Will reducing **lead time** reduce **cancellations**? | `hotel_cancellation.csv` (real, 119k) | **Association analysis** → penalized logistic regression → log-odds risk → bootstrap CIs |

Problem 1 is a true randomized experiment (markets randomized to control/treatment).
Problem 2 is the *pre-experiment* stage: use modelling to find an actionable, causal-looking
driver and justify designing an experiment.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
```

This downloads the real cancellation dataset, generates the geo-experiment dataset, and
runs both analyses. Or run each on its own:

```bash
python src/geo_experiment.py           # ad-spend A/B test
python src/cancellation_analysis.py    # lead-time cancellation analysis
```

---

## 1. Geo experiment — `hotel_booking_geo_experiment.csv`

A market-level A/B test. Because cookies can no longer track conversions, the "treatment"
(Google display ads) is administered by **geography**: whole geos are randomized to control
or treatment.

| Column | Meaning |
|---|---|
| `date` | daily date (pre-period + experiment window Feb 16 – Mar 15, 2015) |
| `geo` | geographic market id (integer; different cities) |
| `assignment` | `control` (no ads) or `treatment` (ads) |
| `period` | `0` = pre-intervention · `1` = experiment running |
| `bookings` | KPI / response — daily bookings in that geo |
| `cost` | ad spend (0 for control / pre-period; >0 for treated geos during the test) |

**Method:** compare experiment-period bookings, control vs treatment, with a two-sided
t-test. The difference in means is the **average treatment effect (ATE)** — and equals the
coefficient of `lm(bookings ~ assignment)`. Then ROAS = (ATE × #treatment obs) / ad spend.

**Reproduced result** (matches the lab's headline numbers):

| | control | treatment |
|---|---|---|
| mean bookings / geo / day | ~735 | ~832 |

```
ATE ≈ 98 bookings   (95% CI ≈ [12, 184], p ≈ 0.03)   — wide CI: ad effects are noisy
bookings increase ≈ $137k   ad spend ≈ $50k   ROAS ≈ 2.7x
TBR cross-check ≈ +13–14% lift
```

The wide, near-borderline confidence interval is the real lesson — which is why geo tests
are usually followed up with Time-Based Regression / CausalImpact / GeoLift (TBR is included
as a bonus cross-check).

## 2. Cancellation analysis — `hotel_cancellation.csv`

The real [Hotel Booking Demand dataset](https://www.sciencedirect.com/science/article/pii/S2352340918315191)
(Antonio, Almeida & Nunes, 2019): 119,390 bookings, 32 columns, target `is_canceled`.
Key columns used: `lead_time` (days from booking to arrival), `deposit_type`,
`market_segment`, `country`, `previous_cancellations`, `total_of_special_requests`,
plus engineered `total_stay`, `total_guests`, `different_room_assigned`.

**Method:** 37% of bookings cancel (~$30M problem). After feature engineering, bin
`lead_time` into four buckets and fit a **penalized (elastic-net) logistic regression**;
read the lead-time coefficients as log-odds risk, then bootstrap their confidence intervals.

**Reproduced result:**

```
cancellation rate 37.0%   (44,224 cancellations ≈ $30M)
penalized logistic regression AUC ≈ 0.88
lead time 161+ days → ~5x cancellation risk vs the nearest bin
shifting a guest 161+ days → 18–69 days cuts risk ~38%
=> actionable (discount to book sooner) → justifies designing an experiment
```

---

## Method ↔ tool map (R → Python)

| Step | R / tidymodels | Python (here) |
|---|---|---|
| A/B test | `t.test` / `lm` | `scipy.stats.ttest_ind` / `LinearRegression` |
| Geo lift cross-check | `CausalImpact` / `GeoLift` | Time-Based Regression via `LinearRegression` |
| Penalized logistic | `logistic_reg(penalty, mixture)` / `glmnet` | `LogisticRegression(penalty="elasticnet", solver="saga")` |
| Bootstrap CIs | `rsample::bootstraps` | resampling loop + `np.percentile` |

## Notes on the data

- `hotel_cancellation.csv` is the **real** public dataset (downloaded on first run; gitignored, ~16 MB).
- `hotel_booking_geo_experiment.csv` is a **reconstruction** of the members-only course file,
  **calibrated to reproduce the lab's published numbers** (≈718/814 bookings, ATE ≈ 96, ROAS ≈ 2.7).
  Regenerate it with `python src/generate_geo_data.py`.
- Absolute logistic coefficients differ slightly from the lab's (different feature subset /
  reference bin), but the AUC, the $30M framing, and the ~36–38% risk-reduction lesson match.

## Repo layout

```
causal-ab-hotel/
├── run_all.py
├── requirements.txt
├── data/
│   └── hotel_booking_geo_experiment.csv   # generated (committed)
└── src/
    ├── download_data.py          # fetch the real cancellation dataset
    ├── generate_geo_data.py      # build the geo-experiment dataset
    ├── geo_experiment.py         # ad-spend A/B test (t-test, ROAS, TBR)
    └── cancellation_analysis.py  # lead-time logistic regression + bootstrap
```

*Credit: original R lab by [Matt Dancho / Business Science](https://www.youtube.com/watch?v=Otb340lyiAQ). This repo is an independent Python re-implementation for learning.*
