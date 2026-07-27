# Causal Inference & A/B Testing on Hotel Bookings

Two hotel problems that sit at different rungs of the causal ladder, and the methods each
one actually needs.

| # | Problem | Data | Stage | Method |
|---|---|---|---|---|
| 1 | Does **ad spend** increase **bookings**? | synthetic geo experiment | **intervention** | Geo experiment → t-test / regression → ATE & ROAS, time-based regression, **simulation power analysis** |
| 2 | Will reducing **lead time** reduce **cancellations**? | real public dataset, 119k bookings | **association** | Penalised logistic regression → log-odds risk → bootstrap CIs |

Problem 1 is a true randomised experiment. Problem 2 is the *pre-experiment* stage: use
modelling to find an actionable driver worth spending an experiment on.

---

## The finding worth reading

The geo experiment recovers an almost exactly correct point estimate — and still fails to
reach significance:

```
true effect built into the data : 70.4 bookings/geo/day  (11% lift)

difference in means (t-test)    : ATE 71.6   95% CI [-3.1, 146.3]   p = 0.060
time-based regression (TBR)     : +11.3% lift
```

The estimate is right. The confidence interval spans zero. A team reading only the p-value
would conclude "ads don't work" and cut the budget — on an experiment that was **never
capable of detecting the effect in the first place.**

`src/power_analysis.py` shows this was predictable before spending a dollar. Simulating the
whole design end-to-end, inheriting the skewed market sizes and the balancing rule:

| Markets per arm | Minimum detectable effect (80% power) |
|---:|---:|
| 30 | 20.3% |
| 60 | **14.9%** |
| 120 | 11.5% |
| 250 | 8.5% |

The design ships **60 markets per arm → MDE ≈ 15%**, against a true effect of **11%**. Power
at the real effect size is **0.36**. The experiment was a coin flip, and no amount of careful
analysis afterwards fixes that.

**Two conclusions that generalise:**

1. **Run the power analysis before the experiment, by simulation.** Geo data breaks textbook
   sample-size formulas — market sizes are heavily skewed, so variance is driven by which arm
   the large metros land in rather than by the market count. Simulating the actual design
   inherits that automatically.
2. **Use the pre-period.** The t-test discards it and lands on p = 0.060. TBR fits the
   control→treatment relationship before the intervention and projects a counterfactual
   through the test window, recovering +11.3% against a true 11%. When pre-intervention data
   exists, throwing it away is leaving precision on the table.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
```

Generates the geo dataset, downloads the real cancellation dataset, and runs everything. Or
individually:

```bash
python src/generate_geo_data.py     # build the geo-experiment dataset
python src/geo_experiment.py        # ad-spend A/B test (t-test, regression, ROAS, TBR)
python src/power_analysis.py        # design analysis: power curves and MDE
python src/cancellation_analysis.py # lead-time logistic regression + bootstrap
```

---

## 1. Geo experiment

When cookie-based attribution breaks, you can no longer tie a web impression to a booking
per user. The standard workaround is to randomise **whole geographic markets** and serve ads
only in treated ones. The unit of analysis becomes the geo-day.

| Column | Meaning |
|---|---|
| `date` | daily date (pre-period + 35-day test window) |
| `geo` | market id |
| `assignment` | `control` (never ads) or `treatment` (ads during the test) |
| `period` | `0` = pre-intervention · `1` = experiment running |
| `bookings` | KPI — daily bookings in that market |
| `cost` | ad spend (0 for control and for the pre-period) |

`assignment` and `period` are two separate dimensions — a 2×2 design. Ads run in exactly one
cell: treatment **and** period 1. Control markets exist in period 1 too, ad-free, so
`period == 1` alone does not mean "treated". Getting this wrong is the most common way a geo
analysis silently measures seasonality instead of advertising.

**Why the data is synthetic.** Real geo-experiment data is commercially sensitive and
essentially never published. Simulating it has a second advantage: the true effect is known,
so the estimators can be *scored* rather than merely compared to each other. The generator
(`src/generate_geo_data.py`) documents every parameter and deliberately builds in the three
things that make these tests hard — skewed market sizes, shared seasonality, and an effect
small relative to between-geo variance.

## 2. Cancellation analysis

The real [Hotel Booking Demand dataset](https://www.sciencedirect.com/science/article/pii/S2352340918315191)
(Antonio, Almeida & Nunes, 2019): 119,390 bookings, 32 columns, target `is_canceled`.

**Method.** 37% of bookings cancel (~$30M). After feature engineering, bin `lead_time` into
four buckets and fit a penalised (elastic-net) logistic regression; read the lead-time
coefficients as log-odds risk, then bootstrap their confidence intervals.

```
cancellation rate 37.0%   (44,224 cancellations ≈ $30M)
penalised logistic regression AUC ≈ 0.88
lead time 161+ days → ~5x cancellation risk vs the nearest bin
shifting a guest 161+ days → 18–69 days cuts risk ~38%
```

This is an **association** result, not a causal one, and the distinction is the point:
long-lead-time bookings may cancel more *because* of the lead time, or because the kind of
traveller who books eleven months ahead differs systematically. The analysis cannot separate
those. What it does is identify a lever worth the cost of an experiment — which is exactly
what Problem 1 is.

## Repo layout

```
causal-ab-hotel/
├── run_all.py
├── requirements.txt
├── data/
│   ├── hotel_booking_geo_experiment.csv   # generated (committed)
│   └── power_curve.csv                    # generated by power_analysis.py
└── src/
    ├── download_data.py          # fetch the real cancellation dataset
    ├── generate_geo_data.py      # build the geo-experiment dataset
    ├── geo_experiment.py         # t-test, regression, ROAS, TBR
    ├── power_analysis.py         # simulation power curves + MDE
    └── cancellation_analysis.py  # lead-time logistic regression + bootstrap
```

## Limitations

- **The geo data is my own simulation.** It demonstrates methodology; it cannot validate it
  on real advertising data, where interference between neighbouring markets and non-random
  ad delivery both matter and are not modelled here.
- **No spillover.** Markets are assumed independent. Real geos leak — people travel, and
  media footprints do not respect market boundaries — which biases the ATE toward zero.
- **Problem 2 is associational.** Bootstrap intervals quantify sampling uncertainty, not
  confounding. The lead-time effect is a hypothesis to test, not an established cause.
- **Single scenario.** Power results are specific to this skew and effect size; the curves
  should be regenerated for any real design.

*Methodology follows standard geo-experiment practice (matched-market assignment, time-based
regression counterfactuals); Problem 2 uses the public Antonio, Almeida & Nunes (2019)
dataset, cited above.*
