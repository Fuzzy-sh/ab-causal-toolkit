# Data Samples

A quick look at the two datasets in this folder.

---

## `hotel_cancellation.csv` — real Hotel Booking Demand data
**119,390 bookings × 32 columns.** One row = one hotel booking. Target = `is_canceled`
(overall **37%** cancel). Source: Antonio, Almeida & Nunes (2019). Used by
`src/cancellation_analysis.py`.

Sample (the analysis-relevant columns; 4 canceled + 4 kept):

| hotel | is_canceled | lead_time | country | market_segment | deposit_type | customer_type | prev_cancel | reserved → assigned | special_req | adr |
|---|:--:|--:|:--:|---|---|---|:--:|:--:|:--:|--:|
| Resort | **1** | 3 | PRT | Online TA | No Deposit | Transient | 0 | A → A | 2 | 136.33 |
| Resort | **1** | 101 | PRT | Online TA | No Deposit | Transient | 0 | E → E | 2 | 164.00 |
| Resort | **1** | 65 | ISR | Online TA | No Deposit | Transient | 0 | A → A | 0 | 79.00 |
| City | **1** | **365** | **PRT** | **Groups** | **Non Refund** | Transient | **1** | A → A | 0 | 62.80 |
| Resort | 0 | 342 | PRT | Direct | No Deposit | Transient | 0 | C → C | 0 | 0.00 |
| Resort | 0 | 9 | ESP | Online TA | No Deposit | Transient | 0 | A → C | 1 | 88.20 |
| Resort | 0 | 274 | IRL | Offline TA/TO | No Deposit | Transient | 0 | A → A | 2 | 41.33 |
| City | 0 | 24 | FRA | Online TA | No Deposit | Transient | 0 | D → D | 2 | 116.00 |

**How to read it (these are the signals the model finds):**
- **`is_canceled`** — the target (1 = canceled).
- **`lead_time`** — days from booking to arrival. The 4th row is the textbook high-risk case:
  **365 days out, Groups, Non-Refundable, Portugal, 1 prior cancellation** — every red flag, and it canceled.
- **`country = PRT`** (Portugal) dominates the canceled rows — the strongest geographic signal.
- **`reserved → assigned`** room: when they differ (e.g. `A → C`) that's the engineered `different_room_assigned` feature.
- **`total_of_special_requests`** — more requests → more committed guest → less likely to cancel.

*(The full file has 32 columns: also arrival dates, nights, adults/children/babies,
distribution_channel, agent/company, booking_changes, days_in_waiting_list, reservation_status, etc.)*

---

## `hotel_booking_geo_experiment.csv` — generated geo-experiment data
**6,900 rows × 6 columns.** One row = one geo on one day. Used by `src/geo_experiment.py`.

| date | geo | assignment | period | bookings | cost |
|---|--:|---|:--:|--:|--:|
| 2015-01-06 | 1 | control | 0 | 45 | 0.00 |
| 2015-01-07 | 1 | control | 0 | 56 | 0.00 |
| 2015-01-06 | 2 | treatment | 0 | 129 | 0.00 |
| 2015-01-07 | 2 | treatment | 0 | 101 | 0.00 |
| 2015-02-16 | 1 | control | 1 | 61 | 0.00 |
| 2015-02-17 | 1 | control | 1 | 54 | 0.00 |
| 2015-02-16 | 2 | treatment | 1 | 200 | **35.90** |
| 2015-02-17 | 2 | treatment | 1 | 184 | **35.90** |

- **`assignment`** = which geos (control vs treatment); **`period`** = when (0 = pre-ads, 1 = campaign).
- Ads (and therefore `cost > 0`) happen in only one cell: **treatment AND period 1** — see the last two rows.
- `bookings` is the daily KPI/response per geo.
