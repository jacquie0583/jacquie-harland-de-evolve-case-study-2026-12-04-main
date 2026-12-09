# Evolve Data Engineering Case Study — Solution

Two deliverables, connected end-to-end:

1. **`src/modify_me_proba_checkin.py`** — batch churn inference: loads the serialized
   LogisticRegression + StandardScaler, scores `src/data/listing-churn-data.csv`, and writes
   `src/data/churn_probabilities.csv` (the table the SQL joins to).
2. **`src/modify_me_avail_occ_perc.sql`** — monthly **Available Occupancy %** per listing for
   **Apr–Jul 2023**, restricted to listings with `churn_probability < 0.05`.

Supporting artifact: `src/01_profile_data.py` — the profiling script run before any logic was
written (findings summarized below; it is the evidence base for every assumption in this README).

## How to Run

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                  # uses pyproject.toml (pandas, scikit-learn)
```

Requires Python ≥ 3.12 (per `pyproject.toml`).

### 2. Churn scoring (Python)

```bash
python src/modify_me_proba_checkin.py
```

All file paths are anchored to the script's own location (`Path(__file__).resolve().parent`), so
it runs from any working directory; a `try/except NameError` fallback additionally lets it run in
interactive/REPL contexts (where `__file__` is undefined). Output:
`src/data/churn_probabilities.csv` — 15 rows, `listing_id, churn_probability`.

### 3. Available Occupancy % (SQL)

The query is engine-agnostic ANSI SQL (validated in both Databricks/Spark and DuckDB — identical
results; uses only `date + integer`
arithmetic, `EXTRACT`, `NULLIF`, and a `VALUES` list — no dialect-specific date functions).
It expects three tables: `listings`, `bookings`, and `churn_probabilities` (from step 2) —
`daily_calendar` is deliberately unused (see A1). Example end-to-end run with DuckDB:

```sql
-- duckdb evolve.duckdb
CREATE OR REPLACE TABLE listings AS
SELECT CAST(listing_id AS INT)                          AS listing_id,
       CAST(listing_activation_date AS DATE)            AS listing_activation_date,
       CAST(listing_resign_date AS DATE)                AS listing_resign_date
FROM read_csv('src/data/listings.csv', header = true);

CREATE OR REPLACE TABLE bookings AS
SELECT CAST(booking_id AS INT)   AS booking_id,
       CAST(listing_id AS INT)    AS listing_id,
       CAST(created_date AS DATE) AS created_date,
       CAST(checkin_date AS DATE) AS checkin_date,
       CAST(checkout_date AS DATE) AS checkout_date,
       CAST(cancelled AS INT)      AS cancelled,
       type
FROM read_csv('src/data/bookings.csv', header = true);

CREATE OR REPLACE TABLE churn_probabilities AS
SELECT CAST(listing_id AS INT)          AS listing_id,
       CAST(churn_probability AS DOUBLE) AS churn_probability
FROM read_csv('src/data/churn_probabilities.csv', header = true);

.read src/modify_me_avail_occ_perc.sql
```

(`src/data/churn_probabilities.csv` is a generated intermediate — see Repo Hygiene — regenerate
it with step 2 before running the SQL.)

## Data Profile (built first, drives every decision)

Toy-scale dataset: 5 listings, 5 bookings, 15 churn rows, 10 numeric features (no nulls).
Key findings from `01_profile_data.py`:

* **`daily_calendar` is a decoy**: 5 rows, 2023-01-01..05 only. It cannot serve as the date spine
  for Apr–Jul; the query generates its own spine.
* Bookings include cancelled rows of both types; 2 of 5 span month boundaries; one stay is 58 nights.
* `listing_resign_date` exists for exactly one listing (2022-06-07, before the window);
  two listings activate mid-window (2023-04-26 and 2023-07-01).
* 10 of the 15 scored `listing_id`s do not exist in `listings.csv`.
* The pickles were saved with scikit-learn 1.1.3; the scaler's `feature_names_in_` matches the
  10 CSV feature columns in order; the model's `classes_ = [0, 1]`.

## Assumptions & Design Decisions

**A1 — Generated date spine.** `daily_calendar` (5 rows, January only) is not the analysis spine.
The query builds Apr 1–Jul 31 from four month anchors × a `VALUES(1..31)` day list with a
month-match overflow filter — no recursion, no dialect-specific functions.

**A2 — Checkout-exclusive nights.** A booking occupies nights `checkin_date <= night <
checkout_date`: the checkout day is the turnover day, not a stay night. This also makes
month attribution exact — each night lands in exactly one month, so multi-month stays (the
58-night booking) contribute to every month they touch.

**A3 — Cancelled bookings never existed.** `cancelled = 0` is applied to guest and owner bookings
**before** nightly expansion, per the starter's own comment ("excluding cancelled bookings"):
a cancelled booking never occupied or blocked the calendar. Filtering before expansion also makes
re-booking overlap deduplication unnecessary; a `DISTINCT` on (listing, night, type) additionally
guards against double-counting overlaps among active bookings (measured: none in this data).

**A4 — Available Nights follow the case's literal definition.** *Total days in the month not
blocked by an active owner booking.* Activation and resignation dates do **not** constrain
availability. This is the case's stated formula, so the deliverable implements it as written.

  *Documented variant (live-window policy):* restrict the spine to nights the listing was actually
  on the platform (`stay_date >= listing_activation_date` and `resign_date IS NULL or
  stay_date < resign_date` — the exact replacement `JOIN` is preserved as a comment in the SQL).
  Its impact on this data: listing 2 (resigned 2022-06-07) drops out entirely (its 58-night
  booking was the only month-spanning guest stay), listing 4's May booking (which predates its
  2023-07-01 activation) drops out, and listing 3's April owner block clips from 4 to 3 nights.
  Every non-zero result in the literal answer disappears under this variant — which is the
  evidence that the literal definition matches the case's intent. Both readings are documented
  rather than silently choosing one.

**A5 — Resignation boundary convention.** Under the live-window variant, the resignation day
itself is treated as not listed (`<`, not `<=`). No effect on this dataset (the one resignation
predates the window), stated for completeness.

**A6 — Churn join direction.** `listings INNER JOIN churn_probabilities` — never the reverse:
10 of 15 churn rows belong to listings absent from `listings.csv`, and joining from the listings
side keeps them from appearing. Filter `churn_probability < 0.05` keeps listings 1–4, excludes
listing 5 (0.145).

**A7 — Column naming.** The case text calls the output `probability_to_churn`; the starter Python
scaffold names it `churn_probability`, and the SQL joins on that name. Starter naming was kept
for consistency across the two files (noted here so the mismatch is explained).

**A8 — Inference hygiene.** `listing_id` is held aside and never enters the scaler or model
(no ID leakage into features); the scaler's `.transform()` is used — never `.fit_transform()`
(re-fitting on inference data would silently recompute the scaling statistics); feature order
was verified against `scaler.feature_names_in_`; `predict_proba()[:, 1]` is safe because the
pickle's own `classes_` was read and confirmed to be `[0, 1]` (no alphabetical class-flip risk).

**A9 — sklearn version skew.** The artifacts were pickled under scikit-learn 1.1.3; the runtime
(per `pyproject.toml`, Python ≥ 3.12) uses a newer version, emitting
`InconsistentVersionWarning`. Pinning 1.1.3 is impossible (it supports only Python ≤ 3.11), so
the warning is suppressed **and its harmlessness is proven**: a manual sigmoid computed from the
model's own `coef_`/`intercept_` reproduces `predict_proba` exactly (max difference 0.00e+00).

**A10 — Numerical safety.** `NULLIF(available_nights, 0)` guards the division (a fully
owner-blocked month yields NULL occupancy, not a crash); `100.0 *` first prevents integer
division on engines that would truncate it; zero-booking months are preserved (0.0%, not
dropped) because the spine `LEFT JOIN`s bookings.

**A11 — Data quality observations, flagged not silently filtered.** Under the literal formula,
listing 2 reports 2023 occupancy despite resigning in 2022, and listing 4 has a booking dated
before its activation. Both are legitimate rows under the stated metric; both are exactly what
the live-window variant in A4 would address. In production these would be freshness/consistency
tests (see Production Notes), not ad-hoc filters.

## Validation

* **Churn scores**: reproduced three ways — `predict_proba`, a manual sigmoid from the model's
  coefficients (identical to floating-point precision), and repeated execution across two
  environments (local PyCharm, Databricks) — all 15 rows agree exactly.
* **Occupancy SQL**: the query's output was compared row-by-row against an independent pandas
  implementation of the same policy — all 16 rows identical on every metric; invariants hold
  (occupancy within [0%, 100%] or NULL; guest nights ≤ available nights).
* **Cross-engine execution**: the same SQL file produces the identical 16-row result in Spark
  (Databricks) and DuckDB (local) — the portability claim is tested, not asserted.
* **Hand-trace**: listing 2's 58-night booking (2023-04-11 → 2023-06-08) expands by hand to
  20 + 31 + 7 nights across April/May/June — matching the SQL exactly (66.67% / 100% / 23.33%).

## Results (Apr–Jul 2023, churn < 0.05 → listings 1–4)

| listing | Apr | May | Jun | Jul |
| --- | --- | --- | --- | --- |
| 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| 2 | 66.67% | 100.00% | 23.33% | 0.00% |
| 3 | 0.00% (4 owner-blocked nights) | 0.00% | 0.00% | 0.00% |
| 4 | 0.00% | 9.68% | 0.00% | 0.00% |

## Production Notes

In Evolve's stack (dbt + Snowflake) this becomes: `stg_bookings`/`stg_listings` staging models,
an `int_listing_nights` spine expansion, and `fct_available_occupancy_monthly` as an incremental
model keyed on (listing_id, month). The assumptions become dbt tests: `guest_nights <=
available_nights`, occupancy in [0,1], `not_null` on the spine, plus source-freshness checks.
Model scoring moves to a Model Serving endpoint or a scheduled job writing to a feature table,
replacing the pickles-on-disk pattern.

## Repo Hygiene

Add to `.gitignore` (and `git rm --cached` anything already tracked):

```
.DS_Store
__pycache__/
.venv/
.idea/
src/data/churn_probabilities.csv
```

`churn_probabilities.csv` is a generated intermediate (15 rows): it is reproducible via step 2,
and the case asks not to upload intermediate/output files.