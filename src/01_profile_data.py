"""
01_profile_data.py — Evolve case study, Step 1: data & model profiling.

Run from the repo root:
    python src/01_profile_data.py

Explores schema, nulls, date ranges, and quality traps (month-spanning
bookings, mid-month activations, the decoy calendar), and inspects the
pickled model/scaler so the scoring script is written against facts.
"""

from pathlib import Path
import pickle
import warnings

import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

# The pickles were saved with scikit-learn 1.1.3; this project requires Python >= 3.12,
# so pinning 1.1.3 (which supports only <= 3.11) is impossible. The version skew is
# proven harmless — a hand-computed sigmoid reproduces predict_proba exactly (README,
# Assumption A9) — so the warning is suppressed after verification, as in the scoring script.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

SRC = Path(__file__).resolve().parent
DATA = SRC / "data"
MODEL = SRC / "model"
WINDOW_START = pd.Timestamp("2023-04-01")
WINDOW_END = pd.Timestamp("2023-07-31")


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------- load
listings = pd.read_csv(
    DATA / "listings.csv",
    parse_dates=["listing_activation_date", "listing_resign_date"],
)
bookings = pd.read_csv(
    DATA / "bookings.csv",
    parse_dates=["created_date", "checkin_date", "checkout_date"],
)
calendar = pd.read_csv(DATA / "daily_calendar.csv", parse_dates=["calendar_date"])
churn = pd.read_csv(DATA / "listing-churn-data.csv")

# ------------------------------------------------- shapes, columns, nulls
section("SHAPES & NULLS")
for name, df in [("listings", listings), ("bookings", bookings),
                 ("daily_calendar", calendar), ("listing-churn-data", churn)]:
    nulls = df.isna().sum()
    nulls = {k: int(v) for k, v in nulls[nulls > 0].items()}
    print(f"{name}: {df.shape[0]} rows x {df.shape[1]} cols | nulls: {nulls or 'none'}")
    print(f"  columns: {list(df.columns)}")

# ------------------------------------------------------------- date ranges
section("DATE RANGES")
print("activation:", listings.listing_activation_date.min().date(),
      "->", listings.listing_activation_date.max().date())
print("resign:    ", listings.listing_resign_date.min().date(),
      "->", listings.listing_resign_date.max().date(),
      f"(null: {listings.listing_resign_date.isna().sum()})")
print("checkin:   ", bookings.checkin_date.min().date(),
      "->", bookings.checkin_date.max().date())
print("calendar:  ", calendar.calendar_date.min().date(),
      "->", calendar.calendar_date.max().date())

# The calendar is the decoy: confirm it cannot serve as the Apr-Jul date spine
section("CALENDAR CONTINUITY")
span = (calendar.calendar_date.max() - calendar.calendar_date.min()).days + 1
print(f"rows={len(calendar)}, unique={calendar.calendar_date.nunique()}, span={span}")
print("Covers Apr-Jul 2023:", bool(
    (calendar.calendar_date >= WINDOW_START).any()
))

# --------------------------------------------------------- bookings quality
section("BOOKINGS QUALITY")
print(pd.crosstab(bookings["type"], bookings.cancelled), "\n")
print("checkin >= checkout:", (bookings.checkin_date >= bookings.checkout_date).sum())
print("dup booking_id:     ", bookings.booking_id.duplicated().sum())
print("spanning month boundary:",
      (bookings.checkin_date.dt.to_period("M")
       != bookings.checkout_date.dt.to_period("M")).sum(), "of", len(bookings))
print("nights > 30:", ((bookings.checkout_date - bookings.checkin_date)
                       > pd.Timedelta(days=30)).sum())

# Overlapping active guest bookings (would double-count occupancy nights)
g = bookings[(bookings["type"] == "guest") & (bookings.cancelled == 0)].copy()
g["night"] = g.apply(
    lambda r: pd.date_range(r.checkin_date,
                            r.checkout_date - pd.Timedelta(days=1), freq="D"),
    axis=1,
)
nights = g.explode("night")
overlaps = nights.groupby(["listing_id", "night"]).size()
print("overlapping guest-nights:", (overlaps > 1).sum(), "of", len(overlaps))

# -------------------------------------------------- listings vs the window
section("LISTINGS vs APR-JUL 2023 WINDOW")
active_in_window = listings[
    (listings.listing_activation_date <= WINDOW_END)
    & (listings.listing_resign_date.isna()
       | (listings.listing_resign_date >= WINDOW_START))
]
print("live at some point in window:", len(active_in_window))
print("activated mid-window:",
      (active_in_window.listing_activation_date >= WINDOW_START).sum())
print("resigned mid-window:", listings.listing_resign_date.between(
    WINDOW_START, WINDOW_END).sum())

# ------------------------------------------------------ referential checks
section("REFERENTIAL CHECKS")
print("bookings ids not in listings:",
      (~bookings.listing_id.isin(listings.listing_id)).sum())
print("churn ids not in listings:   ",
      (~churn.listing_id.isin(listings.listing_id)).sum(), "of", len(churn))
print("churn dup listing_id:", churn.listing_id.duplicated().sum())

# --------------------------------------------------------- model inspection
section("MODEL & SCALER")
with open(MODEL / "churn_predictor_model.pkl", "rb") as f:
    model = pickle.load(f)
with open(MODEL / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print("model: ", type(model).__name__, "| classes_:", list(model.classes_))
print("scaler:", type(scaler).__name__)
print("model n_features_in_:", model.n_features_in_)
print("scaler feature_names_in_:", list(scaler.feature_names_in_))

churn_features = [c for c in churn.columns if c != "listing_id"]
print("churn CSV features match scaler:",
      list(churn_features) == list(scaler.feature_names_in_))
print("runtime sklearn:", sklearn.__version__,
      "(pickles saved with 1.1.3 — pinning impossible on Python >= 3.12;"
      " skew proven harmless by hand-check, see README A9)")
