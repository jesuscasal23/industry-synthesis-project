"""Data and model layer of the Booking Risk Assistant (AI Mastery Capstone, Project 7).

This module turns the hotel booking file into a cancellation-risk score per booking, and exposes that score and
the historical statistics behind it as a small service that the agent (assistant_agent.py) calls as tools.

Where each part comes from:
    * Cleaning and data checks ..... Projects 1 and 2 (price outliers, exact duplicates, data oddities)
    * Leakage review ............... Project 3 (dropping `duration`): here every column known only at arrival
    * Model, threshold, evaluation . Project 3 (pipeline, class imbalance, F1 threshold, time-ordered check)
    * Segment statistics ........... Project 2 (cancellation rates with 95% confidence intervals)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
RANDOM_STATE = 42
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# Features the model may use: all of them are known when the booking is made.
NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
           "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled", "days_in_waiting_list",
           "adr", "total_of_special_requests"]
CATEGORICAL = ["hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type"]

# Columns left out of the model, with the reason. Shown in the notebook and the paper.
EXCLUDED = {
    "reservation_status": "leakage: records the outcome itself (Canceled / Check-Out / No-Show)",
    "reservation_status_date": "leakage: date of the last status change, known only after the outcome",
    "assigned_room_type": "leakage: the room is assigned at check-in",
    "booking_changes": "leakage: counted until check-in or cancellation",
    "required_car_parking_spaces": "leakage (likely): no booking with a parking space was ever cancelled, so it is most likely recorded at arrival",
    "agent": "identifier: travel-agency ID, not a measurement",
    "company": "identifier: company ID, not a measurement",
    "arrival_date_year": "time: the test year is never seen in training",
    "arrival_date_week_number": "time: duplicates the arrival month",
    "arrival_date_day_of_month": "time: no reason to expect a link with cancelling",
    "country": "fairness: guest nationality is not used to score guests; kept only for the audit",
}

# Fields the agent may ask historical statistics for. Country is deliberately not one of them.
SEGMENT_FIELDS = ["hotel", "market_segment", "deposit_type", "customer_type", "distribution_channel",
                  "arrival_date_month", "lead_time_band", "previous_cancellations_band"]
LEAD_BANDS = [(-1, 7, "0-7 days"), (7, 30, "8-30 days"), (30, 90, "31-90 days"), (90, 180, "91-180 days"),
              (180, 365, "181-365 days"), (365, 10_000, "over 365 days")]

# Features the per-booking explanation looks at (see RiskService.drivers).
DRIVER_FEATURES = ["lead_time", "deposit_type", "market_segment", "previous_cancellations",
                   "total_of_special_requests", "customer_type", "adr", "distribution_channel"]


# ======================================================================================= data layer
def load_raw(path: str | Path = HERE / "hotel_bookings.csv") -> pd.DataFrame:
    """Read the original booking file and give each row a stable ID based on its line in the CSV."""
    raw = pd.read_csv(path)
    raw.insert(0, "booking_id", [f"B{i:06d}" for i in range(len(raw))])
    return raw


def lead_band(days: float) -> str:
    """Name the lead-time band a number of days falls into."""
    return next(name for lo, hi, name in LEAD_BANDS if lo < days <= hi)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cleaning rules from Projects 1 and 2. Returns the clean data and a log of what each step removed."""
    log = []
    df = raw.copy()
    content_cols = [c for c in df.columns if c != "booking_id"]

    def step(name: str, keep: pd.Series, why: str) -> None:
        nonlocal df
        log.append({"step": name, "rows_removed": int((~keep).sum()), "reason": why})
        df = df[keep]

    step("exact duplicates", ~df.duplicated(subset=content_cols),
         "26.8% of rows are identical copies (Project 2); they inflate counts and the hotel gap")
    step("impossible prices", (df["adr"] >= 0) & (df["adr"] <= 1000),
         "one negative price and one of 5,400 per night (Project 2); price limits as in Project 1")
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    step("bookings without guests", guests > 0, "a booking for nobody cannot be a real stay")

    df = df.assign(children=df["children"].fillna(0),
                   country=df["country"].fillna("Unknown"),
                   arrival_date=pd.to_datetime(dict(year=df["arrival_date_year"],
                                                    month=df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
                                                    day=df["arrival_date_day_of_month"])))
    df["arrival_date_month"] = pd.Categorical(df["arrival_date_month"], categories=MONTHS)
    df["lead_time_band"] = df["lead_time"].map(lead_band)
    df["previous_cancellations_band"] = np.where(df["previous_cancellations"] > 0, "at least one", "none")
    df["guest_origin"] = np.where(df["country"] == "PRT", "Portugal", np.where(df["country"] == "Unknown", "Unknown", "Other countries"))
    df = df.sort_values(["arrival_date", "booking_id"]).reset_index(drop=True)
    return df, pd.DataFrame(log)


def time_split(df: pd.DataFrame, valid_start: str = "2016-07-01", test_start: str = "2017-01-01") -> dict:
    """Split by arrival date: fit / validation (for model choice and threshold) / test (the newest arrivals)."""
    fit = df[df["arrival_date"] < valid_start]
    valid = df[(df["arrival_date"] >= valid_start) & (df["arrival_date"] < test_start)]
    test = df[df["arrival_date"] >= test_start]
    return {"fit": fit, "valid": valid, "train": pd.concat([fit, valid]), "test": test}


# ======================================================================================= model layer
def make_model(kind: str = "forest", use_country: bool = False, **params) -> Pipeline:
    """Build a preprocessing + model pipeline (as in Project 3, so encoders only learn from training rows)."""
    numeric, categorical = list(NUMERIC), list(CATEGORICAL) + (["country"] if use_country else [])
    scale = kind == "logistic"
    prep = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), categorical),
    ])
    if kind == "baseline":
        model = DummyClassifier(strategy="prior")
    elif kind == "logistic":
        model = LogisticRegression(max_iter=3000, **params)
    else:
        model = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, **params)
    return Pipeline([("prep", prep), ("model", model)])


def features(df: pd.DataFrame, use_country: bool = False) -> pd.DataFrame:
    """Select the model input columns."""
    return df[NUMERIC + CATEGORICAL + (["country"] if use_country else [])]


def f1_threshold(y_true, scores) -> float:
    """Threshold that maximises F1 (chosen on validation data only, as in Project 3)."""
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def metrics(y_true, scores, threshold: float) -> dict:
    """Ranking and decision metrics at a given threshold."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {"ROC-AUC": roc_auc_score(y_true, scores), "Average precision": average_precision_score(y_true, scores),
            "Precision": precision_score(y_true, pred, zero_division=0), "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred, zero_division=0), "Flagged share": pred.mean()}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def risk_band(score: float, bands: dict) -> str:
    """Map a score to the band names used by the hotel policy."""
    return "high" if score >= bands["high"] else "medium" if score >= bands["medium"] else "low"


# ======================================================================================= service for the agent
class RiskService:
    """What the agent's tools can see: booking facts, scores, explanations and historical statistics.

    Guest nationality is never returned by any method, so the agent cannot use it even by accident.
    """

    BOOKING_FIELDS = ["booking_id", "hotel", "arrival_date", "lead_time", "stays_in_weekend_nights",
                      "stays_in_week_nights", "adults", "children", "babies", "meal", "market_segment",
                      "distribution_channel", "reserved_room_type", "deposit_type", "customer_type", "adr",
                      "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
                      "total_of_special_requests"]

    def __init__(self, model: Pipeline, train: pd.DataFrame, bookings: pd.DataFrame, bands: dict):
        self.model, self.train, self.bands = model, train, bands
        self.bookings = bookings.set_index("booking_id", drop=False)
        self.scores = pd.Series(model.predict_proba(features(bookings))[:, 1], index=self.bookings.index)
        x = features(train)
        self.value = self.bookings["adr"] * (self.bookings["stays_in_weekend_nights"] + self.bookings["stays_in_week_nights"])
        self.loss = self.scores * self.value            # expected loss per booking, in EUR
        self.typical = {c: (float(x[c].median()) if c in NUMERIC else str(x[c].mode()[0])) for c in DRIVER_FEATURES}

    def has(self, booking_id: str) -> bool:
        return booking_id in self.bookings.index

    def booking(self, booking_id: str) -> dict:
        row = self.bookings.loc[booking_id, self.BOOKING_FIELDS]
        out = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        out["arrival_date"] = str(row["arrival_date"].date())
        out["lead_time_band"] = lead_band(row["lead_time"])
        return out

    def score(self, booking_id: str) -> dict:
        s = float(self.scores[booking_id])
        return {"booking_id": booking_id, "risk_score": round(s, 3), "risk_band": risk_band(s, self.bands),
                "band_limits": self.bands, "drivers": self.drivers(booking_id)}

    def expected_loss(self, booking_id: str) -> dict:
        """Booking value (price per night x nights) times the risk score. If the booking is cancelled, the full value is at stake.

        This is an upper limit: it assumes the room is not sold again and that the hotel keeps no deposit.
        """
        row = self.bookings.loc[booking_id]
        return {"booking_id": booking_id, "price_per_night_eur": round(float(row["adr"]), 2),
                "nights": int(row["stays_in_weekend_nights"] + row["stays_in_week_nights"]),
                "booking_value_eur": round(float(self.value[booking_id])),
                "expected_loss_eur": round(float(self.loss[booking_id])),
                "typical_expected_loss_eur": round(float(self.loss.median())),
                "note": "expected_loss_eur already includes the risk (score x value). If the booking is cancelled, the full "
                        "booking_value_eur is at stake. Upper limit: assumes no resale and no deposit kept."}

    def drivers(self, booking_id: str, top: int = 3) -> list[dict]:
        """Explain one score: set each driver feature to its typical training value and see how the score moves.

        A positive effect means the booking's own value raises its risk compared with a typical booking.
        """
        row = self.bookings.loc[[booking_id]]
        base = float(self.scores[booking_id])
        variants = []
        for c in DRIVER_FEATURES:
            v = row.copy()
            v[c] = self.typical[c]
            variants.append(v)
        alt = self.model.predict_proba(features(pd.concat(variants)))[:, 1]
        out = [{"feature": c, "booking_value": row[c].iloc[0].item() if hasattr(row[c].iloc[0], "item") else row[c].iloc[0],
                "typical_value": self.typical[c], "effect_on_score": round(float(base - a), 3)}
               for c, a in zip(DRIVER_FEATURES, alt)]
        def same(a, b):
            try:
                return float(a) == float(b)
            except (TypeError, ValueError):
                return str(a) == str(b)
        out = [d for d in out if not same(d["booking_value"], d["typical_value"])]
        return sorted(out, key=lambda d: -abs(d["effect_on_score"]))[:top]

    def segment_history(self, field: str, value: str) -> dict:
        """Historical cancellation rate in the training period for one segment, with a 95% CI (Project 2)."""
        if field not in SEGMENT_FIELDS:
            return {"error": f"Statistics are only available for: {', '.join(SEGMENT_FIELDS)}."}
        col = self.train[field].astype(str)
        mask = col == str(value)
        n = int(mask.sum())
        if n == 0:
            return {"error": f"No training bookings with {field} = {value!r}.",
                    "known_values": sorted(col.unique().tolist())[:20]}
        k = int(self.train.loc[mask, "is_canceled"].sum())
        lo, hi = wilson_ci(k, n)
        return {"field": field, "value": str(value), "bookings": n, "cancelled": k,
                "cancellation_rate": round(k / n, 3), "ci95": [round(lo, 3), round(hi, 3)],
                "overall_rate": round(float(self.train["is_canceled"].mean()), 3),
                "period": f"{self.train['arrival_date'].min().date()} to {self.train['arrival_date'].max().date()}"}


# ======================================================================================= assembly
def band_limits(y_valid, valid_scores, high_precision: float = 0.70) -> dict:
    """Risk-band limits chosen on the validation period only.

    medium: the F1-best threshold (as in Project 3).
    high:   the lowest score at which at least `high_precision` of the flagged validation bookings were cancelled.
    """
    medium = f1_threshold(y_valid, valid_scores)
    p, _, t = precision_recall_curve(y_valid, valid_scores)
    ok = np.where(p[:-1] >= high_precision)[0]
    high = float(t[ok[0]]) if len(ok) else 0.9
    return {"medium": round(medium, 3), "high": round(max(high, medium + 0.05), 3)}


def build_service(params: dict, high_precision: float = 0.70) -> tuple[RiskService, dict]:
    """Clean the data, choose band limits on validation, refit on all training data, and wrap it for the agent.

    The service only holds the test period (2017 arrivals), which plays the role of upcoming bookings.
    """
    df, log = clean(load_raw())
    s = time_split(df)
    probe = make_model("forest", **params).fit(features(s["fit"]), s["fit"]["is_canceled"])
    valid_scores = probe.predict_proba(features(s["valid"]))[:, 1]
    bands = band_limits(s["valid"]["is_canceled"], valid_scores, high_precision)
    model = make_model("forest", **params).fit(features(s["train"]), s["train"]["is_canceled"])
    return RiskService(model, s["train"], s["test"], bands), {"split": s, "clean_log": log, "bands": bands,
                                                               "valid_scores": valid_scores}
