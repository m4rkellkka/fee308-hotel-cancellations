"""Shared data loading, cleaning, train/test split and the preprocessing pipeline used by every notebook."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hotels.csv"

TARGET = "is_canceled"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
# heavy searches use at most 4 of the laptop's cores (cooler, results are the same)
N_JOBS = 4

# recorded after the outcome is known
LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
# company: 94% missing anonymised id; year/week/day: do not carry over to new bookings
UNUSED_COLS = [
    "company",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
]
# may be filled in after the booking date, checked with a run without them
SUSPICIOUS_COLS = [
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "country",
]

CATEGORICAL_COLS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]
# values with less than 1% of the training rows go into one "infrequent" column
RARE_MIN_FREQ = 0.01

# same metrics for every model and both selection paths; PR-AUC is the primary one
SCORING = {
    "pr_auc": "average_precision",
    "f1": "f1",
    "recall": "recall",
    "roc_auc": "roc_auc",
}
PRIMARY_METRIC = "pr_auc"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["NULL"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove data errors: bookings with no guests and the one negative daily rate."""
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    return df[(guests > 0) & (df["adr"] >= 0)].reset_index(drop=True)


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )


def load_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    return split_train_test(clean(load_raw()))


def get_cv() -> StratifiedKFold:
    # same folds in every notebook, so CV scores of both paths are comparable
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def get_X_y(df: pd.DataFrame, drop_suspicious: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    drop = [TARGET] + LEAKAGE_COLS + UNUSED_COLS
    if drop_suspicious:
        drop += SUSPICIOUS_COLS
    X = df.drop(columns=drop)
    # agent is an anonymised id stored as float, turn it into a label
    X["agent"] = df["agent"].map(lambda a: np.nan if pd.isna(a) else str(int(a))).astype(object)
    if "country" in X:
        X["country"] = X["country"].astype(object)
    # derived features, row by row, so they learn nothing from the data (EDA section 6.6)
    X["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    X["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]
    return X, df[TARGET]


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Caps each column at percentiles learned in fit, so the caps come from the training fold only."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def _rare_onehot(fill_value: str) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=fill_value)),
        ("onehot", OneHotEncoder(
            min_frequency=RARE_MIN_FREQ,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )),
    ])


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Column lists are taken from X, so the same code works with and without SUSPICIOUS_COLS."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in X]
    num_cols = [c for c in X.columns if c not in cat_cols + ["country", "agent", "lead_time", "adr"]]

    transformers = [
        ("agent", _rare_onehot("none"), ["agent"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        # right-skewed, log1p over-corrects, square root brings skew to about 0.3 (EDA 6.1)
        ("lead", Pipeline([
            ("sqrt", FunctionTransformer(np.sqrt, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), ["lead_time"]),
        # 1,438 zero prices rule out a log; capping removes single extreme values
        ("adr", Pipeline([
            ("cap", Winsorizer(0.01, 0.99)),
            ("scale", StandardScaler()),
        ]), ["adr"]),
        # children has 4 missing values, so no missing indicator (it would be almost constant)
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols),
    ]
    if "country" in X:
        transformers.insert(0, ("country", _rare_onehot("unknown"), ["country"]))
    return ColumnTransformer(transformers)


def make_pipeline(model, X: pd.DataFrame, select=None) -> Pipeline:
    """prep -> optional feature selection -> model, so selection is refitted inside every CV fold."""
    steps = [("prep", build_preprocessor(X))]
    if select is not None:
        steps.append(("select", select))
    steps.append(("model", model))
    return Pipeline(steps)


def summarize_cv(cv_results: dict) -> dict:
    """mean ± sd over the folds for every metric in SCORING, from sklearn's cross_validate output."""
    out = {}
    for name in SCORING:
        scores = cv_results[f"test_{name}"]
        out[name] = f"{scores.mean():.3f} ± {scores.std():.3f}"
    return out
