"""Utilitas pembersihan data & custom transformer untuk prediksi retur e-commerce.

Modul ini sengaja dipisah dari notebook agar objek Pipeline yang disimpan ke
`models/best_model.joblib` dapat dimuat kembali di Streamlit Cloud tanpa
error pickle (`AttributeError` / `ModuleNotFoundError`).
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLACEHOLDER_TOKENS = {
    "",
    "?",
    "-",
    "--",
    "tidak diisi",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
}

CATEGORICAL_RAW_COLS = [
    "customer_city",
    "customer_segment",
    "order_priority",
    "delivery_status",
    "package_size",
    "product_category",
    "order_value_band",
    "payment_method",
    "shipping_method",
    "preferred_contact_channel",
    "return_reason",
    "product_certification",
    "origin_zone_code",
]

NUMERIC_AS_OBJECT_COLS = [
    "product_weight_kg",
    "promised_delivery_days",
    "customer_rating",
    "delivery_attempts",
]

ORDINAL_ORDERS = {
    "order_value_band": ["10-49", "50-99", "100-499", "500-999", "1000+"],
    "order_priority": ["low", "normal", "high", "urgent"],
    "package_size": ["small", "medium", "large", "oversized"],
}

DEFAULT_DROP_COLS_PREPROCESS = [
    "order_id",
    "return_reason",
    "product_certification",
    "origin_zone_code",
]


def _normalize_series_text(series: pd.Series) -> pd.Series:
    """Strip whitespace, rapikan spasi ganda, lowercase, dan ganti placeholder ke np.nan."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\s+", " ", regex=True).str.lower()
    mask_missing = s.isna() | s.isin(PLACEHOLDER_TOKENS)
    # Pastikan nilai missing berupa np.nan (bukan pd.NA) agar kompatibel dengan scikit-learn
    out = s.astype(object)
    out[mask_missing.to_numpy(dtype=bool, na_value=True)] = np.nan
    return out


def parse_account_age_value(
    value: object,
    lt1_value: float = 0.5,
    gt20_value: float = 21.0,
) -> float:
    """Konversi nilai campuran `account_age_months` menjadi float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip().lower()
    if s in PLACEHOLDER_TOKENS:
        return np.nan
    if s == "<1":
        return float(lt1_value)
    if s == ">20":
        return float(gt20_value)
    s_clean = re.sub(r"\s*months?$", "", s).strip()
    try:
        return float(s_clean)
    except ValueError:
        return np.nan


def _parse_numeric_column(series: pd.Series) -> pd.Series:
    """Ganti placeholder teks ke np.nan lalu konversi ke numpy float64."""
    s = series.astype("string").str.strip().str.lower()
    mask_missing = s.isna() | s.isin(PLACEHOLDER_TOKENS)
    s_obj = s.astype(object)
    s_obj[mask_missing.to_numpy(dtype=bool, na_value=True)] = np.nan
    return pd.to_numeric(s_obj, errors="coerce").astype(float)


def clean_dataframe(
    df: pd.DataFrame,
    use_date_features: bool = True,
    add_engineered_features: bool = True,
    drop_cols: Optional[Iterable[str]] = None,
    lt1_value: float = 0.5,
    gt20_value: float = 21.0,
) -> pd.DataFrame:
    """Pembersihan data *stateless* (row-level, aman sebelum train-test split).

    Langkah:
    1. Normalisasi teks kategorikal & ubah placeholder (`?`, `-`, `tidak diisi`) ke NaN.
    2. Perbaiki korupsi format Excel `'oct-49'` -> `'10-49'` pada `order_value_band`.
    3. Parse `account_age_months` dan kolom numerik bertipe object.
    4. Mask nilai di luar rentang logis (`customer_rating` 1-5, `warehouse_processing_hours >= 0`).
    5. Ekstraksi fitur tanggal dari `order_date` (opsional).
    6. Tambah fitur rekayasa ringan (opsional).
    7. Hapus kolom ID/leakage/yang tidak dipakai sesuai `drop_cols`.
    """
    out = df.copy()

    # 1. Normalisasi teks kategorikal
    for col in CATEGORICAL_RAW_COLS:
        if col in out.columns:
            out[col] = _normalize_series_text(out[col])

    # 2. Perbaiki korupsi Excel pada order_value_band
    if "order_value_band" in out.columns:
        out["order_value_band"] = out["order_value_band"].replace({"oct-49": "10-49"})

    # 3. Buat flag has_certification sebelum drop (opsional)
    if add_engineered_features and "product_certification" in out.columns:
        out["has_certification"] = out["product_certification"].notna().astype(int)

    # 4. Parse account_age_months
    if "account_age_months" in out.columns:
        raw_age = out["account_age_months"].astype("string").str.strip().str.lower()
        if add_engineered_features:
            out["is_account_age_gt20"] = (raw_age == ">20").astype(int)
        out["account_age_months"] = [
            parse_account_age_value(v, lt1_value=lt1_value, gt20_value=gt20_value)
            for v in out["account_age_months"]
        ]

    # 5. Konversi kolom numerik bertipe object
    for col in NUMERIC_AS_OBJECT_COLS:
        if col in out.columns:
            out[col] = _parse_numeric_column(out[col])

    # Pastikan kolom numerik yang mungkin datang sebagai string dari form ikut dikonversi
    for col in [
        "warehouse_processing_hours",
        "survey_satisfaction_score",
        "order_amount_hike_pct",
        "support_contact_count",
        "locker_distance_km",
        "estimated_monthly_spend_usd",
    ]:
        if col in out.columns:
            out[col] = _parse_numeric_column(out[col])

    # 6. Masking nilai di luar domain logis -> NaN
    if "customer_rating" in out.columns:
        invalid_rating = (out["customer_rating"] < 1) | (out["customer_rating"] > 5)
        out.loc[invalid_rating, "customer_rating"] = np.nan

    if "warehouse_processing_hours" in out.columns:
        out.loc[out["warehouse_processing_hours"] < 0, "warehouse_processing_hours"] = np.nan

    if "product_weight_kg" in out.columns:
        out.loc[out["product_weight_kg"] <= 0, "product_weight_kg"] = np.nan

    if "promised_delivery_days" in out.columns:
        out.loc[out["promised_delivery_days"] < 0, "promised_delivery_days"] = np.nan

    if "delivery_attempts" in out.columns:
        out.loc[out["delivery_attempts"] < 1, "delivery_attempts"] = np.nan

    # 7. Ekstraksi fitur tanggal dari order_date
    if "order_date" in out.columns:
        if use_date_features:
            dt = pd.to_datetime(out["order_date"], errors="coerce")
            out["order_month"] = dt.dt.month
            out["order_dayofweek"] = dt.dt.dayofweek
            out["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(float)
            out.loc[dt.isna(), "is_weekend"] = np.nan
            out["order_quarter"] = dt.dt.quarter
        out = out.drop(columns=["order_date"])

    # 8. Fitur interaksi ringan (opsional)
    if (
        add_engineered_features
        and "warehouse_processing_hours" in out.columns
        and "promised_delivery_days" in out.columns
    ):
        denom = out["promised_delivery_days"] * 24.0 + 1.0
        out["processing_to_promised_ratio"] = out["warehouse_processing_hours"] / denom

    # 9. Drop kolom tidak relevan / leakage
    if drop_cols:
        cols_to_drop = [c for c in drop_cols if c in out.columns]
        if cols_to_drop:
            out = out.drop(columns=cols_to_drop)

    return out


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Stateful outlier clipper (IQR atau quantile) yang di-fit hanya pada data latih."""

    def __init__(
        self,
        strategy: str = "quantile",
        iqr_factor: float = 1.5,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
    ) -> None:
        self.strategy = strategy
        self.iqr_factor = iqr_factor
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if self.strategy == "none":
            self.lower_bounds_ = None
            self.upper_bounds_ = None
        elif self.strategy == "iqr":
            q1 = np.nanpercentile(arr, 25, axis=0)
            q3 = np.nanpercentile(arr, 75, axis=0)
            iqr = q3 - q1
            self.lower_bounds_ = q1 - self.iqr_factor * iqr
            self.upper_bounds_ = q3 + self.iqr_factor * iqr
        elif self.strategy == "quantile":
            self.lower_bounds_ = np.nanpercentile(
                arr, self.lower_quantile * 100, axis=0
            )
            self.upper_bounds_ = np.nanpercentile(
                arr, self.upper_quantile * 100, axis=0
            )
        else:
            raise ValueError(f"Strategi outlier tidak dikenal: {self.strategy}")
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        if self.strategy == "none" or self.lower_bounds_ is None:
            return arr
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)
