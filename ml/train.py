"""Feature engineering and TabICLv2 + LightGBM model training for Phase 2 ML.

Loads:
    - ml/data/sales_history.csv
    - ml/data/shops_seed.json

Writes:
    - ml/model.joblib (TabICLRegressor primary + LGBMRegressor fallback, encoder, baselines, history)
    - ml/metrics.json (side-by-side TabICLv2 vs LightGBM MAE/MAPE, active_model, feature importances)

Run with:
    python -m ml.train
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
SHOPS_SEED_PATH = DATA_DIR / "shops_seed.json"
SALES_HISTORY_PATH = DATA_DIR / "sales_history.csv"
MODEL_PATH = ML_DIR / "model.joblib"
METRICS_PATH = ML_DIR / "metrics.json"

NUMERIC_COLS: List[str] = [
    "day_of_week",
    "is_weekend",
    "month",
    "temp_c",
    "is_rainy",
    "lag_1_units",
    "lag_7_units",
    "rolling_mean_7d",
    "selling_price",
]
CATEGORICAL_COLS: List[str] = ["business_type", "item_id"]
VAL_DAYS = 14


def build_training_dataframe(sales_df: pd.DataFrame, shops_data: List[dict]) -> pd.DataFrame:
    """Merge shop metadata and engineer time-series, weather, and menu features per (shop_id, item_id, date)."""
    shop_type_map: Dict[str, str] = {s["shop_id"]: s["business_type"] for s in shops_data}
    price_map: Dict[Tuple[str, str], float] = {}
    for s in shops_data:
        for item in s.get("menu", []):
            price_map[(s["shop_id"], item["item_id"])] = float(item["selling_price"])

    df = sales_df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = df.sort_values(["shop_id", "item_id", "sale_date"]).reset_index(drop=True)

    df["business_type"] = df["shop_id"].map(shop_type_map).fillna("coffee_shop")
    df["selling_price"] = [
        price_map.get((sid, iid), float(up))
        for sid, iid, up in zip(df["shop_id"], df["item_id"], df["unit_price"])
    ]

    df["day_of_week"] = df["sale_date"].dt.day_of_week.astype(int)
    df["is_weekend"] = df["is_weekend"].fillna(df["day_of_week"] >= 5).astype(int)
    df["month"] = df["sale_date"].dt.month.astype(int)
    df["temp_c"] = df["temp_c"].fillna(22.0).astype(float)
    df["is_rainy"] = df["is_rainy"].fillna(False).astype(int)

    grouped = df.groupby(["shop_id", "item_id"], sort=False)["units_sold"]
    df["lag_1_units"] = grouped.shift(1)
    df["lag_7_units"] = grouped.shift(7)
    df["rolling_mean_7d"] = grouped.transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).mean())

    # Drop initial 7 warm-up days per (shop_id, item_id) where lag_7_units is unavailable
    df = df.dropna(subset=["lag_1_units", "lag_7_units", "rolling_mean_7d"]).reset_index(drop=True)
    return df


def encode_features(df: pd.DataFrame, encoder: OneHotEncoder, fit: bool = False) -> pd.DataFrame:
    """Combine numeric columns and one-hot encoded categorical columns into a named DataFrame."""
    cat_values = df[CATEGORICAL_COLS].astype(str)
    if fit:
        encoded = encoder.fit_transform(cat_values)
    else:
        encoded = encoder.transform(cat_values)

    encoded_cols = list(encoder.get_feature_names_out(CATEGORICAL_COLS))
    X_num = df[NUMERIC_COLS].astype(float).reset_index(drop=True)
    X_cat = pd.DataFrame(encoded, columns=encoded_cols, index=X_num.index)
    return pd.concat([X_num, X_cat], axis=1)


def create_fallback_regressor() -> Tuple[Any, str]:
    """Instantiate LightGBM regressor if available, otherwise fall back to HistGradientBoostingRegressor."""
    try:
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbosity=-1,
        )
        return model, "LGBMRegressor"
    except ImportError:
        model = HistGradientBoostingRegressor(
            max_iter=260,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            random_state=42,
        )
        return model, "HistGradientBoostingRegressor"


def create_tabicl_regressor() -> Any:
    """Instantiate TabICLRegressor v2 with fast settings and KV caching for low-latency inference."""
    from tabicl import TabICLRegressor

    return TabICLRegressor(
        n_estimators=4,
        kv_cache=True,
        random_state=42,
    )


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    clipped = np.maximum(0.0, y_pred)
    mae = float(mean_absolute_error(y_true, clipped))
    mape = float(np.mean(np.abs(y_true - clipped) / np.maximum(y_true, 1.0)) * 100.0)
    return mae, mape


def _extract_feature_importances(model: Any, feature_names: List[str]) -> Dict[str, float]:
    if not hasattr(model, "feature_importances_"):
        return {}
    importances = [float(v) for v in model.feature_importances_]
    paired = sorted(zip(feature_names, importances), key=lambda kv: kv[1], reverse=True)
    return {name: round(val, 4) for name, val in paired}


def compute_baselines(raw_df: pd.DataFrame, shops_data: List[dict]) -> Dict[str, Any]:
    """Compute cold-start baseline averages by item_id and business_type plus recent 14-day history."""
    shop_type_map = {s["shop_id"]: s["business_type"] for s in shops_data}
    enriched = raw_df.copy()
    enriched["business_type"] = enriched["shop_id"].map(shop_type_map).fillna("coffee_shop")

    item_baselines = {
        str(k): round(float(v), 4)
        for k, v in enriched.groupby("item_id")["units_sold"].mean().items()
    }
    business_type_baselines = {
        str(k): round(float(v), 4)
        for k, v in enriched.groupby("business_type")["units_sold"].mean().items()
    }
    global_baseline = round(float(enriched["units_sold"].mean()), 4)

    enriched["sale_date_str"] = pd.to_datetime(enriched["sale_date"]).dt.strftime("%Y-%m-%d")
    enriched = enriched.sort_values(["shop_id", "item_id", "sale_date_str"])

    recent_history: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for (shop_id, item_id), grp in enriched.groupby(["shop_id", "item_id"]):
        tail = grp.tail(14)
        recent_history[(str(shop_id), str(item_id))] = [
            {"sale_date": row["sale_date_str"], "units_sold": int(row["units_sold"])}
            for _, row in tail.iterrows()
        ]

    return {
        "item_baselines": item_baselines,
        "business_type_baselines": business_type_baselines,
        "global_baseline": global_baseline,
        "recent_history": recent_history,
    }


def train_and_evaluate() -> Dict[str, Any]:
    """Train TabICLv2 (primary) and LightGBM (benchmark + fallback), evaluate on last 14 days, and save."""
    if not SALES_HISTORY_PATH.exists() or not SHOPS_SEED_PATH.exists():
        raise FileNotFoundError(
            "Missing training data. Run `python -m ml.generate_data` first."
        )

    sales_df = pd.read_csv(SALES_HISTORY_PATH)
    with SHOPS_SEED_PATH.open("r", encoding="utf-8") as f:
        shops_data = json.load(f)

    feat_df = build_training_dataframe(sales_df, shops_data)
    unique_dates = sorted(feat_df["sale_date"].unique())
    if len(unique_dates) <= VAL_DAYS:
        raise ValueError(f"Expected more than {VAL_DAYS} dates after lag engineering, got {len(unique_dates)}.")

    val_cutoff = unique_dates[-VAL_DAYS]
    train_df = feat_df[feat_df["sale_date"] < val_cutoff].copy()
    val_df = feat_df[feat_df["sale_date"] >= val_cutoff].copy()

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train = encode_features(train_df, encoder, fit=True)
    y_train = train_df["units_sold"].astype(float).values

    X_val = encode_features(val_df, encoder, fit=False)
    y_val = val_df["units_sold"].astype(float).values

    # 1. Always train and evaluate LightGBM / HistGBR benchmark on the 14-day holdout
    eval_lgbm, fallback_name = create_fallback_regressor()
    eval_lgbm.fit(X_train, y_train)
    lgbm_val_preds = eval_lgbm.predict(X_val)
    lgbm_mae, lgbm_mape = _compute_regression_metrics(y_val, lgbm_val_preds)

    # 2. Train and evaluate TabICLv2 as primary model with automatic fallback
    tabicl_mae: Optional[float] = None
    tabicl_mape: Optional[float] = None
    tabicl_available = False
    try:
        eval_tabicl = create_tabicl_regressor()
        eval_tabicl.fit(X_train, y_train)
        tabicl_val_preds = eval_tabicl.predict(X_val)
        tabicl_mae, tabicl_mape = _compute_regression_metrics(y_val, tabicl_val_preds)
        tabicl_available = True
    except Exception as exc:
        warnings.warn(f"TabICLRegressor training/eval failed, falling back to {fallback_name}: {exc}")

    # 3. Retrain both fallback and primary on the full dataset for production inference
    full_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_full = encode_features(feat_df, full_encoder, fit=True)
    y_full = feat_df["units_sold"].astype(float).values
    feature_names = list(X_full.columns)

    final_fallback, _ = create_fallback_regressor()
    final_fallback.fit(X_full, y_full)
    feature_importances = _extract_feature_importances(final_fallback, feature_names)

    if tabicl_available:
        try:
            final_primary = create_tabicl_regressor()
            final_primary.fit(X_full, y_full)
            active_model = "TabICLRegressor"
        except Exception as exc:
            warnings.warn(f"TabICLRegressor full refit failed, using {fallback_name}: {exc}")
            final_primary = final_fallback
            active_model = fallback_name
    else:
        final_primary = final_fallback
        active_model = fallback_name

    baselines = compute_baselines(sales_df, shops_data)

    artifact = {
        "model": final_primary,
        "model_name": active_model,
        "fallback_model": final_fallback,
        "fallback_model_name": fallback_name,
        "encoder": full_encoder,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "feature_names": feature_names,
        **baselines,
    }
    joblib.dump(artifact, MODEL_PATH)

    primary_mae = tabicl_mae if active_model == "TabICLRegressor" and tabicl_mae is not None else lgbm_mae
    primary_mape = tabicl_mape if active_model == "TabICLRegressor" and tabicl_mape is not None else lgbm_mape

    metrics = {
        "active_model": active_model,
        "fallback_model": fallback_name,
        "tabicl_v2_mae": round(tabicl_mae, 4) if tabicl_mae is not None else None,
        "tabicl_v2_mape": round(tabicl_mape, 4) if tabicl_mape is not None else None,
        "lightgbm_mae": round(lgbm_mae, 4),
        "lightgbm_mape": round(lgbm_mape, 4),
        "mae": round(primary_mae, 4),
        "mape_pct": round(primary_mape, 4),
        "feature_importances": feature_importances,
        "val_days": VAL_DAYS,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "full_rows": int(len(feat_df)),
        "train_start_date": pd.Timestamp(train_df["sale_date"].min()).strftime("%Y-%m-%d"),
        "train_end_date": pd.Timestamp(train_df["sale_date"].max()).strftime("%Y-%m-%d"),
        "val_start_date": pd.Timestamp(val_df["sale_date"].min()).strftime("%Y-%m-%d"),
        "val_end_date": pd.Timestamp(val_df["sale_date"].max()).strftime("%Y-%m-%d"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    metrics = train_and_evaluate()
    print(f"Active Model:   {metrics['active_model']} (fallback: {metrics['fallback_model']})")
    print(f"Train rows:     {metrics['train_rows']} ({metrics['train_start_date']} .. {metrics['train_end_date']})")
    print(f"Val rows:       {metrics['val_rows']} ({metrics['val_start_date']} .. {metrics['val_end_date']})")
    if metrics["tabicl_v2_mae"] is not None:
        print(f"TabICLv2  -> MAE: {metrics['tabicl_v2_mae']:.3f} units | MAPE: {metrics['tabicl_v2_mape']:.2f}%")
    print(f"LightGBM  -> MAE: {metrics['lightgbm_mae']:.3f} units | MAPE: {metrics['lightgbm_mape']:.2f}%")
    print(f"Saved model   -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
