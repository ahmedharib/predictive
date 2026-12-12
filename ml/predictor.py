"""Phase 2 ML Demand Predictor & Bill-of-Materials (BOM) Inventory Optimizer.

Exposes:
    predict_shop(shop, horizon_days=1, weather_forecast=None) -> ForecastResponse
"""

from __future__ import annotations

import math
import time
import warnings
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ml.generate_data import COFFEE_DOW_MULT, FAST_FOOD_DOW_MULT
from ml.train import MODEL_PATH, SALES_HISTORY_PATH, encode_features
from shared.catalog import SKU_MAP
from shared.contracts import (
    BusinessType,
    ForecastResponse,
    IngredientOrderRecommendation,
    IngredientSKU,
    InventoryItem,
    ItemSalesForecast,
    MenuItem,
    RiskLevel,
    ShopProfile,
)

DEFAULT_TEMP_C = 23.0
DEFAULT_IS_RAINY = False
TABICL_STEP_TIMEOUT_SEC = 2.0


@lru_cache(maxsize=1)
def _load_model_artifact(model_path_str: str = str(MODEL_PATH)) -> Dict[str, Any]:
    """Load and cache the trained model artifact from disk."""
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m ml.train` first."
        )
    return joblib.load(path)


def _load_sales_history_lookup(artifact: Dict[str, Any]) -> Dict[Tuple[str, str], List[int]]:
    """Build per-(shop_id, item_id) ordered daily units list from CSV if present, else artifact snapshot."""
    lookup: Dict[Tuple[str, str], List[int]] = {}

    if SALES_HISTORY_PATH.exists():
        df = pd.read_csv(SALES_HISTORY_PATH, usecols=["shop_id", "sale_date", "item_id", "units_sold"])
        df["sale_date"] = pd.to_datetime(df["sale_date"])
        df = df.sort_values(["shop_id", "item_id", "sale_date"])
        for (shop_id, item_id), grp in df.groupby(["shop_id", "item_id"]):
            lookup[(str(shop_id), str(item_id))] = [int(u) for u in grp["units_sold"].tail(30).tolist()]
        return lookup

    for key, rows in artifact.get("recent_history", {}).items():
        lookup[(str(key[0]), str(key[1]))] = [int(r["units_sold"]) for r in rows]
    return lookup


def _parse_forecast_date(raw_date: Any, fallback: date) -> date:
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    if isinstance(raw_date, str) and raw_date.strip():
        return date.fromisoformat(raw_date.strip()[:10])
    return fallback


def _normalize_weather_forecast(
    horizon_days: int,
    weather_forecast: Optional[List[dict]],
) -> List[Dict[str, Any]]:
    """Normalize weather_forecast to exactly `horizon_days` entries with sensible defaults."""
    start_date = date.today() + timedelta(days=1)
    if not weather_forecast:
        return [
            {
                "date": start_date + timedelta(days=i),
                "temp_c": DEFAULT_TEMP_C,
                "is_rainy": DEFAULT_IS_RAINY,
            }
            for i in range(horizon_days)
        ]

    normalized: List[Dict[str, Any]] = []
    for i in range(horizon_days):
        if i < len(weather_forecast):
            src = weather_forecast[i]
            fallback_dt = start_date + timedelta(days=i)
            dt = _parse_forecast_date(src.get("date"), fallback_dt)
        else:
            src = weather_forecast[-1]
            dt = normalized[-1]["date"] + timedelta(days=1)
        temp_c = float(src.get("temp_c", DEFAULT_TEMP_C)) if src.get("temp_c") is not None else DEFAULT_TEMP_C
        is_rainy = bool(src.get("is_rainy", DEFAULT_IS_RAINY))
        normalized.append({"date": dt, "temp_c": temp_c, "is_rainy": is_rainy})
    return normalized


def _format_weather_summary(weather_days: List[Dict[str, Any]]) -> str:
    if len(weather_days) == 1:
        w = weather_days[0]
        cond = "Rainy" if w["is_rainy"] else "Sunny"
        return f"{w['temp_c']:.0f}°C, {cond}"

    temps = [w["temp_c"] for w in weather_days]
    rainy_count = sum(1 for w in weather_days if w["is_rainy"])
    min_t, max_t = min(temps), max(temps)
    rain_str = f"{rainy_count} rainy day{'s' if rainy_count != 1 else ''}" if rainy_count else "mostly dry"
    return f"{min_t:.0f}–{max_t:.0f}°C ({rain_str})"


def _cold_start_predict_day(
    shop: ShopProfile,
    item: MenuItem,
    forecast_date: date,
    temp_c: float,
    is_rainy: bool,
    observed_history: List[int],
    artifact: Dict[str, Any],
) -> int:
    """Fallback prediction for onboarding shops/items with < 7 days of history."""
    item_baselines: Dict[str, float] = artifact.get("item_baselines", {})
    btype_baselines: Dict[str, float] = artifact.get("business_type_baselines", {})
    global_baseline: float = float(artifact.get("global_baseline", 35.0))

    prior = item_baselines.get(
        item.item_id,
        btype_baselines.get(shop.business_type.value, global_baseline),
    )
    if observed_history:
        obs_mean = float(np.mean(observed_history))
        weight = len(observed_history) / 7.0
        base = weight * obs_mean + (1.0 - weight) * prior
    else:
        base = prior

    dow = forecast_date.weekday()
    if shop.business_type == BusinessType.COFFEE_SHOP:
        dow_mult = COFFEE_DOW_MULT[dow]
    elif shop.business_type == BusinessType.FAST_FOOD:
        dow_mult = FAST_FOOD_DOW_MULT[dow]
    else:
        dow_mult = 0.5 * (COFFEE_DOW_MULT[dow] + FAST_FOOD_DOW_MULT[dow])

    payday_mult = 1.18 if dow in (4, 5) else 1.0

    weather_mult = 1.0
    is_iced = "ICED" in item.item_id.upper() or "iced" in item.name.lower()
    hot_drink_keywords = ("flat white", "latte", "cappuccino", "espresso", "americano", "cortado", "mocha")
    is_hot_drink = (not is_iced) and (
        item.item_id == "ITEM-FLAT-WHITE" or any(kw in item.name.lower() for kw in hot_drink_keywords)
    )

    if temp_c >= 27.0:
        if is_iced:
            weather_mult *= 1.0 + 0.25 + min(0.10, (temp_c - 27.0) * (0.10 / 7.0))
        elif is_hot_drink:
            weather_mult *= 0.84 if temp_c >= 31.0 else 0.90
    elif temp_c <= 18.0:
        if is_iced:
            weather_mult *= 0.80 if temp_c <= 12.0 else 0.85
        elif is_hot_drink:
            weather_mult *= 1.18 if temp_c <= 12.0 else 1.10

    if is_rainy:
        if shop.business_type == BusinessType.COFFEE_SHOP:
            weather_mult *= 0.85
        elif shop.business_type == BusinessType.FAST_FOOD:
            weather_mult *= 1.20

    return max(1, int(round(base * dow_mult * payday_mult * weather_mult)))


def _predict_single_row(
    X_row: pd.DataFrame,
    artifact: Dict[str, Any],
    use_fallback: bool,
) -> Tuple[int, bool]:
    """Predict a single row with primary model, falling back to LightGBM on error or slow inference."""
    primary_model = artifact["model"]
    fallback_model = artifact.get("fallback_model")

    if not use_fallback:
        t0 = time.perf_counter()
        try:
            raw_pred = float(primary_model.predict(X_row)[0])
            elapsed = time.perf_counter() - t0
            if fallback_model is not None and elapsed > TABICL_STEP_TIMEOUT_SEC:
                warnings.warn(
                    f"{artifact.get('model_name', 'Primary model')} inference took {elapsed:.2f}s "
                    f"(>{TABICL_STEP_TIMEOUT_SEC:.1f}s); switching to fallback for remaining steps."
                )
                return max(1, int(round(raw_pred))), True
            return max(1, int(round(raw_pred))), False
        except Exception as exc:
            if fallback_model is None:
                raise
            warnings.warn(
                f"{artifact.get('model_name', 'Primary model')} prediction failed ({exc}); "
                f"falling back to {artifact.get('fallback_model_name', 'LightGBM')}."
            )
            use_fallback = True

    active_fallback = fallback_model if fallback_model is not None else primary_model
    raw_pred = float(active_fallback.predict(X_row)[0])
    return max(1, int(round(raw_pred))), True


def _predict_item_horizon(
    shop: ShopProfile,
    item: MenuItem,
    weather_days: List[Dict[str, Any]],
    history_units: List[int],
    artifact: Dict[str, Any],
) -> List[int]:
    """Predict daily unit sales for one menu item across 1..horizon_days."""
    if len(history_units) < 7:
        return [
            _cold_start_predict_day(
                shop=shop,
                item=item,
                forecast_date=w["date"],
                temp_c=w["temp_c"],
                is_rainy=w["is_rainy"],
                observed_history=history_units,
                artifact=artifact,
            )
            for w in weather_days
        ]

    encoder = artifact["encoder"]
    rolling_buf = list(history_units)
    daily_preds: List[int] = []
    use_fallback = False

    for w in weather_days:
        dt: date = w["date"]
        dow = dt.weekday()
        row_df = pd.DataFrame(
            [
                {
                    "day_of_week": dow,
                    "is_weekend": int(dow >= 5),
                    "month": dt.month,
                    "temp_c": float(w["temp_c"]),
                    "is_rainy": int(bool(w["is_rainy"])),
                    "lag_1_units": float(rolling_buf[-1]),
                    "lag_7_units": float(rolling_buf[-7]),
                    "rolling_mean_7d": float(np.mean(rolling_buf[-7:])),
                    "selling_price": float(item.selling_price),
                    "business_type": shop.business_type.value,
                    "item_id": item.item_id,
                }
            ]
        )
        X_row = encode_features(row_df, encoder, fit=False)
        pred_units, use_fallback = _predict_single_row(X_row, artifact, use_fallback=use_fallback)
        daily_preds.append(pred_units)
        rolling_buf.append(pred_units)

    return daily_preds


def _safety_buffer_pct(sku: IngredientSKU) -> float:
    """Return safety buffer fraction: 10% short shelf-life, 20% dry/long-life goods, 15% default."""
    if sku.shelf_life_days <= 4:
        return 0.10
    if sku.shelf_life_days >= 60:
        return 0.20
    return 0.15


def _build_order_recommendations(
    shop: ShopProfile,
    sku_daily_usage: Dict[str, List[float]],
    horizon_days: int,
    reference_date: date,
) -> List[IngredientOrderRecommendation]:
    """Convert BOM daily usage into pack-rounded order quantities, stockout risks, and spoilage alerts."""
    inv_map: Dict[str, InventoryItem] = {inv.sku_id: inv for inv in shop.inventory}
    recs: List[IngredientOrderRecommendation] = []

    for sku_id, daily_usages in sku_daily_usage.items():
        sku = SKU_MAP.get(sku_id)
        if sku is None:
            continue

        inv_item = inv_map.get(sku_id)
        current_stock = float(inv_item.quantity_on_hand) if inv_item else 0.0
        predicted_usage = round(sum(daily_usages), 2)
        avg_daily_usage = predicted_usage / max(1, horizon_days)

        safety_buffer = round(predicted_usage * _safety_buffer_pct(sku), 2)
        net_needed = max(0.0, predicted_usage + safety_buffer - current_stock)
        recommended_packs = int(math.ceil(net_needed / sku.pack_size)) if net_needed > 0 else 0
        recommended_order_qty = round(recommended_packs * sku.pack_size, 2)
        estimated_solo_cost = round(recommended_order_qty * sku.base_unit_price, 2)

        # Stockout risk classification
        stockout_note: Optional[str] = None
        if current_stock < avg_daily_usage * 0.8:
            stockout_risk = RiskLevel.HIGH
            stockout_note = (
                f"Runs out before closing ({current_stock:g}{sku.unit} on hand vs "
                f"{avg_daily_usage:.1f}{sku.unit}/day usage)"
            )
        elif current_stock < predicted_usage:
            stockout_risk = RiskLevel.MEDIUM
            stockout_note = (
                f"Covers part of {horizon_days}-day demand ({current_stock:g}{sku.unit} on hand vs "
                f"{predicted_usage:.1f}{sku.unit} needed)"
            )
        else:
            stockout_risk = RiskLevel.LOW

        # Spoilage check (expiry within 2 days and excess stock above projected demand)
        expiring_soon_qty = 0.0
        spoilage_alert: Optional[str] = None
        if inv_item and inv_item.nearest_expiry_date is not None:
            days_to_expiry = (inv_item.nearest_expiry_date - reference_date).days
            if days_to_expiry <= 2:
                if days_to_expiry <= 0:
                    usage_before_expiry = 0.0
                elif days_to_expiry <= len(daily_usages):
                    usage_before_expiry = sum(daily_usages[:days_to_expiry])
                else:
                    extra_days = days_to_expiry - len(daily_usages)
                    usage_before_expiry = sum(daily_usages) + extra_days * avg_daily_usage

                excess = max(0.0, current_stock - usage_before_expiry)
                if excess > 0:
                    expiring_soon_qty = round(excess, 2)
                    when_str = (
                        "today"
                        if days_to_expiry <= 0
                        else ("tomorrow" if days_to_expiry == 1 else f"in {days_to_expiry} days")
                    )
                    spoilage_alert = (
                        f"~{expiring_soon_qty:g}{sku.unit} of {sku.name} expires {when_str} "
                        f"above projected demand — run a bundle/promo"
                    )

        recs.append(
            IngredientOrderRecommendation(
                sku_id=sku.sku_id,
                sku_name=sku.name,
                unit=sku.unit,
                current_stock=round(current_stock, 2),
                predicted_usage=predicted_usage,
                safety_buffer=safety_buffer,
                recommended_order_qty=recommended_order_qty,
                recommended_packs=recommended_packs,
                estimated_solo_cost=estimated_solo_cost,
                stockout_risk=stockout_risk,
                stockout_note=stockout_note,
                expiring_soon_qty=expiring_soon_qty,
                spoilage_alert=spoilage_alert,
            )
        )

    risk_priority = {RiskLevel.HIGH: 0, RiskLevel.MEDIUM: 1, RiskLevel.LOW: 2}
    recs.sort(key=lambda r: (risk_priority[r.stockout_risk], -r.recommended_order_qty, r.sku_name))
    return recs


def _generate_key_insights(
    shop: ShopProfile,
    horizon_days: int,
    weather_days: List[Dict[str, Any]],
    item_forecasts: List[ItemSalesForecast],
    order_recs: List[IngredientOrderRecommendation],
) -> List[str]:
    """Create 2-3 crisp plain-English bullets for WhatsApp morning/night digests."""
    insights: List[str] = []

    avg_temp = float(np.mean([w["temp_c"] for w in weather_days]))
    rainy_days = sum(1 for w in weather_days if w["is_rainy"])
    is_mostly_rainy = rainy_days > (len(weather_days) / 2.0)

    # 1. Weather impact bullet
    if shop.business_type == BusinessType.COFFEE_SHOP:
        if avg_temp >= 27.0 and not is_mostly_rainy:
            insights.append(
                f"Hot sunny weather ({avg_temp:.0f}°C) surges Iced Oat Latte demand (+25–35%) "
                f"while cooling hot Flat White volume (-10%)."
            )
        elif is_mostly_rainy:
            insights.append(
                f"Rainy forecast ({avg_temp:.0f}°C) reduces walk-in coffee traffic (~15%) — "
                f"keep perishable pastry prep lean."
            )
        else:
            insights.append(
                f"Mild {avg_temp:.0f}°C conditions keep hot espresso and iced drink demand balanced."
            )
    else:
        if is_mostly_rainy or rainy_days > 0:
            insights.append(
                f"Rainy conditions ({rainy_days}/{len(weather_days)} days) boost burger & fries "
                f"delivery orders (+20%) — prep extra patties and buns."
            )
        else:
            insights.append(
                f"Dry {avg_temp:.0f}°C weather supports steady burger and fries traffic across "
                f"the {horizon_days}-day window."
            )

    # 2. Top stockout / spoilage alert bullet
    high_risks = [r for r in order_recs if r.stockout_risk == RiskLevel.HIGH]
    spoilage_risks = [r for r in order_recs if r.spoilage_alert]
    med_risks = [r for r in order_recs if r.stockout_risk == RiskLevel.MEDIUM]

    if high_risks:
        top = high_risks[0]
        insights.append(
            f"Urgent restock: {top.sku_name} ({top.current_stock:g}{top.unit} left) is at HIGH "
            f"stockout risk — order {top.recommended_packs} pack(s) ({top.recommended_order_qty:g}{top.unit})."
        )
    elif spoilage_risks:
        insights.append(f"Spoilage watch: {spoilage_risks[0].spoilage_alert}.")
    elif med_risks:
        top = med_risks[0]
        insights.append(
            f"Upcoming reorder: {top.sku_name} needs {top.recommended_order_qty:g}{top.unit} "
            f"({top.recommended_packs} pack(s)) to cover {horizon_days}-day demand."
        )
    else:
        insights.append(
            f"Inventory buffers look healthy across all SKUs for the next {horizon_days} day(s)."
        )

    # 3. Top profit driver bullet
    if item_forecasts:
        top_item = max(item_forecasts, key=lambda f: f.predicted_profit)
        insights.append(
            f"Top profit driver: {top_item.item_name} ({top_item.predicted_units} units, "
            f"${top_item.predicted_revenue:,.2f} revenue, ${top_item.predicted_profit:,.2f} profit)."
        )

    return insights[:3]


def predict_shop(
    shop: ShopProfile,
    horizon_days: int = 1,
    weather_forecast: list[dict] | None = None,
) -> ForecastResponse:
    """Predict item sales, BOM ingredient usage, reorder quantities, and risks for a shop."""
    horizon = max(1, int(horizon_days))
    artifact = _load_model_artifact()
    history_lookup = _load_sales_history_lookup(artifact)
    weather_days = _normalize_weather_forecast(horizon, weather_forecast)

    item_forecasts: List[ItemSalesForecast] = []
    sku_daily_usage: Dict[str, List[float]] = {}
    total_revenue = 0.0
    total_profit = 0.0

    for item in shop.menu:
        history_units = history_lookup.get((shop.shop_id, item.item_id), [])
        daily_preds = _predict_item_horizon(
            shop=shop,
            item=item,
            weather_days=weather_days,
            history_units=history_units,
            artifact=artifact,
        )

        total_units = int(sum(daily_preds))
        rev = round(total_units * item.selling_price, 2)
        prof = round(rev * item.margin_pct, 2)
        total_revenue += rev
        total_profit += prof

        item_forecasts.append(
            ItemSalesForecast(
                item_id=item.item_id,
                item_name=item.name,
                predicted_units=total_units,
                predicted_revenue=rev,
                predicted_profit=prof,
            )
        )

        for comp in item.recipe:
            if comp.sku_id not in sku_daily_usage:
                sku_daily_usage[comp.sku_id] = [0.0] * horizon
            for d_idx, day_units in enumerate(daily_preds):
                sku_daily_usage[comp.sku_id][d_idx] += day_units * comp.quantity_per_item

    order_recs = _build_order_recommendations(
        shop=shop,
        sku_daily_usage=sku_daily_usage,
        horizon_days=horizon,
        reference_date=date.today(),
    )

    predicted_revenue = round(total_revenue, 2)
    predicted_gross_profit = round(total_profit, 2)
    predicted_cogs = round(predicted_revenue - predicted_gross_profit, 2)
    predicted_waste_cost = round(
        sum(
            rec.expiring_soon_qty * SKU_MAP[rec.sku_id].base_unit_price
            for rec in order_recs
            if rec.expiring_soon_qty > 0 and rec.sku_id in SKU_MAP
        ),
        2,
    )

    key_insights = _generate_key_insights(
        shop=shop,
        horizon_days=horizon,
        weather_days=weather_days,
        item_forecasts=item_forecasts,
        order_recs=order_recs,
    )

    return ForecastResponse(
        shop_id=shop.shop_id,
        shop_name=shop.name,
        horizon_days=horizon,
        weather_summary=_format_weather_summary(weather_days),
        predicted_revenue=predicted_revenue,
        predicted_cogs=predicted_cogs,
        predicted_gross_profit=predicted_gross_profit,
        predicted_waste_cost=predicted_waste_cost,
        item_forecasts=item_forecasts,
        order_recommendations=order_recs,
        key_insights=key_insights,
    )
