"""Standalone out-of-distribution walk-in generalization test for Phase 2 ML.

Verifies that `predict_shop()` generalizes cleanly to unseen cafés outside
`ml/data/shops_seed.json` and `ml/data/sales_history.csv`:
    1. Zero-History Day-1 Walk-In (`shop_walkin_beyazit_01`)
    2. 3-Day Notebook Walk-In + Weather Flip (`shop_walkin_fatih_02`)

Run with:
    python -m ml.test_walkin
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Dict, Iterator, List, Tuple

import pandas as pd

import ml.predictor as predictor_mod
from ml.predictor import _load_model_artifact, _load_sales_history_lookup, predict_shop
from ml.train import SALES_HISTORY_PATH, SHOPS_SEED_PATH
from shared.contracts import (
    BusinessType,
    ForecastResponse,
    InventoryItem,
    MenuItem,
    RecipeComponent,
    RiskLevel,
    ShopProfile,
)


def build_beyazit_zero_history_shop(reference_date: date) -> ShopProfile:
    """Shop 1: Newly onboarded specialty cafe near Beyazit with 0 days of history."""
    return ShopProfile(
        shop_id="shop_walkin_beyazit_01",
        name="Beyazit Roastery & Bakehouse",
        business_type=BusinessType.COFFEE_SHOP,
        neighborhood="Beyazıt",
        latitude=41.0108,
        longitude=28.9639,
        whatsapp_number="+905550101001",
        menu=[
            MenuItem(
                item_id="ITEM-ICED-OAT-LATTE",
                name="Iced Oat Latte",
                selling_price=6.90,
                margin_pct=0.75,
                recipe=[
                    RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                    RecipeComponent(sku_id="ING-OAT-MILK", quantity_per_item=0.25),
                    RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
                ],
            ),
            MenuItem(
                item_id="ITEM-FLAT-WHITE",
                name="Flat White",
                selling_price=5.60,
                margin_pct=0.78,
                recipe=[
                    RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                    RecipeComponent(sku_id="ING-WHOLE-MILK", quantity_per_item=0.18),
                    RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
                ],
            ),
            MenuItem(
                item_id="ITEM-CROISSANT",
                name="Butter Croissant",
                selling_price=4.75,
                margin_pct=0.71,
                recipe=[
                    RecipeComponent(sku_id="ING-CROISSANT-FROZEN", quantity_per_item=1.0),
                    RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
                ],
            ),
        ],
        inventory=[
            InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=8.5),
            InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=2.5),  # Low stock -> HIGH risk
            InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=18.0),
            InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=420.0),
            InventoryItem(
                sku_id="ING-CROISSANT-FROZEN",
                quantity_on_hand=96.0,
                nearest_expiry_date=reference_date + timedelta(days=1),  # Expires tomorrow -> spoilage alert
            ),
            InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=220.0),
        ],
    )


def build_fatih_three_day_shop() -> ShopProfile:
    """Shop 2: Unseen cafe near Fatih with 3 days of noisy notebook sales injected at runtime."""
    return ShopProfile(
        shop_id="shop_walkin_fatih_02",
        name="Fatih Courtyard Espresso",
        business_type=BusinessType.COFFEE_SHOP,
        neighborhood="Fatih",
        latitude=41.0186,
        longitude=28.9498,
        whatsapp_number="+905550102002",
        menu=[
            MenuItem(
                item_id="ITEM-ICED-OAT-LATTE",
                name="Iced Oat Latte",
                selling_price=6.20,
                margin_pct=0.73,
                recipe=[
                    RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                    RecipeComponent(sku_id="ING-OAT-MILK", quantity_per_item=0.24),
                    RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
                ],
            ),
            MenuItem(
                item_id="ITEM-FLAT-WHITE",
                name="Flat White",
                selling_price=5.10,
                margin_pct=0.76,
                recipe=[
                    RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                    RecipeComponent(sku_id="ING-WHOLE-MILK", quantity_per_item=0.18),
                    RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
                ],
            ),
            MenuItem(
                item_id="ITEM-CROISSANT",
                name="Butter Croissant",
                selling_price=4.20,
                margin_pct=0.69,
                recipe=[
                    RecipeComponent(sku_id="ING-CROISSANT-FROZEN", quantity_per_item=1.0),
                    RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
                ],
            ),
        ],
        inventory=[
            InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=10.0),
            InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=12.0),
            InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=16.0),
            InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=500.0),
            InventoryItem(sku_id="ING-CROISSANT-FROZEN", quantity_on_hand=35.0),
            InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=180.0),
        ],
    )


@contextmanager
def inject_runtime_history(extra_history: Dict[Tuple[str, str], List[int]]) -> Iterator[None]:
    """Temporarily inject runtime notebook sales without modifying CSVs on disk."""
    original_fn = predictor_mod._load_sales_history_lookup

    def _patched_lookup(artifact: dict) -> Dict[Tuple[str, str], List[int]]:
        lookup = original_fn(artifact)
        lookup.update({k: list(v) for k, v in extra_history.items()})
        return lookup

    predictor_mod._load_sales_history_lookup = _patched_lookup
    try:
        yield
    finally:
        predictor_mod._load_sales_history_lookup = original_fn


def assert_unseen_shops(shop_ids: List[str]) -> None:
    """Confirm test shops do not exist in training seed JSON or sales history CSV."""
    with SHOPS_SEED_PATH.open("r", encoding="utf-8") as f:
        seed_ids = {s["shop_id"] for s in json.load(f)}
    csv_ids = set(pd.read_csv(SALES_HISTORY_PATH, usecols=["shop_id"])["shop_id"].unique())

    for sid in shop_ids:
        assert sid not in seed_ids, f"{sid} unexpectedly found in shops_seed.json!"
        assert sid not in csv_ids, f"{sid} unexpectedly found in sales_history.csv!"


def assert_valid_forecast(resp: ForecastResponse) -> None:
    """Verify ForecastResponse invariants: non-negative numbers and zero NaNs."""
    assert isinstance(resp, ForecastResponse)
    scalar_fields = [
        resp.predicted_revenue,
        resp.predicted_cogs,
        resp.predicted_gross_profit,
        resp.predicted_waste_cost,
    ]
    for val in scalar_fields:
        assert not math.isnan(val), "Found NaN in ForecastResponse totals"
        assert val >= 0.0, f"Negative scalar value in ForecastResponse: {val}"

    assert len(resp.item_forecasts) > 0
    for item in resp.item_forecasts:
        assert item.predicted_units >= 0
        for val in (item.predicted_revenue, item.predicted_profit):
            assert not math.isnan(val) and val >= 0.0

    assert len(resp.order_recommendations) > 0
    for rec in resp.order_recommendations:
        for val in (
            rec.current_stock,
            rec.predicted_usage,
            rec.safety_buffer,
            rec.recommended_order_qty,
            rec.estimated_solo_cost,
            rec.expiring_soon_qty,
        ):
            assert not math.isnan(val) and val >= 0.0
        assert rec.recommended_packs >= 0

    assert len(resp.key_insights) >= 2


def print_forecast_report(
    label: str,
    resp: ForecastResponse,
    latency_ms: float,
    model_path_desc: str,
) -> None:
    """Pretty-print forecast financials, BOM order plan, risks, and insights."""
    print("=" * 78)
    print(f"{label}")
    print(
        f"Shop: {resp.shop_name} ({resp.shop_id}) | Horizon: {resp.horizon_days}d | "
        f"Weather: {resp.weather_summary}"
    )
    print(f"Inference: {latency_ms:.2f} ms | Path: {model_path_desc}")
    print(
        f"Financials: Revenue=${resp.predicted_revenue:,.2f} | "
        f"COGS=${resp.predicted_cogs:,.2f} | "
        f"Gross Profit=${resp.predicted_gross_profit:,.2f} | "
        f"Waste Risk=${resp.predicted_waste_cost:,.2f}"
    )

    print("  Menu Item Forecasts:")
    for item in resp.item_forecasts:
        print(
            f"    - {item.item_name:<20} ({item.item_id}): "
            f"{item.predicted_units:>4} units | rev=${item.predicted_revenue:>8,.2f} | "
            f"profit=${item.predicted_profit:>8,.2f}"
        )

    print("  BOM Ingredient Plan & Alerts:")
    for rec in resp.order_recommendations:
        alerts: List[str] = []
        if rec.stockout_note:
            alerts.append(f"STOCKOUT: {rec.stockout_note}")
        if rec.spoilage_alert:
            alerts.append(f"SPOILAGE: {rec.spoilage_alert}")
        alert_suffix = f" | {' ; '.join(alerts)}" if alerts else ""
        print(
            f"    - {rec.sku_id:<22} | stock={rec.current_stock:>6.1f}{rec.unit:<3} | "
            f"usage={rec.predicted_usage:>6.1f} | buf={rec.safety_buffer:>5.1f} | "
            f"order={rec.recommended_packs:>2} packs ({rec.recommended_order_qty:>6.1f}{rec.unit}) | "
            f"risk={rec.stockout_risk.value.upper():<6}{alert_suffix}"
        )

    print("  Key Insights:")
    for bullet in resp.key_insights:
        print(f"    * {bullet}")


def run_timed_prediction(
    shop: ShopProfile,
    horizon_days: int,
    weather_forecast: list[dict] | None,
    history_days: int,
    artifact: dict,
) -> tuple[ForecastResponse, float, str]:
    """Execute predict_shop and return (ForecastResponse, latency_ms, active_path_description)."""
    t0 = time.perf_counter()
    resp = predict_shop(shop, horizon_days=horizon_days, weather_forecast=weather_forecast)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    assert_valid_forecast(resp)

    if history_days < 7:
        path_desc = (
            f"Cold-Start Blending ({history_days}d history -> "
            f"{artifact.get('model_name', 'TabICLRegressor')} catalog/item prior + weather/DOW)"
        )
    else:
        path_desc = f"{artifact.get('model_name', 'TabICLRegressor')} (fallback: {artifact.get('fallback_model_name')})"
    return resp, latency_ms, path_desc


def main() -> None:
    artifact = _load_model_artifact()
    # Warm up lookup once before timing individual walk-in predictions
    _ = _load_sales_history_lookup(artifact)

    beyazit_shop = build_beyazit_zero_history_shop(reference_date=date.today())
    fatih_shop = build_fatih_three_day_shop()
    assert_unseen_shops([beyazit_shop.shop_id, fatih_shop.shop_id])

    # ------------------------------------------------------------------
    # Shop 1: Zero-History Day-1 Walk-In (horizon_days=1 and 7)
    # ------------------------------------------------------------------
    b_h1, b_h1_ms, b_path = run_timed_prediction(
        beyazit_shop, horizon_days=1, weather_forecast=None, history_days=0, artifact=artifact
    )
    print_forecast_report("SHOP 1 — Zero-History Walk-In (Horizon = 1 Day)", b_h1, b_h1_ms, b_path)

    b_h7, b_h7_ms, _ = run_timed_prediction(
        beyazit_shop, horizon_days=7, weather_forecast=None, history_days=0, artifact=artifact
    )
    print_forecast_report("SHOP 1 — Zero-History Walk-In (Horizon = 7 Days)", b_h7, b_h7_ms, b_path)

    # Assertions for Shop 1 stockout & spoilage triggers
    b_recs = {r.sku_id: r for r in b_h1.order_recommendations}
    assert b_recs["ING-OAT-MILK"].stockout_risk == RiskLevel.HIGH, (
        f"Expected HIGH stockout risk for ING-OAT-MILK, got {b_recs['ING-OAT-MILK'].stockout_risk}"
    )
    assert b_recs["ING-CROISSANT-FROZEN"].spoilage_alert is not None, (
        "Expected spoilage_alert for expiring ING-CROISSANT-FROZEN!"
    )
    assert b_recs["ING-CROISSANT-FROZEN"].expiring_soon_qty > 0

    # ------------------------------------------------------------------
    # Shop 2: 3-Day Notebook Walk-In + Weather Flip (horizon=1 & 7)
    # ------------------------------------------------------------------
    manual_3day_history = {
        (fatih_shop.shop_id, "ITEM-ICED-OAT-LATTE"): [41, 49, 36],
        (fatih_shop.shop_id, "ITEM-FLAT-WHITE"): [39, 44, 35],
        (fatih_shop.shop_id, "ITEM-CROISSANT"): [28, 35, 25],
    }

    cold_rainy = [{"date": "2026-12-13", "temp_c": 8.0, "is_rainy": True}]
    hot_sunny = [{"date": "2026-12-14", "temp_c": 32.0, "is_rainy": False}]

    with inject_runtime_history(manual_3day_history):
        f_cold, f_cold_ms, f_path = run_timed_prediction(
            fatih_shop, horizon_days=1, weather_forecast=cold_rainy, history_days=3, artifact=artifact
        )
        print_forecast_report(
            "SHOP 2 — 3-Day Notebook Walk-In (Cold & Rainy: 8°C, Rain)", f_cold, f_cold_ms, f_path
        )

        f_hot, f_hot_ms, _ = run_timed_prediction(
            fatih_shop, horizon_days=1, weather_forecast=hot_sunny, history_days=3, artifact=artifact
        )
        print_forecast_report(
            "SHOP 2 — 3-Day Notebook Walk-In (Hot & Sunny: 32°C, Clear)", f_hot, f_hot_ms, f_path
        )

        f_h7, f_h7_ms, _ = run_timed_prediction(
            fatih_shop, horizon_days=7, weather_forecast=hot_sunny, history_days=3, artifact=artifact
        )
        print_forecast_report(
            "SHOP 2 — 3-Day Notebook Walk-In (Horizon = 7 Days, 32°C Clear)", f_h7, f_h7_ms, f_path
        )

    cold_items = {f.item_id: f.predicted_units for f in f_cold.item_forecasts}
    hot_items = {f.item_id: f.predicted_units for f in f_hot.item_forecasts}
    assert hot_items["ITEM-ICED-OAT-LATTE"] > cold_items["ITEM-ICED-OAT-LATTE"], (
        f"Expected Iced Oat Latte to increase from 8C Rain ({cold_items['ITEM-ICED-OAT-LATTE']}) "
        f"to 32C Sunny ({hot_items['ITEM-ICED-OAT-LATTE']})"
    )
    assert hot_items["ITEM-FLAT-WHITE"] < cold_items["ITEM-FLAT-WHITE"], (
        f"Expected Flat White to decrease from 8C Rain ({cold_items['ITEM-FLAT-WHITE']}) "
        f"to 32C Sunny ({hot_items['ITEM-FLAT-WHITE']})"
    )

    print("=" * 78)
    print(
        f"ALL WALK-IN GENERALIZATION ASSERTIONS PASSED! "
        f"(Iced Latte: {cold_items['ITEM-ICED-OAT-LATTE']} -> {hot_items['ITEM-ICED-OAT-LATTE']}, "
        f"Flat White: {cold_items['ITEM-FLAT-WHITE']} -> {hot_items['ITEM-FLAT-WHITE']})"
    )


if __name__ == "__main__":
    main()
