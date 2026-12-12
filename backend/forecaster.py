"""Weather + predict_shop() glue.

Uses Person 1's `ml.predictor.predict_shop` automatically once it exists on the path;
until then falls back to a deterministic mock with the exact same signature.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from backend.weather import get_weather
from shared.catalog import SKU_MAP
from shared.contracts import (
    ForecastResponse,
    IngredientOrderRecommendation,
    ItemSalesForecast,
    RiskLevel,
    ShopProfile,
)

log = logging.getLogger(__name__)

FALLBACK_NOTE = "Estimate from fallback heuristic (ML model not loaded)."

try:
    from ml.predictor import predict_shop  # Person 1's real model

    ML_LOADED = True
    ML_IMPORT_ERROR = None
except Exception as exc:  # also covers a missing model.joblib (gitignored) loaded at import
    log.warning("ml.predictor not available (%s); using fallback heuristic predictor", exc)
    ML_LOADED = False
    ML_IMPORT_ERROR = str(exc)

    def _weather_mult(day: dict) -> float:
        if day.get("is_rainy"):
            return 0.90
        return 1.22 if day.get("temp_c", 22.0) >= 28 else 1.0

    def predict_shop(  # type: ignore[no-redef]
        shop: ShopProfile,
        horizon_days: int = 1,
        weather_forecast: Optional[List[dict]] = None,
    ) -> ForecastResponse:
        days = (weather_forecast or [])[:horizon_days]
        days += [{"temp_c": 22.0, "is_rainy": False}] * (horizon_days - len(days))
        mult_sum = sum(_weather_mult(d) for d in days)

        items: List[ItemSalesForecast] = []
        usage: Dict[str, float] = {}
        revenue = profit = 0.0
        for item in shop.menu:
            base = 48 if ("LATTE" in item.item_id or "BURGER" in item.item_id) else 32
            units = int(round(base * mult_sum))
            rev = round(units * item.selling_price, 2)
            prof = round(rev * item.margin_pct, 2)
            revenue += rev
            profit += prof
            items.append(ItemSalesForecast(item_id=item.item_id, item_name=item.name,
                                           predicted_units=units, predicted_revenue=rev, predicted_profit=prof))
            for comp in item.recipe:
                usage[comp.sku_id] = usage.get(comp.sku_id, 0.0) + units * comp.quantity_per_item

        on_hand = {inv.sku_id: inv.quantity_on_hand for inv in shop.inventory}
        recs: List[IngredientOrderRecommendation] = []
        for sku_id, used in usage.items():
            sku = SKU_MAP[sku_id]
            stock = on_hand.get(sku_id, 0.0)
            safety = round(used * 0.15, 2)
            needed = max(0.0, used + safety - stock)
            packs = int(-(-needed // sku.pack_size)) if needed > 0 else 0
            qty = round(packs * sku.pack_size, 2)
            risk = RiskLevel.HIGH if stock < used * 0.6 else (RiskLevel.MEDIUM if stock < used else RiskLevel.LOW)
            recs.append(IngredientOrderRecommendation(
                sku_id=sku_id, sku_name=sku.name, unit=sku.unit, current_stock=stock,
                predicted_usage=round(used, 2), safety_buffer=safety, recommended_order_qty=qty,
                recommended_packs=packs, estimated_solo_cost=round(qty * sku.base_unit_price, 2),
                stockout_risk=risk,
                stockout_note=f"Low buffer ({stock}{sku.unit} on hand vs {used:.1f}{sku.unit} needed)"
                if risk == RiskLevel.HIGH else None,
            ))

        avg_temp = sum(d.get("temp_c", 22.0) for d in days) / len(days)
        rainy = sum(1 for d in days if d.get("is_rainy"))
        return ForecastResponse(
            shop_id=shop.shop_id,
            shop_name=shop.name,
            horizon_days=horizon_days,
            weather_summary=f"{avg_temp:.0f}°C avg, {rainy} rainy day(s)",
            predicted_revenue=round(revenue, 2),
            predicted_cogs=round(revenue - profit, 2),
            predicted_gross_profit=round(profit, 2),
            predicted_waste_cost=round(revenue * 0.025, 2),
            item_forecasts=items,
            order_recommendations=recs,
            key_insights=[
                f"Weather impact: demand {(mult_sum / horizon_days - 1) * 100:+.0f}% vs a normal day.",
                FALLBACK_NOTE,
            ],
        )


def run_forecast(
    shop: ShopProfile,
    horizon_days: int = 1,
    override_temp_c: Optional[float] = None,
    override_is_rainy: Optional[bool] = None,
    start_offset: int = 1,  # 1 = from tomorrow (API default); 0 = from today (morning brief)
) -> ForecastResponse:
    weather = [dict(d) for d in get_weather(shop.latitude, shop.longitude, horizon_days, start_offset)]
    for day in weather:  # "what if it rains?" scenarios from the bot
        if override_temp_c is not None:
            day["temp_c"] = override_temp_c
        if override_is_rainy is not None:
            day["is_rainy"] = override_is_rainy
    return predict_shop(shop, horizon_days=horizon_days, weather_forecast=weather)
