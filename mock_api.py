"""Phase 1 Mock FastAPI Server.

Implements every endpoint from the shared contract using deterministic mock data
from `shared/catalog.py`. Run this immediately so Person 2 and Person 3 can
build and test against live HTTP + Swagger (`/docs`) while Person 1 builds the ML model.

Run with:
    uvicorn mock_api:app --reload --port 8000
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Dict, List

from fastapi import FastAPI, HTTPException

from shared.catalog import SAMPLE_SHOPS, SKU_MAP, STANDARD_SKUS
from shared.contracts import (
    BriefingPayload,
    BulkPoolJoinRequest,
    BulkPoolJoinResponse,
    BulkPoolOffer,
    ForecastRequest,
    ForecastResponse,
    IngredientOrderRecommendation,
    InventoryUpdateRequest,
    InventoryUpdateResponse,
    ItemSalesForecast,
    PoolStatus,
    RiskLevel,
    ShopProfile,
)

app = FastAPI(
    title="Predictive Supply & Bulk-Order API (Phase 1 Mock)",
    version="0.1.0",
)

# In-memory state for Phase 1 parallel testing
SHOPS_DB: Dict[str, ShopProfile] = {shop.shop_id: shop.model_copy(deep=True) for shop in SAMPLE_SHOPS}

POOLS_DB: Dict[str, BulkPoolOffer] = {
    "pool_oat_downtown": BulkPoolOffer(
        pool_id="pool_oat_downtown",
        sku_id="ING-OAT-MILK",
        sku_name="Barista Oat Milk",
        unit="L",
        neighborhood="Downtown",
        delivery_date=date.today() + timedelta(days=1),
        cutoff_time=datetime.utcnow() + timedelta(hours=4),
        status=PoolStatus.OPEN,
        participating_shop_count=3,
        total_pooled_qty=132.0,
        solo_unit_price=4.20,
        current_pooled_unit_price=3.78,
        next_tier_min_qty=150.0,
        next_tier_unit_price=3.36,
        shop_requested_qty=36.0,
        shop_has_joined=False,
        estimated_shop_savings=15.12,
    ),
    "pool_beans_downtown": BulkPoolOffer(
        pool_id="pool_beans_downtown",
        sku_id="ING-ARABICA-BEANS",
        sku_name="House Arabica Espresso Beans",
        unit="kg",
        neighborhood="Downtown",
        delivery_date=date.today() + timedelta(days=2),
        cutoff_time=datetime.utcnow() + timedelta(hours=6),
        status=PoolStatus.OPEN,
        participating_shop_count=4,
        total_pooled_qty=55.0,
        solo_unit_price=24.00,
        current_pooled_unit_price=21.60,
        next_tier_min_qty=60.0,
        next_tier_unit_price=19.20,
        shop_requested_qty=10.0,
        shop_has_joined=False,
        estimated_shop_savings=24.00,
    ),
}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "mode": "phase1_mock"}


@app.get("/catalog/skus")
def list_standard_skus():
    return STANDARD_SKUS


@app.get("/shops", response_model=List[ShopProfile])
def list_shops():
    return list(SHOPS_DB.values())


@app.get("/shops/{shop_id}", response_model=ShopProfile)
def get_shop(shop_id: str):
    if shop_id not in SHOPS_DB:
        raise HTTPException(status_code=404, detail=f"Shop '{shop_id}' not found")
    return SHOPS_DB[shop_id]


@app.post("/forecasts/predict", response_model=ForecastResponse)
def predict_forecast(req: ForecastRequest):
    """Mock forecast matching Person 1's exact output contract."""
    shop = SHOPS_DB.get(req.shop_id)
    if not shop:
        raise HTTPException(status_code=404, detail=f"Shop '{req.shop_id}' not found")

    scale = req.horizon_days
    temp = req.override_temp_c if req.override_temp_c is not None else 29.0
    rainy = bool(req.override_is_rainy)
    weather_mult = 1.22 if temp >= 28 and not rainy else (0.90 if rainy else 1.0)

    item_forecasts: List[ItemSalesForecast] = []
    sku_usage: Dict[str, float] = {}
    total_revenue = 0.0
    total_profit = 0.0

    for item in shop.menu:
        base_units = 48 if "LATTE" in item.item_id or "BURGER" in item.item_id else 32
        units = int(round(base_units * scale * weather_mult))
        rev = round(units * item.selling_price, 2)
        prof = round(rev * item.margin_pct, 2)
        total_revenue += rev
        total_profit += prof

        item_forecasts.append(
            ItemSalesForecast(
                item_id=item.item_id,
                item_name=item.name,
                predicted_units=units,
                predicted_revenue=rev,
                predicted_profit=prof,
            )
        )
        for comp in item.recipe:
            sku_usage[comp.sku_id] = sku_usage.get(comp.sku_id, 0.0) + units * comp.quantity_per_item

    inv_map = {inv.sku_id: inv.quantity_on_hand for inv in shop.inventory}
    order_recs: List[IngredientOrderRecommendation] = []
    for sku_id, usage in sku_usage.items():
        sku = SKU_MAP[sku_id]
        on_hand = inv_map.get(sku_id, 0.0)
        safety = round(usage * 0.15, 2)
        needed = max(0.0, usage + safety - on_hand)
        packs = int(-(-needed // sku.pack_size)) if needed > 0 else 0
        order_qty = round(packs * sku.pack_size, 2)

        risk = RiskLevel.HIGH if on_hand < usage * 0.6 else (RiskLevel.MEDIUM if on_hand < usage else RiskLevel.LOW)
        order_recs.append(
            IngredientOrderRecommendation(
                sku_id=sku_id,
                sku_name=sku.name,
                unit=sku.unit,
                current_stock=on_hand,
                predicted_usage=round(usage, 2),
                safety_buffer=safety,
                recommended_order_qty=order_qty,
                recommended_packs=packs,
                estimated_solo_cost=round(order_qty * sku.base_unit_price, 2),
                stockout_risk=risk,
                stockout_note=f"Low buffer ({on_hand}{sku.unit} on hand vs {round(usage, 1)}{sku.unit} needed)"
                if risk == RiskLevel.HIGH
                else None,
            )
        )

    return ForecastResponse(
        shop_id=shop.shop_id,
        shop_name=shop.name,
        horizon_days=req.horizon_days,
        weather_summary=f"{temp:.0f}°C, {'Rainy' if rainy else 'Sunny'}",
        predicted_revenue=round(total_revenue, 2),
        predicted_cogs=round(total_revenue - total_profit, 2),
        predicted_gross_profit=round(total_profit, 2),
        predicted_waste_cost=round(total_revenue * 0.025, 2),
        item_forecasts=item_forecasts,
        order_recommendations=order_recs,
        key_insights=[
            f"Weather impact ({temp:.0f}°C): demand shifted by {(weather_mult - 1) * 100:+.0f}%.",
            "Consider joining Downtown bulk pools to cut ingredient cost by 10-20%.",
        ],
    )


@app.post("/inventory/update", response_model=InventoryUpdateResponse)
def update_inventory(req: InventoryUpdateRequest):
    shop = SHOPS_DB.get(req.shop_id)
    if not shop:
        raise HTTPException(status_code=404, detail=f"Shop '{req.shop_id}' not found")

    for inv in shop.inventory:
        if inv.sku_id == req.sku_id:
            prev = inv.quantity_on_hand
            inv.quantity_on_hand = max(0.0, round(prev + req.delta_qty, 2))
            inv.updated_at = datetime.utcnow()
            return InventoryUpdateResponse(
                shop_id=req.shop_id,
                sku_id=req.sku_id,
                previous_qty=prev,
                new_qty=inv.quantity_on_hand,
                message=f"Updated {req.sku_id} from {prev} to {inv.quantity_on_hand} ({req.reason}).",
            )

    raise HTTPException(status_code=404, detail=f"SKU '{req.sku_id}' not in shop inventory")


@app.get("/bulk-pools/{shop_id}", response_model=List[BulkPoolOffer])
def get_bulk_pools_for_shop(shop_id: str):
    shop = SHOPS_DB.get(shop_id)
    if not shop:
        raise HTTPException(status_code=404, detail=f"Shop '{shop_id}' not found")
    return [p for p in POOLS_DB.values() if p.neighborhood == shop.neighborhood]


@app.post("/bulk-pools/{pool_id}/join", response_model=BulkPoolJoinResponse)
def join_bulk_pool(pool_id: str, req: BulkPoolJoinRequest):
    pool = POOLS_DB.get(pool_id)
    if not pool:
        raise HTTPException(status_code=404, detail=f"Pool '{pool_id}' not found")

    if not pool.shop_has_joined:
        pool.participating_shop_count += 1
        pool.shop_has_joined = True
    pool.total_pooled_qty = round(pool.total_pooled_qty + req.quantity, 2)
    pool.shop_requested_qty = round(pool.shop_requested_qty + req.quantity, 2)

    sku = SKU_MAP[pool.sku_id]
    new_price = sku.base_unit_price
    for tier in sorted(sku.discount_tiers, key=lambda t: t.min_quantity):
        if pool.total_pooled_qty >= tier.min_quantity:
            new_price = tier.unit_price
    pool.current_pooled_unit_price = new_price

    savings = round((pool.solo_unit_price - new_price) * pool.shop_requested_qty, 2)
    pool.estimated_shop_savings = savings

    return BulkPoolJoinResponse(
        pool_id=pool.pool_id,
        shop_id=req.shop_id,
        joined=True,
        new_participating_shop_count=pool.participating_shop_count,
        new_total_pooled_qty=pool.total_pooled_qty,
        new_unit_price=new_price,
        shop_savings=savings,
        message=f"Joined {pool.sku_name} pool! New price: ${new_price:.2f}/{pool.unit} (saving ${savings:.2f}).",
    )


@app.post("/demo/trigger-morning/{shop_id}", response_model=BriefingPayload)
def trigger_morning_brief(shop_id: str):
    forecast = predict_forecast(ForecastRequest(shop_id=shop_id, horizon_days=1))
    shop = SHOPS_DB[shop_id]
    high_risks = [r for r in forecast.order_recommendations if r.stockout_risk == RiskLevel.HIGH]
    alert_line = (
        f"ALERT: {high_risks[0].sku_name} low ({high_risks[0].current_stock}{high_risks[0].unit} left)."
        if high_risks
        else "Inventory levels look healthy for today."
    )
    msg = (
        f"Good morning, {shop.name}!\n"
        f"Weather: {forecast.weather_summary}\n"
        f"Forecast: ${forecast.predicted_revenue:.0f} revenue | ${forecast.predicted_gross_profit:.0f} profit\n"
        f"{alert_line}\n"
        f"Reply with any question or 'forecast week' for 7-day numbers."
    )
    return BriefingPayload(
        shop_id=shop_id,
        brief_type="morning",
        whatsapp_number=shop.whatsapp_number,
        message_text=msg,
        forecast=forecast,
    )


@app.post("/demo/trigger-night/{shop_id}", response_model=BriefingPayload)
def trigger_night_brief(shop_id: str):
    forecast = predict_forecast(ForecastRequest(shop_id=shop_id, horizon_days=1))
    pools = get_bulk_pools_for_shop(shop_id)
    shop = SHOPS_DB[shop_id]
    top_orders = [r for r in forecast.order_recommendations if r.recommended_order_qty > 0][:3]
    order_lines = "\n".join(
        f"- {r.sku_name}: {r.recommended_order_qty}{r.unit} (${r.estimated_solo_cost:.0f} solo)"
        for r in top_orders
    ) or "- No reorders needed tonight."
    pool_line = (
        f"\nBULK POOL DEAL: {pools[0].participating_shop_count} nearby shops pooling {pools[0].sku_name}. "
        f"Price drops ${pools[0].solo_unit_price:.2f} -> ${pools[0].current_pooled_unit_price:.2f}/{pools[0].unit}. "
        f"Reply 'JOIN {pools[0].pool_id}' to save!"
        if pools
        else ""
    )
    msg = (
        f"Evening Wrap-Up for {shop.name}\n"
        f"Recommended orders for tomorrow:\n{order_lines}"
        f"{pool_line}"
    )
    return BriefingPayload(
        shop_id=shop_id,
        brief_type="night",
        whatsapp_number=shop.whatsapp_number,
        message_text=msg,
        forecast=forecast,
        bulk_offers=pools,
    )
