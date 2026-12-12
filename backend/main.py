"""Production backend. Same routes/contracts as mock_api.py, backed by SQLite.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import asynccontextmanager
from typing import List

from dotenv import load_dotenv

load_dotenv()  # before backend modules read env vars

from fastapi import FastAPI, HTTPException, Request, Response  # noqa: E402

from backend import bulk_engine, db, scheduler, weather  # noqa: E402
from backend.forecaster import ML_IMPORT_ERROR, ML_LOADED, run_forecast  # noqa: E402
from shared.catalog import SKU_MAP, STANDARD_SKUS  # noqa: E402
from shared.contracts import (  # noqa: E402
    BriefingPayload,
    BulkPoolJoinRequest,
    BulkPoolJoinResponse,
    BulkPoolOffer,
    ForecastRequest,
    ForecastResponse,
    InventoryUpdateRequest,
    InventoryUpdateResponse,
    ShopProfile,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    if db.is_empty():
        db.seed_demo_data()
    scheduler.start()
    yield
    scheduler.stop()


app = FastAPI(title="Predictive Supply & Bulk-Order API", version="0.2.0", lifespan=lifespan)


def _shop(shop_id: str) -> ShopProfile:
    shop = db.get_shop(shop_id)
    if not shop:
        raise HTTPException(status_code=404, detail=f"Shop '{shop_id}' not found")
    return shop


@app.get("/health")
def health():
    try:
        db.is_empty()
        db_ok = "ok"
    except sqlite3.Error as exc:
        db_ok = f"error: {exc}"
    return {
        "status": "ok",
        "db": db_ok,
        "ml_loaded": ML_LOADED,
        "predictor": "ml.predictor.predict_shop" if ML_LOADED else f"fallback heuristic ({ML_IMPORT_ERROR})",
        "weather": weather.last_status,
        "scheduler": "running" if scheduler.scheduler.running else "stopped",
        "timezone": str(db.APP_TZ),
        "auto_send_briefs": scheduler.AUTO_SEND_BRIEFS,
        "brief_recipient_configured": bool(scheduler.BRIEF_TEST_RECIPIENT),
    }


@app.get("/catalog/skus")
def list_standard_skus():
    return STANDARD_SKUS


@app.get("/shops", response_model=List[ShopProfile])
def list_shops():
    return db.list_shops()


@app.post("/shops", response_model=ShopProfile, status_code=201)
def onboard_shop(shop: ShopProfile):
    used = {c.sku_id for item in shop.menu for c in item.recipe} | {inv.sku_id for inv in shop.inventory}
    bad_qty = [i.sku_id for i in shop.inventory if not math.isfinite(i.quantity_on_hand) or i.quantity_on_hand < 0]
    if bad_qty:
        raise HTTPException(status_code=422, detail=f"quantity_on_hand must be finite and >= 0 for {bad_qty}")
    unknown = sorted(used - SKU_MAP.keys())
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown sku_id(s) {unknown}; use /catalog/skus")
    try:
        db.insert_shop(shop)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail=f"Shop '{shop.shop_id}' already exists")
    return _shop(shop.shop_id)


@app.get("/shops/{shop_id}", response_model=ShopProfile)
def get_shop(shop_id: str):
    return _shop(shop_id)


@app.post("/forecasts/predict", response_model=ForecastResponse)
def predict_forecast(req: ForecastRequest):
    return run_forecast(_shop(req.shop_id), req.horizon_days, req.override_temp_c, req.override_is_rainy)


@app.post("/inventory/update", response_model=InventoryUpdateResponse)
def update_inventory(req: InventoryUpdateRequest):
    _shop(req.shop_id)
    if req.sku_id not in SKU_MAP:
        raise HTTPException(status_code=404, detail=f"Unknown sku_id '{req.sku_id}'; use /catalog/skus")
    try:
        prev, new = db.adjust_inventory(req.shop_id, req.sku_id, req.delta_qty)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return InventoryUpdateResponse(shop_id=req.shop_id, sku_id=req.sku_id, previous_qty=prev, new_qty=new,
                                   message=f"Updated {req.sku_id} from {prev:g} to {new:g} ({req.reason}).")


@app.get("/bulk-pools/{shop_id}", response_model=List[BulkPoolOffer])
def get_bulk_pools_for_shop(shop_id: str):
    return bulk_engine.offers_for_shop(_shop(shop_id))


@app.post("/bulk-pools/{pool_id}/join", response_model=BulkPoolJoinResponse)
def join_bulk_pool(pool_id: str, req: BulkPoolJoinRequest):
    try:
        return bulk_engine.join_pool(pool_id, req.shop_id, req.quantity)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _brief(build, shop_id: str, send_whatsapp: bool, response: Response) -> BriefingPayload:
    try:
        payload = build(shop_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    # A payload is not a delivery: this header says whether the bot accepted it (not whether Twilio delivered).
    # Callers may forward this payload to the bot themselves: never hand them a fictional sample number.
    if scheduler.BRIEF_TEST_RECIPIENT:
        payload.whatsapp_number = scheduler.BRIEF_TEST_RECIPIENT
    status = "not-requested"
    if send_whatsapp:
        status = "accepted-by-bot" if scheduler.dispatch(payload) else "not-sent"
    response.headers["X-Brief-Dispatch"] = status
    return payload


@app.post("/demo/trigger-morning/{shop_id}", response_model=BriefingPayload)
def trigger_morning_brief(shop_id: str, response: Response, send_whatsapp: bool = False):
    return _brief(scheduler.build_morning_brief, shop_id, send_whatsapp, response)


@app.post("/demo/trigger-night/{shop_id}", response_model=BriefingPayload)
def trigger_night_brief(shop_id: str, response: Response, send_whatsapp: bool = False):
    return _brief(scheduler.build_night_brief, shop_id, send_whatsapp, response)


@app.post("/demo/reset")
def reset_demo_data(request: Request, confirm: bool = False):
    """DESTRUCTIVE: wipe the DB back to the synthetic demo seed. Requires ?confirm=true.
    Normal restarts never reseed; they keep existing data. Local callers only."""
    host = request.client.host if request.client else ""
    # Proxies arrive from 127.0.0.1 too: also require a local Host header and no forwarding headers.
    forwarded = any(h == "forwarded" or h.startswith(("x-forwarded-", "cf-")) or h == "via" for h in request.headers)
    if host not in ("127.0.0.1", "::1") or forwarded or request.url.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise HTTPException(status_code=403, detail="Demo reset is only allowed from this machine")
    if not confirm:
        raise HTTPException(status_code=400, detail="This wipes all data. Call /demo/reset?confirm=true")
    db.seed_demo_data()
    return {"status": "reset", "data": "synthetic demo scenario", "shops": len(db.list_shops())}
