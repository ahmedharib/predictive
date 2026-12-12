"""Acceptance self-check for the backend Definition of Done.

Run: .venv\\Scripts\\python -m backend.test_backend   (uses a temp DB, never touches backend/app.db)
"""

import inspect
import json
import os
import sqlite3
import tempfile

os.environ["BACKEND_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.pop("BRIEF_TEST_RECIPIENT", None)
os.environ.pop("AUTO_SEND_BRIEFS", None)

from fastapi.testclient import TestClient  # noqa: E402

from backend import bulk_engine, db, forecaster, scheduler, weather  # noqa: E402
from backend.main import app  # noqa: E402
from shared.contracts import BriefingPayload, BulkPoolOffer, ForecastResponse, ShopProfile  # noqa: E402

OAT = "ING-OAT-MILK"


def oat_offer(c, shop_id="shop_bean_01"):
    return next(o for o in c.get(f"/bulk-pools/{shop_id}").json() if o["sku_id"] == OAT)


def join(c, pool_id, shop_id, quantity):
    return c.post(f"/bulk-pools/{pool_id}/join", json={"shop_id": shop_id, "quantity": quantity})


def test_startup_seed_and_contracts(c):
    h = c.get("/health").json()
    assert h["scheduler"] == "running" and h["db"] == "ok" and h["timezone"] == "Europe/Istanbul", h
    assert h["auto_send_briefs"] is False and h["brief_recipient_configured"] is False, h
    assert h["ml_loaded"] is forecaster.ML_LOADED and h["predictor"].startswith("fallback") is (not forecaster.ML_LOADED), h
    assert len(c.get("/catalog/skus").json()) == 10
    shops = c.get("/shops").json()
    assert len(shops) == 5 and all(ShopProfile.model_validate(s) for s in shops)
    assert c.post("/demo/reset").status_code == 400  # needs explicit confirm
    tunnel = c.post("/demo/reset?confirm=true", headers={"x-forwarded-for": "203.0.113.7"})
    assert tunnel.status_code == 403, tunnel.text
    assert TestClient(app, client=("203.0.113.7", 1)).post("/demo/reset?confirm=true").status_code == 403
    for headers in ({"forwarded": "for=203.0.113.7"}, {"host": "abc.ngrok.app"}):
        assert c.post("/demo/reset?confirm=true", headers=headers).status_code == 403, headers
    assert c.post("/demo/reset?confirm=true").json()["shops"] == 5


def test_oat_milk_demo_scenario(c):
    offer = oat_offer(c)
    BulkPoolOffer.model_validate(offer)
    assert (offer["participating_shop_count"], offer["total_pooled_qty"], offer["current_pooled_unit_price"]) == (2, 132.0, 3.78)
    assert (offer["next_tier_min_qty"], offer["next_tier_unit_price"]) == (150.0, 3.36)
    assert offer["shop_has_joined"] is False
    body = c.get("/bulk-pools/shop_bean_01").text
    assert "shop_bean_02" not in body and "shop_bean_03" not in body  # privacy: no neighbour identities

    r = join(c, offer["pool_id"], "shop_bean_01", 36).json()
    assert (r["new_participating_shop_count"], r["new_total_pooled_qty"], r["new_unit_price"], r["shop_savings"]) == (3, 168.0, 3.36, 30.24), r
    assert "$141.12" in r["message"], r["message"]  # aggregate pool savings (4.20-3.36)*168

    offer = oat_offer(c)
    assert offer["shop_has_joined"] and offer["shop_requested_qty"] == 36.0 and offer["estimated_shop_savings"] == 30.24
    assert (offer["next_tier_min_qty"], offer["next_tier_unit_price"]) == (300.0, 3.05)


def test_repeat_and_invalid_joins(c):
    pool_id = oat_offer(c)["pool_id"]
    r = join(c, pool_id, "shop_bean_01", 10).json()  # repeat join = updated total commitment, not added
    assert (r["new_participating_shop_count"], r["new_total_pooled_qty"], r["new_unit_price"]) == (3, 142.0, 3.78), r
    r = join(c, pool_id, "shop_bean_01", 36).json()
    assert r["new_total_pooled_qty"] == 168.0
    # Highest tier when crossing several thresholds at once
    r = join(c, pool_id, "shop_bean_01", 200).json()
    assert (r["new_total_pooled_qty"], r["new_unit_price"]) == (332.0, 3.05), r
    join(c, pool_id, "shop_bean_01", 36)

    assert join(c, "nope", "shop_bean_01", 1).status_code == 404
    assert join(c, pool_id, "ghost", 1).status_code == 404
    assert join(c, pool_id, "shop_bean_01", 0).status_code == 422
    assert join(c, pool_id, "shop_bean_01", -5).status_code == 422
    assert c.post(f"/bulk-pools/{pool_id}/join", content='{"shop_id":"shop_bean_01","quantity":Infinity}',
                  headers={"content-type": "application/json"}).status_code in (400, 422)
    assert join(c, pool_id, "shop_bean_01", 1e-9).status_code == 400  # rounds to zero
    assert join(c, pool_id, "shop_bean_01", 1e30).status_code == 400
    assert join(c, pool_id, "shop_burger_01", 5).status_code == 400  # oat milk not on a burger menu
    assert bulk_engine.price_str(0.095) == "$0.095" and bulk_engine.price_str(3.36) == "$3.36"
    try:
        bulk_engine.join_pool(pool_id, "shop_bean_01", float("nan"))
        raise AssertionError("NaN accepted")
    except ValueError:
        pass

    # Other neighbourhood can't join
    shop = c.get("/shops/shop_bean_01").json()
    uptown = {**shop, "shop_id": "shop_uptown", "neighborhood": "Uptown"}
    assert c.post("/shops", json=uptown).status_code == 201
    assert join(c, pool_id, "shop_uptown", 5).status_code == 400
    assert c.get("/bulk-pools/shop_uptown").json() == []

    # Expired pool: rejected and hidden from offers, commitments untouched
    with sqlite3.connect(db.DB_PATH) as conn:
        conn.execute("UPDATE bulk_pools SET cutoff_time = '2000-01-01T00:00:00' WHERE pool_id = ?", (pool_id,))
    r = join(c, pool_id, "shop_bean_01", 5)
    assert r.status_code == 400 and "closed" in r.json()["detail"], r.text
    assert all(o["pool_id"] != pool_id for o in c.get("/bulk-pools/shop_bean_01").json())
    with sqlite3.connect(db.DB_PATH) as conn:
        status, total = conn.execute("SELECT status, total_pooled_qty FROM bulk_pools WHERE pool_id = ?", (pool_id,)).fetchone()
    assert (status, total) == ("locked", 168.0)
    c.post("/demo/reset?confirm=true")


def test_refresh_preserves_commitments(c):
    pool_id = oat_offer(c)["pool_id"]
    join(c, pool_id, "shop_bean_01", 36)
    created = bulk_engine.generate_or_refresh_pools()
    assert pool_id in created, created  # 3 coffee shops need oat milk this week
    offer = oat_offer(c)
    assert (offer["participating_shop_count"], offer["total_pooled_qty"], offer["current_pooled_unit_price"]) == (3, 168.0, 3.36)


def test_inventory(c):
    def oat_rec():
        fc = c.post("/forecasts/predict", json={"shop_id": "shop_bean_01", "horizon_days": 7}).json()
        return next(r for r in fc["order_recommendations"] if r["sku_id"] == OAT)

    before = oat_rec()
    r = c.post("/inventory/update", json={"shop_id": "shop_bean_01", "sku_id": OAT, "delta_qty": 24, "reason": "delivery"}).json()
    assert (r["previous_qty"], r["new_qty"]) == (18.0, 42.0), r
    after = oat_rec()
    assert after["current_stock"] == 42.0 and after["recommended_order_qty"] < before["recommended_order_qty"]
    r = c.post("/inventory/update", json={"shop_id": "shop_bean_01", "sku_id": OAT, "delta_qty": -2, "reason": "spoilage"}).json()
    assert r["new_qty"] == 40.0
    bad = c.post("/inventory/update", json={"shop_id": "shop_bean_01", "sku_id": OAT, "delta_qty": -41})
    assert bad.status_code == 400  # would go negative
    assert c.post("/inventory/update", json={"shop_id": "shop_bean_01", "sku_id": OAT, "delta_qty": -40.0001}).status_code == 400
    big = {"shop_id": "shop_bean_02", "sku_id": OAT, "delta_qty": 1e308}  # overflow -> inf must be refused
    assert c.post("/inventory/update", json=big).status_code == 200
    assert c.post("/inventory/update", json=big).status_code == 400
    assert c.post("/inventory/update", json={"shop_id": "shop_bean_01", "sku_id": "OAT", "delta_qty": 1}).status_code == 404
    assert c.post("/inventory/update", json={"shop_id": "ghost", "sku_id": OAT, "delta_qty": 1}).status_code == 404
    assert c.post("/inventory/update", content='{"shop_id":"shop_bean_01","sku_id":"ING-OAT-MILK","delta_qty":NaN}',
                  headers={"content-type": "application/json"}).status_code in (400, 422)
    # New SKU delivered to a shop that never stocked it
    r = c.post("/inventory/update", json={"shop_id": "shop_burger_01", "sku_id": OAT, "delta_qty": 12, "reason": "audit"}).json()
    assert (r["previous_qty"], r["new_qty"]) == (0.0, 12.0)


def test_onboarding(c):
    shop = c.get("/shops/shop_bean_01").json()
    assert c.post("/shops", json=shop).status_code == 409
    bad = {**shop, "shop_id": "shop_new", "inventory": [{"sku_id": "MY-MILK", "quantity_on_hand": 1}]}
    assert c.post("/shops", json=bad).status_code == 422
    for stock in ("-1", "1e309"):  # raw JSON text: 1e309 parses to inf
        neg = json.dumps({**shop, "shop_id": "shop_neg", "inventory": [{"sku_id": OAT, "quantity_on_hand": 0}]})
        neg = neg.replace('"quantity_on_hand": 0', f'"quantity_on_hand": {stock}')
        assert c.post("/shops", content=neg, headers={"content-type": "application/json"}).status_code == 422, stock
    r = c.post("/shops", json={**shop, "shop_id": "shop_new", "name": "New Cafe"})
    assert r.status_code == 201 and r.json()["name"] == "New Cafe"
    assert c.get("/shops/shop_new").json()["inventory"]
    assert c.get("/shops/ghost").status_code == 404


def test_forecasts(c):
    for h in (1, 7):
        fc = ForecastResponse.model_validate(c.post("/forecasts/predict", json={"shop_id": "shop_bean_01", "horizon_days": h}).json())
        assert fc.horizon_days == h and fc.order_recommendations
        assert (forecaster.FALLBACK_NOTE in fc.key_insights) is (not forecaster.ML_LOADED)
    hot = c.post("/forecasts/predict", json={"shop_id": "shop_bean_01", "horizon_days": 1, "override_temp_c": 32, "override_is_rainy": False}).json()
    rain = c.post("/forecasts/predict", json={"shop_id": "shop_bean_01", "horizon_days": 1, "override_is_rainy": True}).json()
    if not forecaster.ML_LOADED:  # heuristic is known to be weather-monotonic; the real model may differ
        assert hot["predicted_revenue"] > rain["predicted_revenue"], (hot["predicted_revenue"], rain["predicted_revenue"])
    assert c.post("/forecasts/predict", json={"shop_id": "shop_bean_01", "horizon_days": 15}).status_code == 422
    assert c.post("/forecasts/predict", json={"shop_id": "ghost"}).status_code == 404
    params = list(inspect.signature(forecaster.predict_shop).parameters)
    assert params == ["shop", "horizon_days", "weather_forecast"], params  # Person 1's exact interface


def test_briefings_and_dispatch(c, monkeypatch_post):
    m = BriefingPayload.model_validate(c.post("/demo/trigger-morning/shop_bean_01").json())
    assert m.brief_type == "morning" and m.forecast and "Morning Roast Cafe" in m.message_text
    n = BriefingPayload.model_validate(c.post("/demo/trigger-night/shop_bean_01?send_whatsapp=true").json())
    assert n.brief_type == "night" and n.bulk_offers and "Bulk deal" in n.message_text, n.message_text
    assert "You're in at $3.36/L, saving *$30.24*" in n.message_text, n.message_text
    assert c.post("/demo/trigger-morning/ghost").status_code == 404
    assert monkeypatch_post == []  # no recipient configured -> nothing sent, even with send_whatsapp=true
    r = c.post("/demo/trigger-night/shop_bean_01?send_whatsapp=true")
    assert r.headers["X-Brief-Dispatch"] == "not-sent" and "Pool delivery" in r.json()["message_text"]
    assert c.post("/demo/trigger-morning/shop_bean_01").headers["X-Brief-Dispatch"] == "not-requested"

    scheduler.BRIEF_TEST_RECIPIENT = "whatsapp:+900000000000"
    try:
        assert scheduler.dispatch(m)
        assert monkeypatch_post[-1]["whatsapp_number"] == "whatsapp:+900000000000"
        shown = c.post("/demo/trigger-morning/shop_bean_01").json()
        assert shown["whatsapp_number"] == "whatsapp:+900000000000", shown["whatsapp_number"]
    finally:
        scheduler.BRIEF_TEST_RECIPIENT = ""
    scheduler.morning_job()  # AUTO_SEND_BRIEFS off -> no send
    assert len(monkeypatch_post) == 1
    jobs = {j.id: str(j.trigger) for j in scheduler.scheduler.get_jobs()}
    assert "hour='7'" in jobs["morning"] and "hour='21'" in jobs["night"], jobs


def test_morning_is_today(c):
    seen = []
    real = forecaster.predict_shop
    forecaster.predict_shop = lambda shop, horizon_days=1, weather_forecast=None: (
        seen.append(weather_forecast[0]["date"]), real(shop, horizon_days, weather_forecast))[1]
    try:
        c.post("/demo/trigger-morning/shop_bean_01")
        c.post("/forecasts/predict", json={"shop_id": "shop_bean_01"})
    finally:
        forecaster.predict_shop = real
    assert seen[0] == db.today().isoformat() and seen[1] > seen[0], seen


def test_weather():
    weather._cache.clear()
    live = weather.get_weather(41.01, 28.98, 3)
    today_first = weather.get_weather(40.71, -74.0, 1, start_offset=0)  # NY coords, app-calendar dates
    assert today_first[0]["date"] == db.today().isoformat(), today_first
    assert len(live) == 3 and live[0]["date"] > db.today().isoformat(), live
    print("  live weather source:", weather.last_status)

    real_get = weather.httpx.get
    weather.httpx.get = lambda *a, **k: (_ for _ in ()).throw(weather.httpx.ConnectError("offline"))
    try:
        weather._cache.clear()
        off = weather.get_weather(41.01, 28.98, 2)
        assert len(off) == 2 and weather.last_status["source"] == "fallback" and off[0]["temp_c"] == weather.DEFAULT_TEMP_C
        real_today = weather.today
        weather.today = lambda: real_today() + weather.timedelta(days=1)  # cross midnight with a warm cache
        try:
            assert weather.get_weather(41.01, 28.98, 2)[0]["date"] > off[0]["date"]
        finally:
            weather.today = real_today
    finally:
        weather.httpx.get = real_get
        weather._cache.clear()


def main() -> None:
    sent = []
    real_post = scheduler.httpx.post

    class _Ok:
        def raise_for_status(self):
            pass

    scheduler.httpx.post = lambda url, json, timeout: (sent.append(json), _Ok())[1]
    try:
        with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as c:
            for test in (test_startup_seed_and_contracts, test_oat_milk_demo_scenario, test_repeat_and_invalid_joins,
                         test_refresh_preserves_commitments, test_inventory, test_onboarding, test_forecasts):
                test(c)
                print("PASS", test.__name__)
            test_briefings_and_dispatch(c, sent)
            print("PASS test_briefings_and_dispatch")

        # Restart recovery: new app lifecycle on the same DB keeps commitments, inventory and new shops.
        with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as c:
            assert oat_offer(c)["total_pooled_qty"] == 168.0
            assert c.get("/shops/shop_new").status_code == 200
            inv = {i["sku_id"]: i["quantity_on_hand"] for i in c.get("/shops/shop_bean_01").json()["inventory"]}
            assert inv[OAT] == 40.0, inv
            print("PASS test_restart_recovery")
            c.post("/demo/reset?confirm=true")
            text = c.post("/demo/trigger-night/shop_bean_01").json()["message_text"]
            if not forecaster.ML_LOADED:  # seeded 132 L at $3.78; bean_01's suggested 84 L crosses 150 L
                assert "at $3.78/L" in text and "drops to $3.36/L" in text, text
            assert "won't arrive in time" in text
            real_today = db.today
            db.today = lambda: real_today() + scheduler.timedelta(days=1)  # after midnight: delivery is "tomorrow"
            try:
                assert "won't arrive" not in scheduler.build_night_brief("shop_bean_01", refresh_pools=False).message_text
            finally:
                db.today = real_today
            print("PASS test_night_brief_unjoined")
            test_morning_is_today(c)
            print("PASS test_morning_is_today")
    finally:
        scheduler.httpx.post = real_post

    test_weather()
    print("PASS test_weather")
    print("ALL BACKEND ACCEPTANCE CHECKS PASSED")


if __name__ == "__main__":
    main()
