"""Morning (07:00) and Night (21:00) proactive briefings, Europe/Istanbul time.

Ownership: the backend decides WHEN and WHAT (this module); Person 3's bot only delivers,
via POST BOT_SEND_BRIEF_URL (`/whatsapp/send-brief`, BriefingPayload JSON). The bot must not
schedule its own briefs, so each brief is sent exactly once.

Env vars (all optional; nothing is ever sent by default):
  BRIEF_TEST_RECIPIENT  real WhatsApp number, e.g. whatsapp:+90XXXXXXXXXX. Without it, nothing is sent.
                        Every dispatched brief is redirected here; sample shops' numbers are fictional.
  AUTO_SEND_BRIEFS      "true" to let the 07:00/21:00 jobs dispatch. Default false.
  DEMO_SHOP_ID          shop whose briefs the scheduled jobs send (default shop_bean_01).
  BOT_SEND_BRIEF_URL    default http://localhost:8001/whatsapp/send-brief
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta

import httpx
from apscheduler.schedulers.background import BackgroundScheduler

from backend import bulk_engine, db
from backend.forecaster import run_forecast
from shared.catalog import SKU_MAP
from shared.contracts import BriefingPayload, RiskLevel

log = logging.getLogger(__name__)

BOT_SEND_BRIEF_URL = os.getenv("BOT_SEND_BRIEF_URL", "http://localhost:8001/whatsapp/send-brief")
BRIEF_TEST_RECIPIENT = os.getenv("BRIEF_TEST_RECIPIENT", "").strip()
AUTO_SEND_BRIEFS = os.getenv("AUTO_SEND_BRIEFS", "false").strip().lower() == "true"
DEMO_SHOP_ID = os.getenv("DEMO_SHOP_ID", "shop_bean_01")

scheduler = BackgroundScheduler(timezone=db.APP_TZ)


def _shop_or_raise(shop_id: str):
    shop = db.get_shop(shop_id)
    if not shop:
        raise LookupError(f"Shop '{shop_id}' not found")
    return shop


def build_morning_brief(shop_id: str) -> BriefingPayload:
    shop = _shop_or_raise(shop_id)
    fc = run_forecast(shop, horizon_days=1, start_offset=0)  # 07:00 brief is about today
    risks = [r for r in fc.order_recommendations if r.stockout_risk == RiskLevel.HIGH]
    alert = (f"⚠️ *{risks[0].sku_name}* running low ({risks[0].current_stock:g}{risks[0].unit} left)."
             if risks else "✅ Inventory looks healthy.")
    insight = f"\n💡 {fc.key_insights[0]}" if fc.key_insights else ""
    msg = (f"Good morning, {shop.name}! ☀️\n"
           f"Weather: {fc.weather_summary}\n"
           f"Today's forecast: *${fc.predicted_revenue:,.0f}* revenue | *${fc.predicted_gross_profit:,.0f}* profit\n"
           f"{alert}{insight}\n"
           f"Reply with any question, or 'forecast week' for 7-day numbers.")
    return BriefingPayload(shop_id=shop.shop_id, brief_type="morning", whatsapp_number=shop.whatsapp_number,
                           message_text=msg, forecast=fc)


def build_night_brief(shop_id: str, refresh_pools: bool = True) -> BriefingPayload:
    shop = _shop_or_raise(shop_id)
    if refresh_pools:
        bulk_engine.generate_or_refresh_pools()
    fc = run_forecast(shop, horizon_days=1)
    offers = bulk_engine.offers_for_shop(shop)

    orders = [r for r in fc.order_recommendations if r.recommended_order_qty > 0][:3]
    order_lines = "\n".join(
        f"• {r.sku_name}: *{r.recommended_order_qty:g}{r.unit}* ({r.recommended_packs} packs, ${r.estimated_solo_cost:,.0f} solo)"
        for r in orders) or "• No reorders needed tonight."
    active_offers = [o for o in offers if o.participating_shop_count > 0]
    best = max(active_offers or offers, key=lambda o: o.estimated_shop_savings, default=None)
    pool_line = ""
    if best and best.estimated_shop_savings > 0:
        p = bulk_engine.price_str
        if best.shop_has_joined:
            action = f"You're in at {p(best.current_pooled_unit_price)}/{best.unit}, saving *${best.estimated_shop_savings:,.2f}*."
        else:
            with_you = bulk_engine.tier_price(SKU_MAP[best.sku_id], best.total_pooled_qty + best.shop_requested_qty)[0]
            action = (f"Add your {best.shop_requested_qty:g}{best.unit} and it drops to {p(with_you)}/{best.unit}. "
                      f"Reply 'JOIN {best.pool_id}' to save *${best.estimated_shop_savings:,.2f}* "
                      f"(or name your own amount).")
        late = " It won't arrive in time for tomorrow." if best.delivery_date > db.today() + timedelta(days=1) else ""
        pool_line = (f"\n\n🤝 *Bulk deal:* {best.participating_shop_count} nearby shops pooling "
                     f"{best.total_pooled_qty:g}{best.unit} of {best.sku_name} at "
                     f"{p(best.current_pooled_unit_price)}/{best.unit} (solo {p(best.solo_unit_price)}). {action}\n"
                     f"📦 Pool delivery {best.delivery_date:%a %d %b}; join by {best.cutoff_time:%a %d %b %H:%M} "
                     f"Istanbul time.{late}")
    msg = f"🌙 Evening wrap-up for {shop.name}\nRestock needed for tomorrow (usual supplier):\n{order_lines}{pool_line}"
    return BriefingPayload(shop_id=shop.shop_id, brief_type="night", whatsapp_number=shop.whatsapp_number,
                           message_text=msg, forecast=fc, bulk_offers=offers)


def dispatch(payload: BriefingPayload) -> bool:
    if not BRIEF_TEST_RECIPIENT:
        log.info("BRIEF_TEST_RECIPIENT not set; %s brief for %s generated but not sent",
                 payload.brief_type, payload.shop_id)
        return False
    outbound = payload.model_copy(update={"whatsapp_number": BRIEF_TEST_RECIPIENT})
    try:
        httpx.post(BOT_SEND_BRIEF_URL, json=outbound.model_dump(mode="json"), timeout=10.0).raise_for_status()
        return True
    except Exception as exc:  # bot offline must not crash the scheduler or the API
        log.warning("Could not deliver %s brief for %s to %s: %s",
                    payload.brief_type, payload.shop_id, BOT_SEND_BRIEF_URL, exc)
        return False


# shortcut: scheduled jobs brief only DEMO_SHOP_ID (one real test phone); loop over db.list_shops()
# once shops have real, opted-in WhatsApp numbers.
def morning_job() -> None:
    try:
        if AUTO_SEND_BRIEFS:
            dispatch(build_morning_brief(DEMO_SHOP_ID))
    except Exception:
        log.exception("Morning brief failed for %s", DEMO_SHOP_ID)


def night_job() -> None:
    try:
        bulk_engine.generate_or_refresh_pools()  # pools refresh nightly even when sending is off
        if AUTO_SEND_BRIEFS:
            dispatch(build_night_brief(DEMO_SHOP_ID, refresh_pools=False))
    except Exception:
        log.exception("Night job failed for %s", DEMO_SHOP_ID)


def start() -> None:
    if scheduler.running:
        return
    scheduler.add_job(morning_job, "cron", hour=7, minute=0, id="morning", replace_existing=True)
    scheduler.add_job(night_job, "cron", hour=21, minute=0, id="night", replace_existing=True)
    scheduler.start()


def stop() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)
