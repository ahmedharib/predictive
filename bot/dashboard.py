"""Person 3 Step 4: Thin Live Bulk-Pool & Demo Trigger Dashboard.

Run alongside `:8000` (backend) and `:8001` (WhatsApp bot):
    streamlit run bot/dashboard.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import httpx
import streamlit as st
from dotenv import load_dotenv

from bot.templates import format_morning_brief, format_night_brief
from shared.contracts import BriefingPayload, BulkPoolOffer, ForecastResponse

load_dotenv(override=True)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
BOT_BASE_URL = os.getenv("BOT_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
DEFAULT_SHOP_ID = os.getenv("DEMO_SHOP_ID", "shop_bean_01")
DEFAULT_PHONE = os.getenv("DEMO_MERCHANT_WHATSAPP", "")

st.set_page_config(page_title="StockTogether — Live Bulk Pool Monitor", layout="wide")
st.title("StockTogether — Behind-the-Scenes Bulk Pool Monitor")
st.caption("Privacy-preserving neighborhood pooling + live WhatsApp triggers")


def _api_get(path: str) -> Any:
    resp = httpx.get(f"{API_BASE_URL}{path}", timeout=5.0)
    resp.raise_for_status()
    return resp.json()


def _trigger_and_send(shop_id: str, brief_type: str, target_phone: str) -> Dict[str, Any]:
    endpoint = f"/demo/trigger-{brief_type}/{shop_id}"
    resp = httpx.post(f"{API_BASE_URL}{endpoint}", timeout=10.0)
    resp.raise_for_status()
    payload = BriefingPayload.model_validate(resp.json())

    # Prefer the backend's rich scheduled text (includes Istanbul cutoff/delivery dates);
    # fall back to local templates only if empty.
    if not payload.message_text.strip() and payload.forecast is not None:
        if brief_type == "morning":
            payload.message_text = format_morning_brief(
                ForecastResponse.model_validate(payload.forecast)
            )
        else:
            offers = [BulkPoolOffer.model_validate(b) for b in payload.bulk_offers]
            payload.message_text = format_night_brief(
                ForecastResponse.model_validate(payload.forecast), offers
            )

    if target_phone.strip():
        payload.whatsapp_number = target_phone.strip()

    send_resp = httpx.post(
        f"{BOT_BASE_URL}/whatsapp/send-brief",
        json=payload.model_dump(mode="json"),
        timeout=35.0,
    )
    send_resp.raise_for_status()
    return {"brief": payload.message_text, "delivery": send_resp.json()}


try:
    shops: List[Dict[str, Any]] = _api_get("/shops")
except Exception as exc:  # noqa: BLE001
    st.error(f"Backend unreachable at {API_BASE_URL}: {exc}")
    st.stop()

shop_ids = [s["shop_id"] for s in shops]
default_idx = shop_ids.index(DEFAULT_SHOP_ID) if DEFAULT_SHOP_ID in shop_ids else 0

with st.sidebar:
    st.header("Demo Controls")
    active_shop_id = st.selectbox("Active Merchant Shop", shop_ids, index=default_idx)
    target_phone = st.text_input("Target WhatsApp Number", value=DEFAULT_PHONE)
    auto_refresh = st.checkbox("Auto-refresh every 5s", value=False)
    if st.button("Refresh Now"):
        st.rerun()

    st.divider()
    st.subheader("Send Proactive Briefings")
    if st.button("Trigger Morning Brief", use_container_width=True):
        try:
            out = _trigger_and_send(active_shop_id, "morning", target_phone)
            st.success("Morning Brief sent to WhatsApp!")
            st.code(out["brief"])
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed sending Morning Brief: {exc}")

    if st.button("Trigger Night Brief", use_container_width=True, type="primary"):
        try:
            out = _trigger_and_send(active_shop_id, "night", target_phone)
            st.success("Night Brief + Bulk Pool sent to WhatsApp!")
            st.code(out["brief"])
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed sending Night Brief: {exc}")

    st.divider()
    if st.button("Reset Demo Data", use_container_width=True):
        try:
            r = httpx.post(f"{API_BASE_URL}/demo/reset?confirm=true", timeout=10.0)
            r.raise_for_status()
            st.success("Demo database reset cleanly!")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Reset failed: {exc}")

col1, col2 = st.columns([1.2, 1.0])

with col1:
    st.subheader("Live Neighborhood Bulk-Buy Pools")
    try:
        pools = [BulkPoolOffer.model_validate(p) for p in _api_get(f"/bulk-pools/{active_shop_id}")]
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed loading bulk pools: {exc}")
        pools = []

    if not pools:
        st.info("No open bulk pools for this neighborhood yet.")
    for pool in pools:
        with st.container(border=True):
            st.markdown(f"### {pool.sku_name} (`{pool.pool_id}`)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Participating Shops", f"{pool.participating_shop_count} nearby")
            c2.metric(
                "Pooled Price",
                f"${pool.current_pooled_unit_price:.2f}/{pool.unit}",
                delta=f"-${pool.solo_unit_price - pool.current_pooled_unit_price:.2f} vs solo",
            )
            c3.metric("Your Est. Savings", f"${pool.estimated_shop_savings:,.2f}")

            target_qty = pool.next_tier_min_qty or max(pool.total_pooled_qty, 1.0)
            progress = min(1.0, pool.total_pooled_qty / target_qty)
            st.progress(progress)
            if pool.next_tier_min_qty and pool.next_tier_unit_price:
                remaining = max(0.0, pool.next_tier_min_qty - pool.total_pooled_qty)
                if remaining > 0:
                    st.caption(
                        f"{pool.total_pooled_qty:.0f}{pool.unit} / {pool.next_tier_min_qty:.0f}{pool.unit} "
                        f"— {remaining:.0f}{pool.unit} more unlocks ${pool.next_tier_unit_price:.2f}/{pool.unit}"
                    )
                else:
                    st.success(f"Next tier unlocked (${pool.next_tier_unit_price:.2f}/{pool.unit})!")

with col2:
    st.subheader("Neighborhood Shops (Aggregate Privacy Mode)")
    for s in shops:
        with st.container(border=True):
            st.markdown(f"**{s['name']}** — `{s['business_type']}` ({s['neighborhood']})")
            inv_summary = ", ".join(
                f"{item['sku_id'].replace('ING-', '')}: {item['quantity_on_hand']}"
                for item in s.get("inventory", [])[:4]
            )
            st.caption(f"Stock snapshot: {inv_summary}")

if auto_refresh:
    time.sleep(5)
    st.rerun()
