"""Person 3 Step 1: WhatsApp Webhook / Local Baileys Bridge & Outbound Briefing Receiver.

Run on port 8001:
    uvicorn bot.whatsapp_app:app --reload --port 8001

Supports two transports via `WHATSAPP_PROVIDER` in `.env`:
- `baileys` (default): Talks to the local Node.js WhatsApp Web QR bridge on :3001.
- `meta`: Talks to Meta WhatsApp Cloud API (`GET/POST /whatsapp/webhook`).

In Step 2, we wire `bot/agent.py` into `_generate_reply()`.
"""

from __future__ import annotations

import logging
import os
import re
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from bot.agent import handle_message
from shared.contracts import BriefingPayload

load_dotenv(override=True)

logger = logging.getLogger(__name__)

_PLACEHOLDER_PREFIX = "your_meta_"
_SEEN_MESSAGE_IDS: Deque[str] = deque(maxlen=500)
_MESSAGE_STATUSES: Dict[str, Dict[str, Any]] = {}
_STATUS_ORDER: Deque[str] = deque(maxlen=100)
_SHOP_LAST_JID: Dict[str, str] = {}

app = FastAPI(title="WhatsApp Merchant Assistant", version="0.3.0")


class BridgeIncomingPayload(BaseModel):
    sender_jid: str
    from_phone: str
    body: str
    message_id: str = ""


def _provider() -> str:
    return os.getenv("WHATSAPP_PROVIDER", "baileys").strip().lower()


def _bridge_url() -> str:
    return os.getenv("WA_BRIDGE_URL", "http://127.0.0.1:3001").rstrip("/")


def _api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def _demo_shop_id() -> str:
    return os.getenv("DEMO_SHOP_ID", "shop_bean_01")


def _verify_token() -> str:
    return os.getenv("WHATSAPP_VERIFY_TOKEN", "predictive_hackathon_verify_123")


def _graph_version() -> str:
    return os.getenv("WHATSAPP_GRAPH_VERSION", "v22.0")


def _is_meta_configured() -> bool:
    token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    if (
        not token
        or not phone_id
        or token.startswith(_PLACEHOLDER_PREFIX)
        or phone_id.startswith(_PLACEHOLDER_PREFIX)
    ):
        load_dotenv(override=True)
        token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
        phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    return (
        bool(token)
        and bool(phone_id)
        and not token.startswith(_PLACEHOLDER_PREFIX)
        and not phone_id.startswith(_PLACEHOLDER_PREFIX)
    )


def _normalize_phone(phone: str) -> str:
    """Strip any JID suffix or 'whatsapp:' prefix and return digits only."""
    cleaned = phone.replace("whatsapp:", "").split("@")[0].strip()
    return re.sub(r"\D", "", cleaned)


def _resolve_shop_id(sender_phone: str) -> str:
    """Match an incoming sender phone number to a registered shop, falling back to DEMO_SHOP_ID."""
    sender_digits = _normalize_phone(sender_phone)
    try:
        resp = httpx.get(f"{_api_base_url()}/shops", timeout=3.0)
        if resp.status_code == 200:
            for shop in resp.json():
                if _normalize_phone(shop.get("whatsapp_number", "")) == sender_digits and sender_digits:
                    return shop["shop_id"]
    except httpx.HTTPError:
        pass
    return _demo_shop_id()


def _generate_reply(shop_id: str, incoming_text: str) -> str:
    """Generate reply for an incoming merchant message using the LLM tool-calling agent."""
    try:
        return handle_message(shop_id, incoming_text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agent error for shop %s", shop_id)
        return f"Sorry, I hit an error handling that request ({exc})."


def _record_status(
    msg_id: str,
    to_digits: str,
    status: str,
    body_preview: Optional[str] = None,
    errors: Any = None,
) -> None:
    if msg_id not in _MESSAGE_STATUSES:
        if len(_STATUS_ORDER) == _STATUS_ORDER.maxlen:
            oldest = _STATUS_ORDER.popleft()
            _MESSAGE_STATUSES.pop(oldest, None)
        _STATUS_ORDER.append(msg_id)
        _MESSAGE_STATUSES[msg_id] = {
            "message_id": msg_id,
            "to": to_digits,
            "body_preview": body_preview,
        }
    entry = _MESSAGE_STATUSES[msg_id]
    entry["status"] = status
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
    if errors is not None:
        entry["errors"] = errors


def _send_via_baileys(to_number: str, body: str, fallback_jid: str = "") -> Dict[str, Any]:
    target = to_number if "@" in to_number else _normalize_phone(to_number)
    if not target:
        raise HTTPException(status_code=400, detail="Invalid recipient phone number")

    try:
        resp = httpx.post(
            f"{_bridge_url()}/send",
            json={"to": target, "body": body, "fallback_jid": fallback_jid},
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Baileys WhatsApp bridge unreachable at {_bridge_url()}: {exc}",
        ) from exc

    if resp.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Baileys bridge error ({resp.status_code}): {resp.text}",
        )

    data = resp.json()
    msg_id = data.get("message_id")
    if msg_id:
        _record_status(
            msg_id=msg_id,
            to_digits=_normalize_phone(target),
            status="sent",
            body_preview=body[:80],
        )
    return {
        "status": "sent",
        "provider": "baileys_bridge",
        "to": data.get("to", target),
        "message_id": msg_id,
    }


def _send_via_meta(to_number: str, body: str) -> Dict[str, Any]:
    if not _is_meta_configured():
        raise HTTPException(
            status_code=500,
            detail="Missing WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID in .env",
        )

    token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    to_digits = _normalize_phone(to_number)
    if not to_digits:
        raise HTTPException(status_code=400, detail="Invalid recipient phone number")

    url = f"https://graph.facebook.com/{_graph_version()}/{phone_id}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to_digits,
        "type": "text",
        "text": {"preview_url": False, "body": body},
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    resp = httpx.post(url, json=payload, headers=headers, timeout=10.0)
    if resp.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Meta WhatsApp API error ({resp.status_code}): {resp.text}",
        )

    data = resp.json()
    msg_id = (data.get("messages") or [{}])[0].get("id")
    if msg_id:
        _record_status(
            msg_id=msg_id,
            to_digits=to_digits,
            status="accepted_by_meta",
            body_preview=body[:80],
        )

    return {
        "status": "sent",
        "provider": "meta_whatsapp_cloud",
        "to": to_digits,
        "message_id": msg_id,
        "meta_response": data,
    }


def _send_whatsapp_text(to_number: str, body: str, fallback_jid: str = "") -> Dict[str, Any]:
    if _provider() == "meta":
        return _send_via_meta(to_number, body)
    return _send_via_baileys(to_number, body, fallback_jid=fallback_jid)


@app.get("/health")
def health() -> Dict[str, Any]:
    provider = _provider()
    if provider == "meta":
        return {
            "status": "ok",
            "provider": "meta_whatsapp_cloud",
            "api_base_url": _api_base_url(),
            "configured": _is_meta_configured(),
        }

    bridge_connected = False
    bot_jid = ""
    try:
        r = httpx.get(f"{_bridge_url()}/health", timeout=2.0)
        if r.status_code == 200:
            info = r.json()
            bridge_connected = bool(info.get("connected"))
            bot_jid = info.get("bot_jid", "")
    except httpx.HTTPError:
        pass

    return {
        "status": "ok",
        "provider": "baileys_bridge",
        "api_base_url": _api_base_url(),
        "bridge_url": _bridge_url(),
        "bridge_connected": bridge_connected,
        "bot_jid": bot_jid,
        "configured": bridge_connected,
    }


@app.get("/whatsapp/status")
def get_message_statuses() -> List[Dict[str, Any]]:
    """Return recent outbound WhatsApp messages and their delivery status."""
    return [_MESSAGE_STATUSES[mid] for mid in reversed(_STATUS_ORDER) if mid in _MESSAGE_STATUSES]


@app.get("/whatsapp/status/{message_id}")
def get_message_status(message_id: str) -> Dict[str, Any]:
    """Check delivery status for a single outbound message."""
    if message_id not in _MESSAGE_STATUSES:
        raise HTTPException(status_code=404, detail=f"Message '{message_id}' not tracked")
    return _MESSAGE_STATUSES[message_id]


@app.post("/whatsapp/bridge-incoming")
def bridge_incoming(payload: BridgeIncomingPayload) -> Dict[str, str]:
    """Receive an incoming WhatsApp text message from the local Baileys QR bridge."""
    msg_id = payload.message_id
    if msg_id:
        if msg_id in _SEEN_MESSAGE_IDS:
            return {"reply": "", "shop_id": ""}
        _SEEN_MESSAGE_IDS.append(msg_id)

    shop_id = _resolve_shop_id(payload.from_phone)
    if payload.sender_jid:
        _SHOP_LAST_JID[shop_id] = payload.sender_jid
    reply = _generate_reply(shop_id, payload.body.strip())
    return {"reply": reply, "shop_id": shop_id}


@app.get("/whatsapp/webhook")
def verify_webhook(
    hub_mode: Optional[str] = Query(default=None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(default=None, alias="hub.verify_token"),
    hub_challenge: Optional[str] = Query(default=None, alias="hub.challenge"),
):
    """Meta Cloud API webhook verification handshake."""
    if hub_mode == "subscribe" and hub_verify_token == _verify_token() and hub_challenge is not None:
        return PlainTextResponse(content=hub_challenge, status_code=200)
    raise HTTPException(status_code=403, detail="Webhook verification failed")


@app.post("/whatsapp/webhook")
async def whatsapp_webhook(request: Request) -> Dict[str, Any]:
    """Receive Meta WhatsApp Cloud API incoming message/status events."""
    payload = await request.json()
    processed = 0
    errors: List[str] = []

    messages: List[Dict[str, Any]] = []
    statuses: List[Dict[str, Any]] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            messages.extend(value.get("messages", []))
            statuses.extend(value.get("statuses", []))

    for st in statuses:
        st_id = st.get("id")
        st_status = st.get("status", "unknown")
        st_to = st.get("recipient_id", "")
        st_errors = st.get("errors")
        if st_id:
            _record_status(msg_id=st_id, to_digits=st_to, status=st_status, errors=st_errors)
        print(f"[WA STATUS] id={st_id} to={st_to} status={st_status} errors={st_errors}")

    if not messages:
        return {"status": "ignored"}

    for msg in messages:
        msg_id = msg.get("id")
        if msg_id:
            if msg_id in _SEEN_MESSAGE_IDS:
                continue
            _SEEN_MESSAGE_IDS.append(msg_id)

        sender = msg.get("from", "")
        if not sender:
            continue

        msg_type = msg.get("type", "")
        print(f"[WA IN] from={sender} type={msg_type} text={msg.get('text', {}).get('body', '')!r}")
        if msg_type == "text":
            incoming_text = msg.get("text", {}).get("body", "").strip()
            shop_id = _resolve_shop_id(sender)
            reply = _generate_reply(shop_id, incoming_text)
        else:
            reply = "Please send a text message for now."

        try:
            res = _send_via_meta(sender, reply)
            print(f"[WA OUT] to={sender} res={res}")
            processed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[WA ERR] to={sender} err={exc}")
            logger.exception("Failed sending Meta WhatsApp reply to %s", sender)
            errors.append(str(exc))

    return {"status": "ok", "processed": processed, "errors": errors}


@app.post("/whatsapp/send-brief")
def send_brief(payload: BriefingPayload) -> Dict[str, Any]:
    """Send a proactive Morning or Night briefing via the configured WhatsApp transport."""
    fallback_jid = _SHOP_LAST_JID.get(payload.shop_id, "")
    return _send_whatsapp_text(payload.whatsapp_number, payload.message_text, fallback_jid=fallback_jid)
