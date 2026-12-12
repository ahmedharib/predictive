"""Person 3 Step 2: OpenAI Tool-Calling Agent for WhatsApp Merchant Q&A.

Translates natural merchant messages into calls against the Backend API
(`API_BASE_URL` — `mock_api.py` in Phase 1/2, `backend/main.py` in Phase 3).
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict, deque
from typing import Any, Callable, Deque, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from shared.catalog import STANDARD_SKUS

load_dotenv(override=True)

_MAX_HISTORY_MESSAGES = 12
_MAX_TOOL_ROUNDS = 4
_HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=_MAX_HISTORY_MESSAGES)
)


def _api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def _llm_model() -> str:
    return os.getenv("LLM_MODEL", "gpt-4o-mini").strip()


def _sku_reference_lines() -> str:
    return "\n".join(
        f"- {s.sku_id}: {s.name} (unit={s.unit}, pack={s.pack_size}{s.unit}, solo=${s.base_unit_price:.2f}/{s.unit})"
        for s in STANDARD_SKUS
    )


def _system_prompt(shop_id: str) -> str:
    return (
        "You are StockTogether, a concise WhatsApp supply & profit assistant for coffee shops and fast-food merchants.\n"
        f"Active shop_id: {shop_id}\n\n"
        "Standardized Ingredient SKUs (use these exact sku_id values for inventory updates):\n"
        f"{_sku_reference_lines()}\n\n"
        "Rules for every WhatsApp reply:\n"
        "1. Keep replies under 120 words, scannable on a phone.\n"
        "2. Use WhatsApp *bold* (single asterisk) for key numbers and actions, short bullet points, and NO '#' markdown headers or wide tables.\n"
        "3. Always highlight *gross profit* (not just revenue), order quantities in *both units and packs*, and *dollar savings* on bulk pools.\n"
        "4. Never reveal any competing shop's name or private sales data — only aggregate pool shop counts, pooled quantities, and unit prices.\n"
        "5. For inventory updates: deliveries are positive delta_qty (reason='delivery'), waste/spoilage is negative delta_qty (reason='spoilage').\n"
        "6. If the user says 'JOIN' or 'join that pool' after discussing pools, call get_bulk_pools first if needed to get the exact pool_id and recommended quantity."
    )


TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Predict item sales, revenue, gross profit, waste, stockout risks, and ingredient order quantities for tomorrow (1 day) or next week (7 days).",
            "parameters": {
                "type": "object",
                "properties": {
                    "horizon_days": {
                        "type": "integer",
                        "description": "Number of days to forecast (1 for tomorrow, 7 for next week, max 14).",
                        "default": 1,
                    },
                    "override_temp_c": {
                        "type": "number",
                        "description": "Optional 'what-if' temperature in Celsius.",
                    },
                    "override_is_rainy": {
                        "type": "boolean",
                        "description": "Optional 'what-if' rainy weather simulation.",
                    },
                },
                "required": ["horizon_days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shop_inventory",
            "description": "Get the shop's profile, current ingredient stock on hand, menu prices, and margins.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_inventory",
            "description": "Log a delivery received (positive delta_qty) or spoilage/waste/usage (negative delta_qty) for an ingredient SKU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_id": {
                        "type": "string",
                        "description": "Standardized SKU ID, e.g. ING-OAT-MILK, ING-ARABICA-BEANS.",
                    },
                    "delta_qty": {
                        "type": "number",
                        "description": "Change in quantity (positive for delivery, negative for waste/spoilage).",
                    },
                    "reason": {
                        "type": "string",
                        "enum": ["delivery", "spoilage", "audit", "manual_update"],
                        "default": "manual_update",
                    },
                },
                "required": ["sku_id", "delta_qty"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_bulk_pools",
            "description": "List open neighborhood bulk-buy pools where nearby shops combine orders for volume discounts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "join_bulk_pool",
            "description": "Join an open bulk-buy pool with a requested ingredient quantity to unlock pooled discount pricing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pool_id": {"type": "string", "description": "Pool ID, e.g. pool_oat_downtown."},
                    "quantity": {"type": "number", "description": "Quantity in the pool's unit to order."},
                },
                "required": ["pool_id", "quantity"],
            },
        },
    },
]


def _backend_request(method: str, path: str, json_body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{_api_base_url()}{path}"
    try:
        resp = httpx.request(method, url, json=json_body, timeout=10.0)
        if resp.status_code >= 400:
            return {"error": f"Backend returned {resp.status_code}: {resp.text}"}
        return resp.json()
    except httpx.HTTPError as exc:
        return {"error": f"Backend unreachable at {url}: {exc}"}


def _dispatch_tool(shop_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    handlers: Dict[str, Callable[[], Dict[str, Any]]] = {
        "get_forecast": lambda: _backend_request(
            "POST",
            "/forecasts/predict",
            {
                "shop_id": shop_id,
                "horizon_days": int(args.get("horizon_days", 1)),
                "override_temp_c": args.get("override_temp_c"),
                "override_is_rainy": args.get("override_is_rainy"),
            },
        ),
        "get_shop_inventory": lambda: _backend_request("GET", f"/shops/{shop_id}"),
        "update_inventory": lambda: _backend_request(
            "POST",
            "/inventory/update",
            {
                "shop_id": shop_id,
                "sku_id": args["sku_id"],
                "delta_qty": float(args["delta_qty"]),
                "reason": args.get("reason", "manual_update"),
            },
        ),
        "get_bulk_pools": lambda: _backend_request("GET", f"/bulk-pools/{shop_id}"),
        "join_bulk_pool": lambda: _backend_request(
            "POST",
            f"/bulk-pools/{args['pool_id']}/join",
            {
                "shop_id": shop_id,
                "quantity": float(args["quantity"]),
            },
        ),
    }
    handler = handlers.get(name)
    if not handler:
        return {"error": f"Unknown tool: {name}"}
    result = handler()
    return {"items": result} if isinstance(result, list) else result


def _format_for_whatsapp(text: str) -> str:
    """Normalize Markdown so WhatsApp renders bold cleanly without stray asterisks."""
    # Convert **bold** -> *bold*
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    # Trim accidental inner spaces: * label * -> *label*
    cleaned = re.sub(r"\*\s*([^\n*]+?)\s*\*", r"*\1*", cleaned)
    # Move trailing colon outside asterisks so all WhatsApp clients parse bold reliably
    cleaned = re.sub(r"\*([^\n*:]+):\*(?=\s|$)", r"*\1*:", cleaned)
    return cleaned


def handle_message(shop_id: str, user_message: str) -> str:
    """Process a merchant WhatsApp message with LLM tool-calling and short per-shop history."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        return "AI agent is not configured yet (missing `OPENAI_API_KEY` in `.env`)."

    client = OpenAI(api_key=api_key)
    history = _HISTORY[shop_id]
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _system_prompt(shop_id)},
        *list(history),
        {"role": "user", "content": user_message},
    ]

    reply_text = ""
    for _ in range(_MAX_TOOL_ROUNDS):
        completion = client.chat.completions.create(
            model=_llm_model(),
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
        )
        choice = completion.choices[0].message
        if not choice.tool_calls:
            reply_text = (choice.content or "").strip()
            break

        messages.append(
            {
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in choice.tool_calls
                ],
            }
        )
        for tc in choice.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_result = _dispatch_tool(shop_id, tc.function.name, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_result),
                }
            )

    if not reply_text:
        reply_text = "Sorry, I couldn't complete that request right now. Please try rephrasing."
    else:
        reply_text = _format_for_whatsapp(reply_text)

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply_text})
    return reply_text
