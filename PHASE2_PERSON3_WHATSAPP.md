# Phase 2 Guide — Person 3: WhatsApp, AI Agent & Demo Lead

**Your Mission:** Build the merchant-facing WhatsApp interface (`bot/`) powered by Twilio + an LLM tool-calling agent, craft scannable Morning/Night briefing messages, and build a thin 1-page visual dashboard for the live hackathon pitch.

**Your Working Directory:** `bot/` (create `bot/__init__.py`, `bot/whatsapp_app.py`, `bot/agent.py`, `bot/templates.py`, `bot/dashboard.py`).

**Important:** You do NOT need to wait for Person 1 or Person 2! Run `uvicorn mock_api:app --reload --port 8000` right now and build against `http://localhost:8000`.

---

## 1. Architecture You Own

```text
Merchant's Phone (WhatsApp)
       │
       ▼
Twilio Sandbox Webhook ──► bot/whatsapp_app.py (FastAPI on :8001)
                                 │
                                 ▼
                           bot/agent.py (LLM + Tool Calling)
                                 │
                                 ▼
                    Backend API (http://localhost:8000)
```

---

## 2. Step-by-Step Build Order

### Step 1: Twilio WhatsApp Sandbox + Webhook (`bot/whatsapp_app.py`)
1. Create a free Twilio account → Messaging → **Try it out → Send a WhatsApp message**.
2. Join the sandbox from your phone (send the `join <code-word>` message to `+1 415 523 8886`).
3. Expose your local bot port (`8001`) using `ngrok http 8001` (or Cloudflare Tunnel) and set Twilio's *"When a message comes in"* webhook URL to `https://<your-tunnel>/whatsapp/webhook` (`POST`).
4. Build two routes in `bot/whatsapp_app.py`:
   - `POST /whatsapp/webhook`: Receives Twilio form params (`From`, `Body`), maps `From` phone number → `shop_id` (via `GET /shops` or fallback to `DEMO_SHOP_ID`), runs `agent.handle_message(shop_id, body)`, and returns TwiML XML (`<Response><Message>...</Message></Response>`).
   - `POST /whatsapp/send-brief`: Accepts a `BriefingPayload` from Person 2's scheduler/demo trigger and sends an outbound WhatsApp message via `twilio.rest.Client.messages.create(...)`.

### Step 2: LLM Tool-Calling Agent (`bot/agent.py`)
Define **5 clean tools** that map 1-to-1 to the backend endpoints (`API_BASE_URL`):

1. `get_forecast(shop_id, horizon_days, override_temp_c=None, override_is_rainy=None)` → `POST /forecasts/predict`
   - Handles: *"How much should I order for tomorrow?"*, *"What's my predicted revenue this week?"*, *"What if it rains Friday?"*
2. `get_shop_inventory(shop_id)` → `GET /shops/{shop_id}`
   - Handles: *"How much oat milk do we have left?"*, *"Show my menu margins."*
3. `update_inventory(shop_id, sku_id, delta_qty, reason)` → `POST /inventory/update`
   - Handles: *"We just received 24L of oat milk"* (`+24.0`, `"delivery"`), *"We threw out 3 croissants"* (`-3.0`, `"spoilage"`).
   - Include the `STANDARD_SKUS` list in the system prompt so the LLM maps `"oat milk"` → `"ING-OAT-MILK"` automatically.
4. `get_bulk_pools(shop_id)` → `GET /bulk-pools/{shop_id}`
   - Handles: *"Are there any bulk deals near me?"*, *"How much can I save on beans?"*
5. `join_bulk_pool(pool_id, shop_id, quantity)` → `POST /bulk-pools/{pool_id}/join`
   - Handles: *"Join the oat milk pool for 36L"* or *"JOIN"*.

**System Prompt Rules for Great WhatsApp UX:**
- Keep replies under **120 words** — merchants read on a phone during busy shifts.
- Use WhatsApp formatting (`*bold*` for numbers/actions, short bullet lists, no markdown `#` headers or wide tables).
- Always quote **savings in dollars**, **order quantities in both units and packs**, and **profit**, not just raw revenue.
- Maintain a short per-shop conversation history (last 6 messages in memory) so follow-ups like *"Join that one"* or *"What about for 7 days?"* work naturally.

### Step 3: Proactive Morning & Night Templates (`bot/templates.py`)
Create formatting helpers so proactive digests look crisp and consistent:
- **Morning Brief (`format_morning_brief`):**
  - Greeting + Weather impact line
  - Today's predicted revenue & gross profit
  - Top 1–2 urgent stockout or spoilage alerts
- **Night Brief (`format_night_brief`):**
  - Tomorrow's recommended order checklist (quantities + packs)
  - Highlighted **Bulk Pool Opportunity** (solo price vs. pooled price, # of nearby shops, total savings, and exact reply instruction like `"Reply 'JOIN oat milk' to lock in $3.36/L"`).

### Step 4: Thin Demo Visualization Screen (`bot/dashboard.py` — Streamlit)
**Keep this thin!** Judges should see WhatsApp as the hero product; this screen is only to visualize what happens *across multiple shops* behind the scenes during the pitch:
- **Panel 1:** Live list of nearby shops in `"Downtown"` + their current inventory & forecasted demand.
- **Panel 2:** **Live Bulk-Pool Progress Bar** (e.g., `Oat Milk Pool: 132L / 150L to unlock 20% discount`) — when you reply `JOIN` on WhatsApp during the demo, refresh/auto-poll and judges watch the bar cross `150L` and the unit price drop live!
- **Panel 3:** Two demo buttons: **"Trigger Morning Brief"** and **"Trigger Night Brief"** calling Person 2's `/demo/trigger-*` + `/whatsapp/send-brief`.

---

## 3. Definition of Done (Checklist Before Phase 3)
- [ ] Texting the Twilio sandbox from a real phone hits `/whatsapp/webhook` and gets an intelligent LLM reply backed by `mock_api.py`.
- [ ] All 5 tool calls work via natural WhatsApp messages:
  1. Ask for tomorrow's forecast & revenue
  2. Ask for 7-day forecast ("what if it rains?")
  3. Log a delivery or waste update (`"received 12L oat milk"`)
  4. View open bulk pools
  5. Reply `"Join"` to enter a bulk pool and verify the updated pool price
- [ ] Outbound `/whatsapp/send-brief` delivers Morning & Night digests to your phone.
- [ ] `streamlit run bot/dashboard.py` displays the live bulk-pool tier bar and demo trigger buttons.
