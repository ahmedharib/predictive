# Phase 3: integration and startup

Only the backend steps are verified. `ml/` and `bot/` commands come from the Phase 2 guides; check them once those branches land.

## Combine (not on main)

```powershell
git fetch origin
git checkout -b integration origin/feat/backend
git merge origin/feat/ml
git merge origin/feat/whatsapp
```

## Set up

Python 3.11 (3.8 is too old).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m ml.generate_data
python -m ml.train
```

`ml/model.joblib` and the CSVs are gitignored, so every machine must run the last two commands.

`.env` additions for the backend (all optional; nothing is sent without them):

| Variable | Meaning |
|---|---|
| `BRIEF_TEST_RECIPIENT` | Real phone, e.g. `whatsapp:+90...`. Every outbound brief goes here. |
| `AUTO_SEND_BRIEFS` | `true` to send at 07:00 / 21:00 Europe/Istanbul. |
| `BOT_SEND_BRIEF_URL` | Default `http://localhost:8001/whatsapp/send-brief`. |

## Run (one terminal each)

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```powershell
uvicorn bot.whatsapp_app:app --host 127.0.0.1 --port 8001
```
```powershell
cd bot\wa_bridge; node index.mjs
```
```powershell
streamlit run bot/dashboard.py
```

The local Baileys QR bridge (`bot/wa_bridge/index.mjs` on `:3001`) connects directly to WhatsApp Linked Devices with no public tunnel needed. Never expose port 8000 publicly. Run one backend process (no `--workers`), or scheduled briefs are duplicated.

## Check

```powershell
python -m backend.test_backend
```
```powershell
Invoke-RestMethod http://localhost:8000/health
```

`ml_loaded` must be `true`; otherwise `predictor` says why.

## Demo

1. Reset **right before judging** (pools close at noon the day before delivery):
   ```powershell
   Invoke-RestMethod -Method Post "http://localhost:8000/demo/reset?confirm=true"
   ```
2. Text the bot: join the oat milk pool **for 36 L**. State the number: the suggested quantity comes from the forecast and will differ.
3. Expect 132 L at $3.78 to become 168 L at $3.36; shop saves $30.24, pool saves $141.12.

## Rules for the bot and dashboard

- Only the backend schedules briefs. The bot only delivers them.
- To send from the dashboard, call `/demo/trigger-{morning|night}/{shop_id}?send_whatsapp=true` and nothing else. Posting the payload to `send-brief` as well sends it twice, or to a fictional sample number.
- Response header `X-Brief-Dispatch: accepted-by-bot` means the bot took it, not that WhatsApp delivered it. Check the phone or Twilio logs.
- A repeat join replaces the shop's quantity.
- `cutoff_time` and `delivery_date` are Istanbul local time.

## For Person 1 (ML)

- Use the dates in `weather_forecast` for calendar features: the morning brief starts **today**, other forecasts start tomorrow.
- Backend demo shops: `shop_bean_01`, `shop_burger_01` (from `shared/catalog.py`), plus `shop_bean_02`, `shop_bean_03`, `shop_burger_02` (see `DEMO_NEIGHBOR_SHOPS` in `backend/db.py`). Either include these IDs in `shops_seed.json` with sales history, or let them take the cold-start path.
- The backend does not load `shops_seed.json` yet.
