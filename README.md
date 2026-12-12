# StockTogether — Predictive Supply & Bulk-Order Assistant

A WhatsApp-first AI & ML platform for independent coffee shops and fast-food businesses that:
1. **Forecasts demand, revenue, gross profit, waste, and ingredient orders** (`ml/`): Explodes menu-item sales predictions into raw ingredient quantities via Bill-of-Materials (BOM) recipes, factoring in weather (Open-Meteo), shelf life, pack sizes, and cold-start shop fallbacks.
2. **Pools neighborhood bulk orders privately** (`backend/`): Groups nearby businesses needing the same standardized ingredient SKUs (`shared/catalog.py`) to unlock supplier volume discount tiers without exposing any shop's private sales figures.
3. **Meets merchants on WhatsApp + Live Monitor** (`bot/`, `web/`): Delivers proactive Morning & Night briefings and natural-language Q&A via an OpenAI tool-calling agent + local Baileys WhatsApp bridge (with Meta Cloud API support), paired with a live React bulk-pool dashboard (and Streamlit fallback).

---

## Architecture & Repository Layout

```text
shared/          Locked Pydantic contracts (contracts.py) & 10-SKU catalog (catalog.py)
ml/              Synthetic POS generator, LightGBM/TabICL trainer, BOM predictor, eval plots
backend/         FastAPI server (:8000), SQLite storage, Open-Meteo weather, bulk engine, APScheduler
bot/             WhatsApp FastAPI service (:8001), 5-tool LLM agent, Baileys QR bridge (:3001), Streamlit UI
web/             React + Vite + TypeScript live dashboard (:5173)
```

---

## Quick Start (Full Integrated Stack)

### 1. Setup Environment & Train Local Model
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # add your OPENAI_API_KEY and DEMO_MERCHANT_WHATSAPP

python -m ml.generate_data
python -m ml.train

cd bot\wa_bridge; npm install; cd ..\..
cd web; npm install; cd ..
```

### 2. Run All 4 Services (One Terminal Each)
```powershell
# 1) Production Backend + ML + Scheduler (:8000)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 2) WhatsApp Bot & LLM Agent (:8001)
uvicorn bot.whatsapp_app:app --host 127.0.0.1 --port 8001

# 3) Local WhatsApp Linked-Device Bridge (:3001) — scan QR on first run
cd bot\wa_bridge; node index.mjs

# 4) React Live Dashboard (:5173)
cd web; npm run dev
```
*(Optional Streamlit fallback: `streamlit run bot/dashboard.py`)*

Open the dashboard at **`http://localhost:5173`** and backend Swagger docs at **`http://localhost:8000/docs`**.

---

## Verification

```powershell
# Backend + ML + Bulk Engine + Scheduler acceptance suite (12 checks)
python -m backend.test_backend

# React production build check
cd web; npm run build
```

For detailed integration notes and phase docs, see [backend/INTEGRATION.md](backend/INTEGRATION.md), [PHASE2_PERSON1_ML.md](PHASE2_PERSON1_ML.md), [PHASE2_PERSON2_BACKEND.md](PHASE2_PERSON2_BACKEND.md), and [PHASE2_PERSON3_WHATSAPP.md](PHASE2_PERSON3_WHATSAPP.md).
