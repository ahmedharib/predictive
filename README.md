# Predictive Supply & Bulk-Order Assistant (Hackathon Repo)

A WhatsApp-first AI & ML assistant for coffee shops and fast-food businesses that:
1. Forecasts next-day and next-week **item demand, revenue, gross profit, waste, and ingredient order quantities** (accounting for recipes/BOM, shelf life, inventory, and weather).
2. Matches nearby businesses needing the **same standardized ingredient SKUs** into **bulk-buy pools** to unlock supplier volume discounts without exposing private sales data.
3. Delivers **proactive Morning & Night WhatsApp briefings** plus **on-demand conversational Q&A** via Meta WhatsApp Cloud API + LLM tool-calling.

---

## Phase 1 Foundation (Already Built)

Phase 1 locks down the shared contracts so all 3 team members can build in parallel immediately:

- `shared/contracts.py` — Single-source-of-truth Pydantic models (`ShopProfile`, `ForecastResponse`, `BulkPoolOffer`, `InventoryUpdateRequest`, `BriefingPayload`, etc.).
- `shared/catalog.py` — 10 standardized ingredient SKUs (`ING-OAT-MILK`, `ING-ARABICA-BEANS`, `ING-BEEF-PATTY`, etc.) with pack sizes, shelf lives, supplier discount tiers, and 2 sample shops (`shop_bean_01`, `shop_burger_01`).
- `mock_api.py` — Working FastAPI mock server implementing all endpoints so Person 2 & Person 3 can test immediately.

### Quick Start (Run Phase 1 Mock Server)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn mock_api:app --reload --port 8000
```

Open Swagger UI at: `http://localhost:8000/docs`

---

## How Phase 1 Works & Team Git Workflow

Phase 1 gives everyone a locked foundation so all three tracks can build in parallel without blocking each other or causing merge conflicts:

- **`shared/contracts.py` and `shared/catalog.py` are locked contracts:** Every model (`ForecastResponse`, `BulkPoolOffer`, `ShopProfile`, etc.) and standardized ingredient `sku_id` (`ING-OAT-MILK`, `ING-ARABICA-BEANS`, etc.) lives here. Do **not** invent separate field names or ingredient IDs in your own module; if a field must be added, agree on it as a team before changing `shared/`.
- **`mock_api.py` unblocks everyone immediately:** It serves live HTTP endpoints matching the final API contract using sample data. Person 3 can build and test the entire WhatsApp + LLM agent flow on Day 1 against `http://localhost:8000` without waiting for Person 1 or Person 2.
- **Branching & Folder Isolation (Zero Merge Conflicts):**
  1. Pull `main`, create your `.venv`, and install `requirements.txt`.
  2. Create your own branch and work only inside your designated folder:
     - **Person 1 (ML):** `git checkout -b feat/ml` → work in `ml/`
     - **Person 2 (Backend & Bulk Engine):** `git checkout -b feat/backend` → work in `backend/`
     - **Person 3 (WhatsApp & Demo):** `git checkout -b feat/whatsapp` → work in `bot/`
  3. In Phase 3, we merge all three branches into `main`, plug Person 1's `predict_shop()` into Person 2's `backend/main.py`, and point Person 3's bot from `mock_api.py` to `backend/main.py` with zero contract changes.

---

## Phase 2 Team Split (Parallel Tracks)

Each team member follows their dedicated guide:
- **Person 1 (ML & Data Lead):** [PHASE2_PERSON1_ML.md](PHASE2_PERSON1_ML.md)
- **Person 2 (Backend, Bulk Engine & Scheduler Lead):** [PHASE2_PERSON2_BACKEND.md](PHASE2_PERSON2_BACKEND.md)
- **Person 3 (WhatsApp, AI Agent & Demo Lead):** [PHASE2_PERSON3_WHATSAPP.md](PHASE2_PERSON3_WHATSAPP.md)
