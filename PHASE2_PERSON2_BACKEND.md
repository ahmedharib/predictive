# Phase 2 Guide — Person 2: Backend, Bulk-Order Engine & Scheduler Lead

**Your Mission:** Build the production FastAPI backend (`backend/`) with persistent SQLite storage, live weather integration, the multi-shop **Bulk-Order Pooling Engine**, and the Morning/Night proactive scheduler.

**Your Working Directory:** `backend/` (create `backend/__init__.py`, `backend/db.py`, `backend/weather.py`, `backend/bulk_engine.py`, `backend/scheduler.py`, `backend/main.py`).

While building, keep `mock_api.py` untouched as a reference until Phase 3 swap-over.

---

## 1. Exact API Contract You Must Serve

Your `backend/main.py` must serve all routes from `mock_api.py` (using `shared/contracts.py`) plus shop onboarding:

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check (`db`, `ml_loaded`, `scheduler`) |
| `GET` | `/catalog/skus` | Return `STANDARD_SKUS` |
| `GET` | `/shops` | List all shops |
| `POST` | `/shops` | Onboard a new shop (`ShopProfile`) |
| `GET` | `/shops/{shop_id}` | Fetch shop profile, menu, and current inventory |
| `POST` | `/forecasts/predict` | Call weather + Person 1's `predict_shop()` → `ForecastResponse` |
| `POST` | `/inventory/update` | Adjust stock on delivery/spoilage/audit → `InventoryUpdateResponse` |
| `GET` | `/bulk-pools/{shop_id}` | List open pools matching the shop's neighborhood & needed SKUs |
| `POST` | `/bulk-pools/{pool_id}/join` | Add shop's order to pool, recalculate tier price & savings |
| `POST` | `/demo/trigger-morning/{shop_id}` | Generate + dispatch Morning Brief immediately (critical for live demo!) |
| `POST` | `/demo/trigger-night/{shop_id}` | Generate + dispatch Night Brief + Bulk Pool offers immediately |

---

## 2. Step-by-Step Build Order

### Step 1: SQLite Database & Seeding (`backend/db.py`)
Use Python's built-in `sqlite3` (or SQLAlchemy) — zero external DB setup headaches during a hackathon:
1. Tables needed:
   - `shops` (`shop_id`, `name`, `business_type`, `neighborhood`, `lat`, `lng`, `whatsapp_number`, `menu_json`)
   - `inventory` (`shop_id`, `sku_id`, `quantity_on_hand`, `nearest_expiry_date`, `updated_at`)
   - `bulk_pools` (`pool_id`, `sku_id`, `neighborhood`, `delivery_date`, `cutoff_time`, `status`, `total_pooled_qty`, `current_unit_price`)
   - `pool_participants` (`pool_id`, `shop_id`, `requested_qty`, `joined_at`)
2. Write `seed_demo_data()` that populates `SAMPLE_SHOPS` from `shared/catalog.py` (plus Person 1's extra seeded shops when ready) so the DB resets cleanly before demos.

### Step 2: Live Weather Integration (`backend/weather.py`)
Use **Open-Meteo** (`https://api.open-meteo.com/v1/forecast`) — completely free, no API key required:
- Given `(latitude, longitude)` and `horizon_days`:
  - Fetch daily `temperature_2m_max` and `precipitation_sum`.
  - Map `precipitation_sum > 1.0` to `is_rainy = True`.
- **Resilience rule:** Cache results for 30 minutes and add a `try/except` fallback returning default weather if venue Wi-Fi drops during judging.

### Step 3: Bulk-Order Matching & Discount Engine (`backend/bulk_engine.py`)
This is your core differentiator. Build two key functions:

1. **`generate_or_refresh_pools()`:**
   - Run forecasts for all shops in the DB (using mock predictor first, then Person 1's `predict_shop`).
   - Group positive `recommended_order_qty` values by `(neighborhood, sku_id)` (or Haversine distance `<= 5 km`).
   - If `>= 2` shops in the same cluster need the same `sku_id` (or an active pool already exists), create/update an `OPEN` `BulkPoolOffer`.
   - **Privacy Rule:** Never expose *which* other shop ordered *how much*. Only return aggregate `participating_shop_count` and `total_pooled_qty`.

2. **`join_pool(pool_id, shop_id, quantity)`:**
   - Insert/update `pool_participants` for `(pool_id, shop_id)`.
   - Re-sum `total_pooled_qty` across all participants.
   - Look up `SKU_MAP[sku_id].discount_tiers`:
     - Find highest tier where `total_pooled_qty >= tier.min_quantity`.
     - Compute `current_pooled_unit_price`, `next_tier_min_qty`, `next_tier_unit_price`, and `estimated_shop_savings = (base_unit_price - current_pooled_unit_price) * shop_qty`.
   - Update `bulk_pools` and return `BulkPoolJoinResponse`.

### Step 4: Morning & Night Proactive Scheduler (`backend/scheduler.py`)
Use `APScheduler` (`BackgroundScheduler` or `AsyncIOScheduler`):
1. Schedule two jobs:
   - **Morning Job (07:00):** For each active shop, call forecast → build concise Morning Brief → POST to Person 3's outbound webhook (`/whatsapp/send-brief`).
   - **Night Job (21:00):** Refresh bulk pools → build Night Order + Bulk-Pool Brief → send to each shop.
2. **Demo Trigger Endpoints (`/demo/trigger-morning/{shop_id}` and `/demo/trigger-night/{shop_id}`):**
   - Execute the exact same logic on demand and optionally trigger WhatsApp delivery if `?send_whatsapp=true` is passed, returning `BriefingPayload` in the HTTP response.

---

## 3. Definition of Done (Checklist Before Phase 3)
- [ ] `uvicorn backend.main:app --reload --port 8000` starts cleanly and initializes SQLite automatically.
- [ ] Open-Meteo weather fetch works with graceful offline fallback.
- [ ] Joining a pool via `POST /bulk-pools/{pool_id}/join` dynamically drops `current_pooled_unit_price` when total pooled quantity crosses a tier threshold (e.g., Oat Milk crossing `150 L` drops price from `$3.78` → `$3.36`).
- [ ] `/demo/trigger-morning/shop_bean_01` and `/demo/trigger-night/shop_bean_01` return valid `BriefingPayload` JSON.
- [ ] Person 1's `predict_shop()` drops cleanly into `/forecasts/predict` with a simple import swap.
