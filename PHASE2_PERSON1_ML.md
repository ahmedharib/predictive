# Phase 2 Guide — Person 1: ML & Data Lead

**Your Mission:** Replace the deterministic mock forecast in `mock_api.py` with a real, weather-aware demand forecasting + Bill-of-Materials (BOM) inventory optimization engine that outputs `ForecastResponse` (from `shared/contracts.py`).

**Your Working Directory:** `ml/` (create `ml/__init__.py`, `ml/generate_data.py`, `ml/train.py`, `ml/predictor.py`, and `ml/data/`).

---

## 1. Exact Interface You Must Expose to Person 2

Person 2's FastAPI backend will import and call a single function from `ml/predictor.py`:

```python
def predict_shop(
    shop: ShopProfile,
    horizon_days: int = 1,
    weather_forecast: list[dict] | None = None,
) -> ForecastResponse:
```

- **Inputs:**
  - `shop`: `ShopProfile` (contains `menu`, `inventory`, `business_type`, `neighborhood`, coordinates).
  - `horizon_days`: `1` (tomorrow) up to `14` (e.g., `7` for next week).
  - `weather_forecast`: Optional list of daily dicts from Person 2's weather service, e.g. `[{"date": "2026-12-13", "temp_c": 31.0, "is_rainy": False}, ...]`. Fall back to sensible defaults if `None`.
- **Output:** Must return a valid `ForecastResponse` Pydantic model (`shared/contracts.py`).

---

## 2. Step-by-Step Build Order

### Step 1: Generate Realistic Synthetic Dataset (`ml/generate_data.py`)
Create 90–120 days of daily sales (`DailySaleRecord`) for **6–8 shops** (coffee shops + fast-food places in `"Downtown"` and `"Midtown"` so Person 2's bulk engine has realistic neighbors).

Bake in realistic patterns judges will immediately understand:
- **Day-of-week seasonality:** Coffee shops peak Tue–Fri morning & Sat brunch; burger shops peak Fri–Sun evenings.
- **Weather sensitivity:**
  - Hot days (`temp_c >= 27°C`) → `+25% to +35%` Iced Oat Latte, `-10%` hot Flat White.
  - Rainy days (`is_rainy = True`) → `-15%` walk-in coffee, `+20%` delivery/burger & fries.
- **Payday / Weekend boost:** Fridays & Saturdays `+18%`.
- **Controlled noise:** Small Gaussian noise (±8%) so ML learns real trends without overfitting.

Save generated CSVs to `ml/data/sales_history.csv` and `ml/data/shops_seed.json` (using `SAMPLE_SHOPS` from `shared/catalog.py` plus 4–6 additional nearby shops).

### Step 2: Feature Engineering & Model Training (`ml/train.py`)
Keep it fast, tabular, and explainable using **LightGBM** (or `HistGradientBoostingRegressor` from `scikit-learn` as fallback):

1. **Features per `(shop_id, item_id, date)`:**
   - `day_of_week` (0–6), `is_weekend` (0/1), `month`
   - `temp_c`, `is_rainy`
   - `lag_1_units`, `lag_7_units`, `rolling_mean_7d`
   - `selling_price`, `business_type`, `item_id` (categorical / one-hot)
2. **Train/Validation Split:**
   - Last 14 days held out as validation set.
   - Compute and print **MAE** and **MAPE** (save metrics to `ml/metrics.json` so you can show real accuracy numbers in the pitch!).
3. **Save Artifact:**
   - Save trained model + feature encoder to `ml/model.joblib`.
4. **Cold-Start Fallback (Important for new onboarding shops):**
   - If a brand-new shop signs up during the demo with < 7 days of history, fall back to category/item averages scaled by weather + day-of-week so predictions never crash.

### Step 3: BOM Converter & Inventory Optimizer (`ml/predictor.py`)
For each day `d` in `1..horizon_days`:
1. Predict `units_sold` for every `MenuItem` in `shop.menu`.
2. Aggregate per-item `predicted_units`, `predicted_revenue`, and `predicted_profit` (`revenue * margin_pct`).
3. **Explode Recipes (BOM):**
   - Multiply each item's predicted units by `RecipeComponent.quantity_per_item` to compute `predicted_usage` for each `sku_id`.
4. **Compute Safety Buffer & Order Quantity:**
   - Base safety buffer: e.g., `15%` of `predicted_usage` (tighter `10%` if `sku.shelf_life_days <= 4` to prevent spoilage, `20%` for dry goods).
   - `net_needed = max(0, predicted_usage + safety_buffer - current_stock)`
   - Round up to supplier `pack_size`: `recommended_packs = math.ceil(net_needed / sku.pack_size)`
   - `recommended_order_qty = recommended_packs * sku.pack_size`
5. **Stockout & Spoilage Alerts:**
   - **Stockout Risk:**
     - `HIGH` if `current_stock < daily_usage * 0.8` (add `stockout_note`, e.g., `"Runs out before evening rush"`).
     - `MEDIUM` if `current_stock < predicted_usage`.
     - `LOW` otherwise.
   - **Spoilage Alert:**
     - Check `InventoryItem.nearest_expiry_date`. If items expire within 2 days and `current_stock > predicted_usage_before_expiry`, populate `expiring_soon_qty` and `spoilage_alert` (e.g., `"~12 Croissants expire tomorrow — run a 20% afternoon bundle"`).
6. **Generate `key_insights`:**
   - Produce 2–3 crisp, plain-English bullets (weather impact, top stockout/spoilage risk, profit driver) for Person 3's WhatsApp briefings.

---

## 3. Definition of Done (Checklist Before Phase 3)
- [ ] `python -m ml.generate_data` creates 90+ days of multi-shop sales data cleanly.
- [ ] `python -m ml.train` trains LightGBM, prints MAE/MAPE, and writes `ml/model.joblib`.
- [ ] Running a quick smoke test on `shop_bean_01` and `shop_burger_01` for `horizon_days=1` and `horizon_days=7` returns valid `ForecastResponse` objects.
- [ ] Changing `temp_c` from `15°C` (rainy) to `33°C` (sunny) noticeably shifts Iced Latte vs. Flat White forecasts.
- [ ] Zero changes needed to `shared/contracts.py` (or if you must add a field, announce it to Persons 2 & 3 first).
