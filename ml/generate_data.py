"""Generate synthetic multi-shop sales history and shop seed data for Phase 2 ML.

Creates:
    - ml/data/shops_seed.json (SAMPLE_SHOPS + 5 realistic nearby Downtown/Midtown shops)
    - ml/data/sales_history.csv (100 days of DailySaleRecord rows with baked-in seasonality & weather patterns)

Run with:
    python -m ml.generate_data
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from shared.catalog import SAMPLE_SHOPS
from shared.contracts import (
    BusinessType,
    DailySaleRecord,
    InventoryItem,
    MenuItem,
    RecipeComponent,
    ShopProfile,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
SHOPS_SEED_PATH = DATA_DIR / "shops_seed.json"
SALES_HISTORY_PATH = DATA_DIR / "sales_history.csv"

NUM_DAYS = 100
RANDOM_SEED = 42

# Baseline daily unit demand per item_id (before shop scale, seasonality, weather, noise)
ITEM_BASE_DEMAND: Dict[str, float] = {
    "ITEM-ICED-OAT-LATTE": 46.0,
    "ITEM-FLAT-WHITE": 40.0,
    "ITEM-CROISSANT": 34.0,
    "ITEM-SMASH-BURGER": 52.0,
    "ITEM-FRIES": 44.0,
}

# Day-of-week multipliers (0=Mon .. 6=Sun)
COFFEE_DOW_MULT: Dict[int, float] = {
    0: 0.94,  # Mon
    1: 1.12,  # Tue morning peak
    2: 1.15,  # Wed morning peak
    3: 1.14,  # Thu morning peak
    4: 1.10,  # Fri morning peak
    5: 1.08,  # Sat brunch peak
    6: 0.82,  # Sun
}

FAST_FOOD_DOW_MULT: Dict[int, float] = {
    0: 0.80,  # Mon
    1: 0.84,  # Tue
    2: 0.89,  # Wed
    3: 0.96,  # Thu
    4: 1.22,  # Fri evening peak
    5: 1.28,  # Sat evening peak
    6: 1.18,  # Sun evening peak
}

# Shop-specific volume scale so neighboring shops have realistic size diversity
SHOP_VOLUME_SCALE: Dict[str, float] = {
    "shop_bean_01": 1.05,
    "shop_bean_02": 0.92,
    "shop_bean_03": 1.18,
    "shop_bean_04": 0.88,
    "shop_burger_01": 1.08,
    "shop_burger_02": 0.95,
    "shop_burger_03": 1.15,
}


def build_additional_shops(reference_date: date) -> List[ShopProfile]:
    """Create 5 additional Downtown & Midtown coffee/burger shops sharing STANDARD_SKUS."""
    coffee_menu_standard = [
        MenuItem(
            item_id="ITEM-ICED-OAT-LATTE",
            name="Iced Oat Latte",
            selling_price=5.95,
            margin_pct=0.73,
            recipe=[
                RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                RecipeComponent(sku_id="ING-OAT-MILK", quantity_per_item=0.24),
                RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
            ],
        ),
        MenuItem(
            item_id="ITEM-FLAT-WHITE",
            name="Flat White",
            selling_price=4.85,
            margin_pct=0.76,
            recipe=[
                RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                RecipeComponent(sku_id="ING-WHOLE-MILK", quantity_per_item=0.18),
                RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
            ],
        ),
        MenuItem(
            item_id="ITEM-CROISSANT",
            name="Butter Croissant",
            selling_price=4.10,
            margin_pct=0.69,
            recipe=[
                RecipeComponent(sku_id="ING-CROISSANT-FROZEN", quantity_per_item=1.0),
                RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
            ],
        ),
    ]

    burger_menu_standard = [
        MenuItem(
            item_id="ITEM-SMASH-BURGER",
            name="Double Smash Burger",
            selling_price=11.95,
            margin_pct=0.63,
            recipe=[
                RecipeComponent(sku_id="ING-BEEF-PATTY", quantity_per_item=2.0),
                RecipeComponent(sku_id="ING-BRIOCHE-BUN", quantity_per_item=1.0),
                RecipeComponent(sku_id="ING-CHEDDAR-SLICE", quantity_per_item=2.0),
                RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=1.0),
            ],
        ),
        MenuItem(
            item_id="ITEM-FRIES",
            name="Crispy Fries",
            selling_price=4.50,
            margin_pct=0.79,
            recipe=[
                RecipeComponent(sku_id="ING-FRIES-FROZEN", quantity_per_item=0.22),
                RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
            ],
        ),
    ]

    return [
        ShopProfile(
            shop_id="shop_bean_02",
            name="Velvet Steam Espresso",
            business_type=BusinessType.COFFEE_SHOP,
            neighborhood="Downtown",
            latitude=40.7139,
            longitude=-74.0071,
            whatsapp_number="+15550100003",
            menu=coffee_menu_standard,
            inventory=[
                InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=12.0),
                InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=10.0),
                InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=22.0, nearest_expiry_date=reference_date + timedelta(days=2)),
                InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=500.0),
                InventoryItem(sku_id="ING-CROISSANT-FROZEN", quantity_on_hand=60.0, nearest_expiry_date=reference_date + timedelta(days=1)),
                InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=260.0),
            ],
        ),
        ShopProfile(
            shop_id="shop_bean_03",
            name="Midtown Grindhouse",
            business_type=BusinessType.COFFEE_SHOP,
            neighborhood="Midtown",
            latitude=40.7549,
            longitude=-73.9840,
            whatsapp_number="+15550100004",
            menu=[
                MenuItem(
                    item_id="ITEM-ICED-OAT-LATTE",
                    name="Iced Oat Latte",
                    selling_price=6.15,
                    margin_pct=0.74,
                    recipe=coffee_menu_standard[0].recipe,
                ),
                MenuItem(
                    item_id="ITEM-FLAT-WHITE",
                    name="Flat White",
                    selling_price=5.00,
                    margin_pct=0.77,
                    recipe=coffee_menu_standard[1].recipe,
                ),
                MenuItem(
                    item_id="ITEM-CROISSANT",
                    name="Butter Croissant",
                    selling_price=4.25,
                    margin_pct=0.70,
                    recipe=coffee_menu_standard[2].recipe,
                ),
            ],
            inventory=[
                InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=18.0),
                InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=28.0),
                InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=30.0),
                InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=800.0),
                InventoryItem(sku_id="ING-CROISSANT-FROZEN", quantity_on_hand=50.0),
                InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=400.0),
            ],
        ),
        ShopProfile(
            shop_id="shop_bean_04",
            name="Bryant Park Brew",
            business_type=BusinessType.COFFEE_SHOP,
            neighborhood="Midtown",
            latitude=40.7536,
            longitude=-73.9832,
            whatsapp_number="+15550100005",
            menu=coffee_menu_standard[:2],  # Drink-focused kiosk
            inventory=[
                InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=10.0),
                InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=14.0),
                InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=18.0),
                InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=450.0),
            ],
        ),
        ShopProfile(
            shop_id="shop_burger_02",
            name="Liberty Burger Co.",
            business_type=BusinessType.FAST_FOOD,
            neighborhood="Downtown",
            latitude=40.7118,
            longitude=-74.0095,
            whatsapp_number="+15550100006",
            menu=burger_menu_standard,
            inventory=[
                InventoryItem(sku_id="ING-BEEF-PATTY", quantity_on_hand=85.0, nearest_expiry_date=reference_date + timedelta(days=2)),
                InventoryItem(sku_id="ING-BRIOCHE-BUN", quantity_on_hand=72.0, nearest_expiry_date=reference_date + timedelta(days=1)),
                InventoryItem(sku_id="ING-CHEDDAR-SLICE", quantity_on_hand=200.0),
                InventoryItem(sku_id="ING-FRIES-FROZEN", quantity_on_hand=22.0),
                InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=190.0),
            ],
        ),
        ShopProfile(
            shop_id="shop_burger_03",
            name="Midtown Melt & Fries",
            business_type=BusinessType.FAST_FOOD,
            neighborhood="Midtown",
            latitude=40.7562,
            longitude=-73.9865,
            whatsapp_number="+15550100007",
            menu=[
                MenuItem(
                    item_id="ITEM-SMASH-BURGER",
                    name="Double Smash Burger",
                    selling_price=12.25,
                    margin_pct=0.64,
                    recipe=burger_menu_standard[0].recipe,
                ),
                MenuItem(
                    item_id="ITEM-FRIES",
                    name="Crispy Fries",
                    selling_price=4.60,
                    margin_pct=0.80,
                    recipe=burger_menu_standard[1].recipe,
                ),
            ],
            inventory=[
                InventoryItem(sku_id="ING-BEEF-PATTY", quantity_on_hand=110.0),
                InventoryItem(sku_id="ING-BRIOCHE-BUN", quantity_on_hand=64.0),
                InventoryItem(sku_id="ING-CHEDDAR-SLICE", quantity_on_hand=260.0),
                InventoryItem(sku_id="ING-FRIES-FROZEN", quantity_on_hand=30.0),
                InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=240.0),
            ],
        ),
    ]


def generate_daily_weather(num_days: int, end_date: date, rng: np.random.Generator) -> List[dict]:
    """Generate realistic daily weather covering cool rainy days through hot sunny days."""
    start_date = end_date - timedelta(days=num_days - 1)
    weather_rows: List[dict] = []

    for i in range(num_days):
        current_date = start_date + timedelta(days=i)
        # Smooth multi-week temperature wave spanning ~14C to ~34C so model learns full range
        wave = 23.5 + 6.5 * np.sin(2 * np.pi * i / 28.0) + 2.5 * np.cos(2 * np.pi * i / 11.0)
        temp_c = float(np.round(np.clip(wave + rng.normal(0.0, 2.2), 12.0, 35.0), 1))

        # Rain more likely on cooler days, occasional warm showers
        rain_prob = 0.34 if temp_c < 22.0 else (0.20 if temp_c < 27.0 else 0.10)
        is_rainy = bool(rng.random() < rain_prob)

        weather_rows.append(
            {
                "sale_date": current_date,
                "temp_c": temp_c,
                "is_rainy": is_rainy,
                "is_weekend": current_date.weekday() >= 5,
            }
        )
    return weather_rows


def compute_expected_units(
    shop: ShopProfile,
    item: MenuItem,
    sale_date: date,
    temp_c: float,
    is_rainy: bool,
    rng: np.random.Generator,
) -> int:
    """Compute realistic daily units sold with seasonality, weather, payday boost, and +-8% noise."""
    base = ITEM_BASE_DEMAND.get(item.item_id, 35.0) * SHOP_VOLUME_SCALE.get(shop.shop_id, 1.0)
    dow = sale_date.weekday()

    # 1. Day-of-week seasonality
    if shop.business_type == BusinessType.COFFEE_SHOP:
        dow_mult = COFFEE_DOW_MULT[dow]
    else:
        dow_mult = FAST_FOOD_DOW_MULT[dow]

    # 2. Friday / Saturday payday + weekend boost (+18%)
    payday_mult = 1.18 if dow in (4, 5) else 1.0

    # 3. Weather sensitivity
    weather_mult = 1.0
    is_iced = "ICED" in item.item_id.upper() or "iced" in item.name.lower()
    is_hot_drink = item.item_id == "ITEM-FLAT-WHITE"

    if temp_c >= 27.0:
        if is_iced:
            # +25% at 27C scaling up to +35% at 34C+
            heat_boost = 0.25 + min(0.10, (temp_c - 27.0) * (0.10 / 7.0))
            weather_mult *= 1.0 + heat_boost
        elif is_hot_drink:
            weather_mult *= 0.90  # -10% on hot days
    elif temp_c <= 18.0:
        if is_iced:
            weather_mult *= 0.85  # cooler days soften iced drink demand
        elif is_hot_drink:
            weather_mult *= 1.10  # cooler days boost hot espresso drinks

    if is_rainy:
        if shop.business_type == BusinessType.COFFEE_SHOP:
            weather_mult *= 0.85  # -15% walk-in coffee
        elif shop.business_type == BusinessType.FAST_FOOD:
            weather_mult *= 1.20  # +20% delivery / burger & fries

    # 4. Controlled Gaussian noise (+-8%)
    noise_mult = float(np.clip(rng.normal(loc=1.0, scale=0.04), 0.92, 1.08))

    units = int(round(base * dow_mult * payday_mult * weather_mult * noise_mult))
    return max(1, units)


def generate_dataset(num_days: int = NUM_DAYS, seed: int = RANDOM_SEED) -> tuple[List[ShopProfile], pd.DataFrame]:
    """Generate shops_seed.json and sales_history.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    end_date = date.today()

    shops: List[ShopProfile] = [s.model_copy(deep=True) for s in SAMPLE_SHOPS] + build_additional_shops(end_date)
    weather_days = generate_daily_weather(num_days=num_days, end_date=end_date, rng=rng)

    records: List[dict] = []
    for shop in shops:
        for w in weather_days:
            sale_date = w["sale_date"]
            temp_c = w["temp_c"]
            is_rainy = w["is_rainy"]
            is_weekend = w["is_weekend"]

            for item in shop.menu:
                units = compute_expected_units(
                    shop=shop,
                    item=item,
                    sale_date=sale_date,
                    temp_c=temp_c,
                    is_rainy=is_rainy,
                    rng=rng,
                )
                rec = DailySaleRecord(
                    shop_id=shop.shop_id,
                    sale_date=sale_date,
                    item_id=item.item_id,
                    units_sold=units,
                    unit_price=item.selling_price,
                    temp_c=temp_c,
                    is_rainy=is_rainy,
                    is_weekend=is_weekend,
                )
                records.append(rec.model_dump(mode="json"))

    sales_df = pd.DataFrame(records)

    with SHOPS_SEED_PATH.open("w", encoding="utf-8") as f:
        json.dump([shop.model_dump(mode="json") for shop in shops], f, indent=2)

    sales_df.to_csv(SALES_HISTORY_PATH, index=False)
    return shops, sales_df


def main() -> None:
    shops, sales_df = generate_dataset()
    print(f"Generated {len(shops)} shops -> {SHOPS_SEED_PATH}")
    print(
        f"Generated {len(sales_df)} sales records "
        f"({sales_df['sale_date'].nunique()} days: {sales_df['sale_date'].min()} to {sales_df['sale_date'].max()}) "
        f"-> {SALES_HISTORY_PATH}"
    )


if __name__ == "__main__":
    main()
