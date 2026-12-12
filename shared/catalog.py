"""Standardized Phase 1 ingredient SKU catalog and sample shop/recipe fixtures.

All shops map their menu items to these shared `sku_id` values so the bulk-order
engine can pool identical ingredients across neighboring businesses.
"""

from __future__ import annotations

from typing import Dict, List

from shared.contracts import (
    BusinessType,
    DiscountTier,
    IngredientSKU,
    InventoryItem,
    MenuItem,
    RecipeComponent,
    ShopProfile,
)

STANDARD_SKUS: List[IngredientSKU] = [
    IngredientSKU(
        sku_id="ING-ARABICA-BEANS",
        name="House Arabica Espresso Beans",
        unit="kg",
        pack_size=5.0,
        shelf_life_days=90,
        base_unit_price=24.00,
        discount_tiers=[
            DiscountTier(min_quantity=25.0, unit_price=21.60, discount_pct=10.0),
            DiscountTier(min_quantity=60.0, unit_price=19.20, discount_pct=20.0),
            DiscountTier(min_quantity=120.0, unit_price=17.50, discount_pct=27.1),
        ],
    ),
    IngredientSKU(
        sku_id="ING-OAT-MILK",
        name="Barista Oat Milk",
        unit="L",
        pack_size=12.0,
        shelf_life_days=14,
        base_unit_price=4.20,
        discount_tiers=[
            DiscountTier(min_quantity=60.0, unit_price=3.78, discount_pct=10.0),
            DiscountTier(min_quantity=150.0, unit_price=3.36, discount_pct=20.0),
            DiscountTier(min_quantity=300.0, unit_price=3.05, discount_pct=27.4),
        ],
    ),
    IngredientSKU(
        sku_id="ING-WHOLE-MILK",
        name="Fresh Whole Milk",
        unit="L",
        pack_size=10.0,
        shelf_life_days=7,
        base_unit_price=1.85,
        discount_tiers=[
            DiscountTier(min_quantity=100.0, unit_price=1.67, discount_pct=9.7),
            DiscountTier(min_quantity=250.0, unit_price=1.48, discount_pct=20.0),
        ],
    ),
    IngredientSKU(
        sku_id="ING-CUPS-12OZ",
        name="12oz Compostable Cups + Lids",
        unit="pcs",
        pack_size=500.0,
        shelf_life_days=365,
        base_unit_price=0.14,
        discount_tiers=[
            DiscountTier(min_quantity=2500.0, unit_price=0.12, discount_pct=14.3),
            DiscountTier(min_quantity=10000.0, unit_price=0.095, discount_pct=32.1),
        ],
    ),
    IngredientSKU(
        sku_id="ING-CROISSANT-FROZEN",
        name="Butter Croissant Dough (Bake-Off)",
        unit="pcs",
        pack_size=40.0,
        shelf_life_days=3,
        base_unit_price=0.95,
        discount_tiers=[
            DiscountTier(min_quantity=200.0, unit_price=0.84, discount_pct=11.6),
            DiscountTier(min_quantity=500.0, unit_price=0.72, discount_pct=24.2),
        ],
    ),
    IngredientSKU(
        sku_id="ING-BEEF-PATTY",
        name="Smash Beef Patties (110g)",
        unit="pcs",
        pack_size=50.0,
        shelf_life_days=5,
        base_unit_price=1.35,
        discount_tiers=[
            DiscountTier(min_quantity=250.0, unit_price=1.19, discount_pct=11.9),
            DiscountTier(min_quantity=600.0, unit_price=1.05, discount_pct=22.2),
        ],
    ),
    IngredientSKU(
        sku_id="ING-BRIOCHE-BUN",
        name="Brioche Burger Buns",
        unit="pcs",
        pack_size=48.0,
        shelf_life_days=4,
        base_unit_price=0.45,
        discount_tiers=[
            DiscountTier(min_quantity=240.0, unit_price=0.39, discount_pct=13.3),
            DiscountTier(min_quantity=600.0, unit_price=0.34, discount_pct=24.4),
        ],
    ),
    IngredientSKU(
        sku_id="ING-FRIES-FROZEN",
        name="Shoestring French Fries",
        unit="kg",
        pack_size=10.0,
        shelf_life_days=60,
        base_unit_price=3.10,
        discount_tiers=[
            DiscountTier(min_quantity=80.0, unit_price=2.75, discount_pct=11.3),
            DiscountTier(min_quantity=200.0, unit_price=2.40, discount_pct=22.6),
        ],
    ),
    IngredientSKU(
        sku_id="ING-CHEDDAR-SLICE",
        name="Aged Cheddar Slices",
        unit="pcs",
        pack_size=100.0,
        shelf_life_days=21,
        base_unit_price=0.22,
        discount_tiers=[
            DiscountTier(min_quantity=500.0, unit_price=0.19, discount_pct=13.6),
            DiscountTier(min_quantity=1500.0, unit_price=0.16, discount_pct=27.3),
        ],
    ),
    IngredientSKU(
        sku_id="ING-TAKEOUT-BAG",
        name="Kraft Takeout Bags",
        unit="pcs",
        pack_size=250.0,
        shelf_life_days=365,
        base_unit_price=0.11,
        discount_tiers=[
            DiscountTier(min_quantity=1500.0, unit_price=0.09, discount_pct=18.2),
            DiscountTier(min_quantity=5000.0, unit_price=0.075, discount_pct=31.8),
        ],
    ),
]

SKU_MAP: Dict[str, IngredientSKU] = {sku.sku_id: sku for sku in STANDARD_SKUS}


SAMPLE_SHOPS: List[ShopProfile] = [
    ShopProfile(
        shop_id="shop_bean_01",
        name="Morning Roast Cafe",
        business_type=BusinessType.COFFEE_SHOP,
        neighborhood="Downtown",
        latitude=40.7128,
        longitude=-74.0060,
        whatsapp_number="+15550100001",
        menu=[
            MenuItem(
                item_id="ITEM-ICED-OAT-LATTE",
                name="Iced Oat Latte",
                selling_price=5.75,
                margin_pct=0.72,
                recipe=[
                    RecipeComponent(sku_id="ING-ARABICA-BEANS", quantity_per_item=0.018),
                    RecipeComponent(sku_id="ING-OAT-MILK", quantity_per_item=0.24),
                    RecipeComponent(sku_id="ING-CUPS-12OZ", quantity_per_item=1.0),
                ],
            ),
            MenuItem(
                item_id="ITEM-FLAT-WHITE",
                name="Flat White",
                selling_price=4.75,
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
                selling_price=3.95,
                margin_pct=0.68,
                recipe=[
                    RecipeComponent(sku_id="ING-CROISSANT-FROZEN", quantity_per_item=1.0),
                    RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
                ],
            ),
        ],
        inventory=[
            InventoryItem(sku_id="ING-ARABICA-BEANS", quantity_on_hand=14.0),
            InventoryItem(sku_id="ING-OAT-MILK", quantity_on_hand=18.0),
            InventoryItem(sku_id="ING-WHOLE-MILK", quantity_on_hand=25.0),
            InventoryItem(sku_id="ING-CUPS-12OZ", quantity_on_hand=650.0),
            InventoryItem(sku_id="ING-CROISSANT-FROZEN", quantity_on_hand=45.0),
            InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=300.0),
        ],
    ),
    ShopProfile(
        shop_id="shop_burger_01",
        name="Smash & Dash",
        business_type=BusinessType.FAST_FOOD,
        neighborhood="Downtown",
        latitude=40.7145,
        longitude=-74.0042,
        whatsapp_number="+15550100002",
        menu=[
            MenuItem(
                item_id="ITEM-SMASH-BURGER",
                name="Double Smash Burger",
                selling_price=11.50,
                margin_pct=0.62,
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
                selling_price=4.25,
                margin_pct=0.78,
                recipe=[
                    RecipeComponent(sku_id="ING-FRIES-FROZEN", quantity_per_item=0.22),
                    RecipeComponent(sku_id="ING-TAKEOUT-BAG", quantity_per_item=0.5),
                ],
            ),
        ],
        inventory=[
            InventoryItem(sku_id="ING-BEEF-PATTY", quantity_on_hand=90.0),
            InventoryItem(sku_id="ING-BRIOCHE-BUN", quantity_on_hand=60.0),
            InventoryItem(sku_id="ING-CHEDDAR-SLICE", quantity_on_hand=220.0),
            InventoryItem(sku_id="ING-FRIES-FROZEN", quantity_on_hand=25.0),
            InventoryItem(sku_id="ING-TAKEOUT-BAG", quantity_on_hand=180.0),
        ],
    ),
]
