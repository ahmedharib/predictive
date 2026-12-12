"""Shared Phase 1 Pydantic contracts used by ML, Backend, and WhatsApp Agent.

Every module must produce or consume these exact models so all 3 team members
can build in parallel without integration surprises.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class BusinessType(str, Enum):
    COFFEE_SHOP = "coffee_shop"
    FAST_FOOD = "fast_food"
    HYBRID = "hybrid"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PoolStatus(str, Enum):
    OPEN = "open"
    LOCKED = "locked"
    ORDERED = "ordered"
    EXPIRED = "expired"


class DiscountTier(BaseModel):
    min_quantity: float = Field(..., description="Minimum pooled units to unlock this tier")
    unit_price: float = Field(..., description="Discounted price per unit at this tier")
    discount_pct: float = Field(..., description="Percentage saved vs. base_unit_price")


class IngredientSKU(BaseModel):
    sku_id: str = Field(..., examples=["ING-OAT-MILK"])
    name: str = Field(..., examples=["Barista Oat Milk (1L)"])
    unit: str = Field(..., examples=["L", "kg", "pcs"])
    pack_size: float = Field(..., description="Smallest purchasable pack in `unit`")
    shelf_life_days: int
    base_unit_price: float
    discount_tiers: List[DiscountTier] = Field(default_factory=list)


class RecipeComponent(BaseModel):
    sku_id: str
    quantity_per_item: float = Field(..., description="Ingredient units consumed per 1 menu item sold")


class MenuItem(BaseModel):
    item_id: str
    name: str
    selling_price: float
    margin_pct: float = Field(..., ge=0.0, le=1.0)
    recipe: List[RecipeComponent]


class InventoryItem(BaseModel):
    sku_id: str
    quantity_on_hand: float
    nearest_expiry_date: Optional[date] = None
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class ShopProfile(BaseModel):
    shop_id: str
    name: str
    business_type: BusinessType
    neighborhood: str
    latitude: float
    longitude: float
    whatsapp_number: str
    menu: List[MenuItem] = Field(default_factory=list)
    inventory: List[InventoryItem] = Field(default_factory=list)


class DailySaleRecord(BaseModel):
    shop_id: str
    sale_date: date
    item_id: str
    units_sold: int
    unit_price: float
    temp_c: Optional[float] = None
    is_rainy: Optional[bool] = False
    is_weekend: Optional[bool] = False


class ForecastRequest(BaseModel):
    shop_id: str
    horizon_days: int = Field(default=1, ge=1, le=14)
    override_temp_c: Optional[float] = None
    override_is_rainy: Optional[bool] = None


class ItemSalesForecast(BaseModel):
    item_id: str
    item_name: str
    predicted_units: int
    predicted_revenue: float
    predicted_profit: float


class IngredientOrderRecommendation(BaseModel):
    sku_id: str
    sku_name: str
    unit: str
    current_stock: float
    predicted_usage: float
    safety_buffer: float
    recommended_order_qty: float
    recommended_packs: int
    estimated_solo_cost: float
    stockout_risk: RiskLevel
    stockout_note: Optional[str] = None
    expiring_soon_qty: float = 0.0
    spoilage_alert: Optional[str] = None


class ForecastResponse(BaseModel):
    shop_id: str
    shop_name: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    horizon_days: int
    weather_summary: str
    predicted_revenue: float
    predicted_cogs: float
    predicted_gross_profit: float
    predicted_waste_cost: float
    item_forecasts: List[ItemSalesForecast]
    order_recommendations: List[IngredientOrderRecommendation]
    key_insights: List[str] = Field(
        default_factory=list,
        description="Short human-readable bullets for WhatsApp morning/night digests",
    )


class BulkPoolOffer(BaseModel):
    pool_id: str
    sku_id: str
    sku_name: str
    unit: str
    neighborhood: str
    delivery_date: date
    cutoff_time: datetime
    status: PoolStatus
    participating_shop_count: int
    total_pooled_qty: float
    solo_unit_price: float
    current_pooled_unit_price: float
    next_tier_min_qty: Optional[float] = None
    next_tier_unit_price: Optional[float] = None
    shop_requested_qty: float = 0.0
    shop_has_joined: bool = False
    estimated_shop_savings: float = 0.0


class BulkPoolJoinRequest(BaseModel):
    shop_id: str
    quantity: float = Field(..., gt=0)


class BulkPoolJoinResponse(BaseModel):
    pool_id: str
    shop_id: str
    joined: bool
    new_participating_shop_count: int
    new_total_pooled_qty: float
    new_unit_price: float
    shop_savings: float
    message: str


class InventoryUpdateRequest(BaseModel):
    shop_id: str
    sku_id: str
    delta_qty: float = Field(
        ...,
        description="Positive for deliveries received, negative for waste/spoilage/manual usage",
    )
    reason: str = Field(default="manual_update", examples=["delivery", "spoilage", "audit"])


class InventoryUpdateResponse(BaseModel):
    shop_id: str
    sku_id: str
    previous_qty: float
    new_qty: float
    message: str


class BriefingPayload(BaseModel):
    shop_id: str
    brief_type: str = Field(..., examples=["morning", "night"])
    whatsapp_number: str
    message_text: str
    forecast: Optional[ForecastResponse] = None
    bulk_offers: List[BulkPoolOffer] = Field(default_factory=list)
