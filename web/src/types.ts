export interface InventoryItem {
  sku_id: string;
  quantity_on_hand: number;
  nearest_expiry_date?: string | null;
  updated_at?: string;
}

export interface ShopProfile {
  shop_id: string;
  name: string;
  business_type: "coffee_shop" | "fast_food" | "hybrid";
  neighborhood: string;
  latitude: number;
  longitude: number;
  whatsapp_number: string;
  inventory: InventoryItem[];
}

export interface IngredientOrderRecommendation {
  sku_id: string;
  sku_name: string;
  unit: string;
  current_stock: number;
  predicted_usage: number;
  safety_buffer: number;
  recommended_order_qty: number;
  recommended_packs: number;
  estimated_solo_cost: number;
  stockout_risk: "low" | "medium" | "high";
  stockout_note?: string | null;
  spoilage_alert?: string | null;
}

export interface ForecastResponse {
  shop_id: string;
  shop_name: string;
  generated_at: string;
  horizon_days: number;
  weather_summary: string;
  predicted_revenue: number;
  predicted_cogs: number;
  predicted_gross_profit: number;
  predicted_waste_cost: number;
  order_recommendations: IngredientOrderRecommendation[];
  key_insights: string[];
}

export interface BulkPoolOffer {
  pool_id: string;
  sku_id: string;
  sku_name: string;
  unit: string;
  neighborhood: string;
  delivery_date: string;
  cutoff_time: string;
  status: "open" | "locked" | "ordered" | "expired";
  participating_shop_count: number;
  total_pooled_qty: number;
  solo_unit_price: number;
  current_pooled_unit_price: number;
  next_tier_min_qty?: number | null;
  next_tier_unit_price?: number | null;
  shop_requested_qty: number;
  shop_has_joined: boolean;
  estimated_shop_savings: number;
}

export interface BriefingPayload {
  shop_id: string;
  brief_type: "morning" | "night" | string;
  whatsapp_number: string;
  message_text: string;
  forecast?: ForecastResponse | null;
  bulk_offers: BulkPoolOffer[];
}

export interface BackendHealth {
  status: string;
  db: string;
  ml_loaded: boolean;
  predictor: string;
  scheduler: string;
  timezone: string;
}

export interface BotHealth {
  status: string;
  provider: string;
  bridge_connected?: boolean;
  bot_jid?: string;
  configured: boolean;
}
