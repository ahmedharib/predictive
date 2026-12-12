import type {
  BackendHealth,
  BotHealth,
  BriefingPayload,
  BulkPoolOffer,
  ForecastResponse,
  ShopProfile,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(`${resp.status} ${resp.statusText}: ${detail}`);
  }
  return (await resp.json()) as T;
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  return requestJson<BackendHealth>("/api/health");
}

export async function fetchBotHealth(): Promise<BotHealth> {
  return requestJson<BotHealth>("/bot/health");
}

export async function fetchShops(): Promise<ShopProfile[]> {
  return requestJson<ShopProfile[]>("/api/shops");
}

export async function fetchBulkPools(shopId: string): Promise<BulkPoolOffer[]> {
  return requestJson<BulkPoolOffer[]>(`/api/bulk-pools/${encodeURIComponent(shopId)}`);
}

export async function fetchForecast(shopId: string, horizonDays = 1): Promise<ForecastResponse> {
  return requestJson<ForecastResponse>("/api/forecasts/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ shop_id: shopId, horizon_days: horizonDays }),
  });
}

export async function resetDemoData(): Promise<{ status: string; shops: number }> {
  return requestJson<{ status: string; shops: number }>("/api/demo/reset?confirm=true", {
    method: "POST",
  });
}

export async function triggerAndSendBrief(
  shopId: string,
  briefType: "morning" | "night",
  targetPhone: string
): Promise<{ brief: string; delivery: Record<string, unknown> }> {
  const payload = await requestJson<BriefingPayload>(
    `/api/demo/trigger-${briefType}/${encodeURIComponent(shopId)}`,
    { method: "POST" }
  );

  if (targetPhone.trim()) {
    payload.whatsapp_number = targetPhone.trim();
  }

  const delivery = await requestJson<Record<string, unknown>>("/bot/whatsapp/send-brief", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  return { brief: payload.message_text, delivery };
}
