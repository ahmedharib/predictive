import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Coffee,
  Moon,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Store,
  Sun,
  TrendingUp,
  Users,
} from "lucide-react";
import {
  fetchBackendHealth,
  fetchBotHealth,
  fetchBulkPools,
  fetchForecast,
  fetchShops,
  resetDemoData,
  triggerAndSendBrief,
} from "./api";
import type {
  BackendHealth,
  BotHealth,
  BulkPoolOffer,
  ForecastResponse,
  ShopProfile,
} from "./types";

const PHONE_STORAGE_KEY = "stocktogether_target_phone";

function renderWhatsAppText(text: string) {
  return text.split("\n").map((line, lineIdx) => {
    const tokens = line.split(/(\*[^*\n]+\*|_[^_\n]+_)/g);
    return (
      <div key={lineIdx} style={{ minHeight: "1.2em" }}>
        {tokens.map((tok, i) => {
          if (tok.startsWith("*") && tok.endsWith("*") && tok.length > 2) {
            return <strong key={i}>{tok.slice(1, -1)}</strong>;
          }
          if (tok.startsWith("_") && tok.endsWith("_") && tok.length > 2) {
            return <em key={i}>{tok.slice(1, -1)}</em>;
          }
          return <span key={i}>{tok}</span>;
        })}
      </div>
    );
  });
}

export default function App() {
  const [shops, setShops] = useState<ShopProfile[]>([]);
  const [activeShopId, setActiveShopId] = useState<string>(__DEFAULT_SHOP_ID__ || "shop_bean_01");
  const [targetPhone, setTargetPhone] = useState<string>(() => {
    return localStorage.getItem(PHONE_STORAGE_KEY) ?? __DEFAULT_PHONE__ ?? "";
  });
  const [pools, setPools] = useState<BulkPoolOffer[]>([]);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [botHealth, setBotHealth] = useState<BotHealth | null>(null);

  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [sendingBrief, setSendingBrief] = useState<"morning" | "night" | null>(null);
  const [resetting, setResetting] = useState<boolean>(false);
  const [lastUpdated, setLastUpdated] = useState<string>("");
  const [loadError, setLoadError] = useState<string>("");
  const [actionFeedback, setActionFeedback] = useState<{
    kind: "ok" | "err";
    text: string;
    preview?: string;
  } | null>(null);

  useEffect(() => {
    localStorage.setItem(PHONE_STORAGE_KEY, targetPhone);
  }, [targetPhone]);

  const loadAll = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const [shopList, bHealth, waHealth] = await Promise.all([
          fetchShops(),
          fetchBackendHealth().catch(() => null),
          fetchBotHealth().catch(() => null),
        ]);
        setShops(shopList);
        setBackendHealth(bHealth);
        setBotHealth(waHealth);

        const resolvedShop =
          shopList.some((s) => s.shop_id === activeShopId)
            ? activeShopId
            : shopList[0]?.shop_id ?? activeShopId;

        if (resolvedShop !== activeShopId) {
          setActiveShopId(resolvedShop);
        }

        const [poolList, fc] = await Promise.all([
          fetchBulkPools(resolvedShop),
          fetchForecast(resolvedShop, 1).catch(() => null),
        ]);
        setPools(poolList);
        setForecast(fc);
        setLoadError("");
        setLastUpdated(new Date().toLocaleTimeString());
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Failed connecting to backend (:8000)");
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [activeShopId]
  );

  useEffect(() => {
    void loadAll(false);
  }, [loadAll]);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = window.setInterval(() => {
      void loadAll(true);
    }, 5000);
    return () => window.clearInterval(id);
  }, [autoRefresh, loadAll]);

  const sortedPools = useMemo(() => {
    return [...pools].sort((a, b) => {
      if (b.participating_shop_count !== a.participating_shop_count) {
        return b.participating_shop_count - a.participating_shop_count;
      }
      return b.estimated_shop_savings - a.estimated_shop_savings;
    });
  }, [pools]);

  const highRiskCount = useMemo(() => {
    if (!forecast) return 0;
    return forecast.order_recommendations.filter((r) => r.stockout_risk === "high").length;
  }, [forecast]);

  async function handleBrief(type: "morning" | "night") {
    setSendingBrief(type);
    setActionFeedback(null);
    try {
      const out = await triggerAndSendBrief(activeShopId, type, targetPhone);
      setActionFeedback({
        kind: "ok",
        text: `${type === "morning" ? "Morning" : "Night"} Brief sent to WhatsApp!`,
        preview: out.brief,
      });
      await loadAll(true);
    } catch (err) {
      setActionFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : `Failed sending ${type} brief`,
      });
    } finally {
      setSendingBrief(null);
    }
  }

  async function handleReset() {
    setResetting(true);
    setActionFeedback(null);
    try {
      await resetDemoData();
      await loadAll(false);
      setActionFeedback({
        kind: "ok",
        text: "Demo database reset to clean starting scenario.",
      });
    } catch (err) {
      setActionFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : "Reset failed",
      });
    } finally {
      setResetting(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark">
            <Coffee size={21} />
          </div>
          <div>
            <h1 className="brand-title">StockTogether</h1>
            <p className="brand-subtitle">
              Predictive Supply &amp; Privacy-Preserving Bulk Pool Monitor
            </p>
          </div>
        </div>

        <div className="status-bar">
          <span className={`pill ${backendHealth?.ml_loaded ? "ok" : "warn"}`}>
            <span className="dot" />
            {backendHealth
              ? backendHealth.ml_loaded
                ? "ML Model Active"
                : "Heuristic Fallback"
              : "Backend Offline"}
          </span>

          <span className={`pill ${botHealth?.configured ? "ok" : "warn"}`}>
            <span className="dot" />
            {botHealth?.configured ? "WhatsApp Connected" : "WhatsApp Disconnected"}
          </span>

          {lastUpdated && (
            <span className="pill mono" title="Last sync time">
              Synced {lastUpdated}
            </span>
          )}

          <button className="btn" onClick={() => void loadAll(false)} disabled={loading}>
            <RefreshCw size={15} className={loading ? "spin" : ""} />
            Refresh
          </button>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <h2 className="section-heading">
            <Sparkles size={16} color="#1a73e8" />
            Demo Controls
          </h2>

          <div className="field">
            <label htmlFor="shop-select">Active Merchant Shop</label>
            <select
              id="shop-select"
              className="select"
              value={activeShopId}
              onChange={(e) => setActiveShopId(e.target.value)}
            >
              {shops.map((s) => (
                <option key={s.shop_id} value={s.shop_id}>
                  {s.name} ({s.shop_id})
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="target-phone">Target WhatsApp Number</label>
            <input
              id="target-phone"
              className="input mono"
              placeholder="e.g. 905524571359"
              value={targetPhone}
              onChange={(e) => setTargetPhone(e.target.value)}
            />
          </div>

          <label className="toggle-row">
            <span>Auto-refresh every 5s</span>
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
            />
          </label>

          <div className="divider" />

          <h2 className="section-heading">Send Proactive Briefings</h2>

          <button
            className="btn btn-tonal btn-full"
            onClick={() => void handleBrief("morning")}
            disabled={sendingBrief !== null}
          >
            <Sun size={16} />
            {sendingBrief === "morning" ? "Sending Morning Brief..." : "Trigger Morning Brief"}
          </button>

          <button
            className="btn btn-primary btn-full"
            onClick={() => void handleBrief("night")}
            disabled={sendingBrief !== null}
          >
            <Moon size={16} />
            {sendingBrief === "night" ? "Sending Night Brief..." : "Trigger Night Brief"}
          </button>

          <div className="divider" />

          <button
            className="btn btn-danger-soft btn-full"
            onClick={() => void handleReset()}
            disabled={resetting}
          >
            <RotateCcw size={15} className={resetting ? "spin" : ""} />
            {resetting ? "Resetting..." : "Reset Demo Data"}
          </button>

          {actionFeedback && (
            <div className={`toast ${actionFeedback.kind}`}>
              <div>{actionFeedback.text}</div>
            </div>
          )}

          {actionFeedback?.preview && (
            <div className="brief-preview">{renderWhatsAppText(actionFeedback.preview)}</div>
          )}
        </aside>

        <main className="main-area">
          {loadError && (
            <div className="toast err">
              Backend error: {loadError}. Make sure <code>backend.main:app</code> is running on port
              8000.
            </div>
          )}

          {forecast && (
            <section className="kpi-strip">
              <div className="kpi-card">
                <div className="kpi-label">Tomorrow&apos;s Predicted Revenue</div>
                <div className="kpi-value tabular">${forecast.predicted_revenue.toLocaleString()}</div>
                <div className="kpi-sub">{forecast.weather_summary}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Predicted Gross Profit</div>
                <div className="kpi-value tabular" style={{ color: "#137333" }}>
                  ${forecast.predicted_gross_profit.toLocaleString()}
                </div>
                <div className="kpi-sub">
                  COGS ${forecast.predicted_cogs.toLocaleString()}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Stockout Alerts</div>
                <div
                  className="kpi-value tabular"
                  style={{ color: highRiskCount > 0 ? "#c5221f" : "#137333" }}
                >
                  {highRiskCount > 0 ? `${highRiskCount} High Risk` : "All Healthy"}
                </div>
                <div className="kpi-sub">
                  Waste risk ${forecast.predicted_waste_cost.toFixed(2)}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Open Bulk Pools</div>
                <div className="kpi-value tabular">{sortedPools.length}</div>
                <div className="kpi-sub">
                  {sortedPools.filter((p) => p.shop_has_joined).length} joined by this shop
                </div>
              </div>
            </section>
          )}

          <div className="content-grid">
            <section>
              <div className="col-header">
                <h2 className="col-title">Live Neighborhood Bulk-Buy Pools</h2>
                <span className="pill">
                  <TrendingUp size={13} />
                  Live Tier Pricing
                </span>
              </div>

              <div className="stack">
                {sortedPools.length === 0 ? (
                  <div className="pool-card">No open bulk pools for this neighborhood yet.</div>
                ) : (
                  sortedPools.map((pool) => {
                    const targetQty = pool.next_tier_min_qty || Math.max(pool.total_pooled_qty, 1);
                    const pct = Math.min(100, (pool.total_pooled_qty / targetQty) * 100);
                    const remaining = pool.next_tier_min_qty
                      ? Math.max(0, pool.next_tier_min_qty - pool.total_pooled_qty)
                      : 0;
                    const priceDrop = pool.solo_unit_price - pool.current_pooled_unit_price;
                    const tierUnlocked =
                      Boolean(pool.next_tier_min_qty) && remaining === 0;

                    return (
                      <article
                        key={pool.pool_id}
                        className={`pool-card ${pool.shop_has_joined ? "joined" : ""}`}
                      >
                        <div className="pool-top">
                          <div>
                            <h3 className="pool-name">{pool.sku_name}</h3>
                            <div className="pool-meta">
                              <span className="mono">{pool.pool_id}</span> · Delivery{" "}
                              {pool.delivery_date}
                            </div>
                          </div>
                          {pool.shop_has_joined ? (
                            <span className="pill ok">
                              <CheckCircle2 size={13} />
                              Joined ({pool.shop_requested_qty}
                              {pool.unit})
                            </span>
                          ) : (
                            <span className="pill warn">{pool.status.toUpperCase()}</span>
                          )}
                        </div>

                        <div className="metrics-row">
                          <div className="metric-box">
                            <div className="metric-label">Participating Shops</div>
                            <div className="metric-val tabular">
                              {pool.participating_shop_count} nearby
                            </div>
                          </div>
                          <div className="metric-box">
                            <div className="metric-label">Pooled Price</div>
                            <div className="metric-val tabular">
                              ${pool.current_pooled_unit_price.toFixed(2)}/{pool.unit}
                            </div>
                            {priceDrop > 0 && (
                              <div className="metric-delta tabular">
                                -${priceDrop.toFixed(2)} vs ${pool.solo_unit_price.toFixed(2)} solo
                              </div>
                            )}
                          </div>
                          <div className="metric-box">
                            <div className="metric-label">Your Est. Savings</div>
                            <div
                              className="metric-val tabular"
                              style={{ color: pool.estimated_shop_savings > 0 ? "#137333" : undefined }}
                            >
                              ${pool.estimated_shop_savings.toFixed(2)}
                            </div>
                          </div>
                        </div>

                        <div className="progress-track">
                          <div
                            className={`progress-fill ${tierUnlocked || pool.shop_has_joined ? "unlocked" : ""}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>

                        <div className="progress-caption">
                          <span className="tabular">
                            <strong>
                              {pool.total_pooled_qty.toFixed(0)}
                              {pool.unit}
                            </strong>{" "}
                            /{" "}
                            {pool.next_tier_min_qty
                              ? `${pool.next_tier_min_qty.toFixed(0)}${pool.unit}`
                              : "Max tier"}
                          </span>
                          {pool.next_tier_min_qty && pool.next_tier_unit_price ? (
                            remaining > 0 ? (
                              <span>
                                <strong>
                                  {remaining.toFixed(0)}
                                  {pool.unit}
                                </strong>{" "}
                                more unlocks{" "}
                                <strong>
                                  ${pool.next_tier_unit_price.toFixed(2)}/{pool.unit}
                                </strong>
                              </span>
                            ) : (
                              <span style={{ color: "#137333", fontWeight: 600 }}>
                                Tier unlocked (${pool.next_tier_unit_price.toFixed(2)}/{pool.unit})!
                              </span>
                            )
                          ) : (
                            <span>Best wholesale tier active</span>
                          )}
                        </div>
                      </article>
                    );
                  })
                )}
              </div>
            </section>

            <section>
              <div className="col-header">
                <h2 className="col-title">Neighborhood Shops</h2>
                <span className="pill">
                  <Users size={13} />
                  {shops.length} active
                </span>
              </div>

              <div className="privacy-banner">
                <ShieldCheck size={16} />
                <span>
                  Aggregate privacy mode: shops never see competitors&apos; sales or order details.
                </span>
              </div>

              <div className="stack">
                {shops.map((shop) => {
                  const isActive = shop.shop_id === activeShopId;
                  return (
                    <article
                      key={shop.shop_id}
                      className={`shop-card ${isActive ? "active" : ""}`}
                    >
                      <div className="shop-head">
                        <h3 className="shop-name">
                          <Store
                            size={14}
                            style={{ verticalAlign: "-2px", marginRight: "6px" }}
                          />
                          {shop.name}
                        </h3>
                        <span className={`pill ${isActive ? "ok" : ""}`}>
                          {isActive ? "Active Demo Shop" : shop.business_type.replace("_", " ")}
                        </span>
                      </div>
                      <div className="chips">
                        {shop.inventory.slice(0, 5).map((item) => (
                          <span key={item.sku_id} className="chip mono">
                            {item.sku_id.replace("ING-", "")}: {item.quantity_on_hand}
                          </span>
                        ))}
                      </div>
                    </article>
                  );
                })}
              </div>
            </section>
          </div>
        </main>
      </div>
    </div>
  );
}
