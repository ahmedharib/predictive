"""Person 3 Step 3: Concise WhatsApp formatting templates for Morning & Night briefings."""

from __future__ import annotations

from typing import List

from shared.contracts import BulkPoolOffer, ForecastResponse, RiskLevel


def format_morning_brief(forecast: ForecastResponse) -> str:
    """Format a scannable WhatsApp Morning Brief (< 120 words)."""
    high_risks = [
        r for r in forecast.order_recommendations if r.stockout_risk == RiskLevel.HIGH
    ]
    spoilage_alerts = [
        r.spoilage_alert for r in forecast.order_recommendations if r.spoilage_alert
    ]

    alert_lines: List[str] = []
    for r in high_risks[:2]:
        alert_lines.append(
            f"• *Stockout risk:* {r.sku_name} ({r.current_stock:.0f}{r.unit} left vs {r.predicted_usage:.1f}{r.unit} needed)"
        )
    for note in spoilage_alerts[:1]:
        alert_lines.append(f"• *Spoilage alert:* {note}")

    if not alert_lines:
        alert_lines.append("• All ingredient buffers look healthy for today.")

    insight_line = f"\n_{forecast.key_insights[0]}_" if forecast.key_insights else ""

    return (
        f"*Good morning, {forecast.shop_name}!*\n"
        f"Weather: {forecast.weather_summary}\n"
        f"Today's Forecast: *${forecast.predicted_revenue:,.0f}* revenue | *${forecast.predicted_gross_profit:,.0f}* gross profit\n\n"
        f"*Urgent Alerts:*\n"
        + "\n".join(alert_lines)
        + f"{insight_line}\n\n"
        f"Reply with any question (e.g. _'What about next week?'_)."
    )


def format_night_brief(
    forecast: ForecastResponse,
    bulk_offers: List[BulkPoolOffer],
) -> str:
    """Format a scannable WhatsApp Night Order & Bulk-Pool Brief."""
    orders = [r for r in forecast.order_recommendations if r.recommended_order_qty > 0]
    if orders:
        order_lines = "\n".join(
            f"• {r.sku_name}: *{r.recommended_order_qty:.0f}{r.unit}* ({r.recommended_packs} packs) — ${r.estimated_solo_cost:,.0f} solo"
            for r in orders[:4]
        )
    else:
        order_lines = "• No reorders needed tonight."

    pool_block = ""
    if bulk_offers:
        top = bulk_offers[0]
        next_tier_note = ""
        if top.next_tier_min_qty and top.next_tier_unit_price:
            remaining = max(0.0, top.next_tier_min_qty - top.total_pooled_qty)
            if remaining > 0:
                next_tier_note = (
                    f" ({remaining:.0f}{top.unit} more unlocks *${top.next_tier_unit_price:.2f}/{top.unit}*!)"
                )
        pool_block = (
            f"\n\n*Bulk-Buy Pool ({top.neighborhood}):*\n"
            f"*{top.participating_shop_count} nearby shops* pooling *{top.sku_name}* ({top.total_pooled_qty:.0f}{top.unit} total).\n"
            f"Solo: ${top.solo_unit_price:.2f}/{top.unit} → Pooled: *${top.current_pooled_unit_price:.2f}/{top.unit}*{next_tier_note}\n"
            f"Est. savings: *${top.estimated_shop_savings:,.2f}*\n"
            f"Reply *JOIN {top.sku_name}* to lock in this discount!"
        )

    return (
        f"*Evening Wrap-Up — {forecast.shop_name}*\n"
        f"*Tomorrow's Order List:*\n{order_lines}"
        f"{pool_block}"
    )
