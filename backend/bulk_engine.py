"""Multi-shop bulk-order pooling with supplier tier pricing.

Privacy rule: offers only expose aggregate shop count and pooled quantity,
never which neighbour ordered how much.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional, Set, Tuple

from backend import db
from backend.forecaster import run_forecast
from shared.catalog import SKU_MAP
from shared.contracts import BulkPoolJoinResponse, BulkPoolOffer, IngredientSKU, PoolStatus, ShopProfile

log = logging.getLogger(__name__)

POOL_HORIZON_DAYS = 7  # pools buy a week of stock
MIN_SHOPS_FOR_POOL = 2
MAX_JOIN_QTY = 1_000_000.0  # sanity cap; also keeps Decimal quantize in range


def _d(x: float) -> Decimal:
    return Decimal(str(x))


def money(x) -> float:
    return float(_d(x).quantize(Decimal("0.01"), ROUND_HALF_UP))


def qty(x: float) -> float:
    # Kill float drift (e.g. 149.99999) before comparing against tier thresholds.
    return float(_d(x).quantize(Decimal("0.001"), ROUND_HALF_UP))


def price_str(price: float) -> str:
    # Sub-cent tiers exist (cups at $0.095); never round them to $0.10 in merchant text.
    return f"${price:.2f}" if money(price) == price else f"${price:.3f}"


def savings(base_price: float, unit_price: float, quantity: float) -> float:
    return money((_d(base_price) - _d(unit_price)) * _d(quantity))


def tier_price(sku: IngredientSKU, qty: float) -> Tuple[float, Optional[float], Optional[float]]:
    """(unit price at qty, next tier min qty, next tier price)."""
    price = sku.base_unit_price
    for tier in sorted(sku.discount_tiers, key=lambda t: t.min_quantity):
        if qty < tier.min_quantity:
            return price, tier.min_quantity, tier.unit_price
        price = tier.unit_price
    return price, None, None


def _pool_window() -> Tuple[date, datetime]:
    # Night brief goes out at 21:00; shops have until noon tomorrow, delivery the day after.
    delivery = db.today() + timedelta(days=2)
    return delivery, datetime.combine(delivery - timedelta(days=1), time(12, 0))


def _pool_id(sku_id: str, neighborhood: str, delivery: date) -> str:
    sku = sku_id.removeprefix("ING-").lower().replace("-", "_")
    return f"pool_{sku}_{neighborhood.lower().replace(' ', '_')}_{delivery:%Y%m%d}"


def ensure_pool(sku_id: str, neighborhood: str) -> str:
    """Create the open pool for this (sku, neighbourhood, delivery) if it doesn't exist yet."""
    delivery, cutoff = _pool_window()
    pool_id = _pool_id(sku_id, neighborhood, delivery)
    with db.connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO bulk_pools VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (pool_id, sku_id, neighborhood, delivery.isoformat(), cutoff.isoformat(timespec="seconds"),
             PoolStatus.OPEN.value, SKU_MAP[sku_id].base_unit_price),
        )
    return pool_id


def _lock_expired_pools() -> None:
    with db.connect() as conn:
        conn.execute("UPDATE bulk_pools SET status = ? WHERE status = ? AND cutoff_time <= ?",
                     (PoolStatus.LOCKED.value, PoolStatus.OPEN.value, db.now_iso()))


def generate_or_refresh_pools() -> List[str]:
    """Forecast every shop; open a pool wherever >= 2 shops in a neighbourhood need the same SKU."""
    _lock_expired_pools()
    needs: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for shop in db.list_shops():
        try:
            recs = run_forecast(shop, POOL_HORIZON_DAYS).order_recommendations
        except Exception:  # one bad shop/model call must not block every neighbourhood's pools
            log.exception("Forecast failed for %s; skipped in pool refresh", shop.shop_id)
            continue
        for rec in recs:
            if rec.recommended_order_qty > 0 and rec.sku_id in SKU_MAP:
                needs[(shop.neighborhood, rec.sku_id)].add(shop.shop_id)
    return [ensure_pool(sku_id, hood) for (hood, sku_id), shops in needs.items()
            if len(shops) >= MIN_SHOPS_FOR_POOL]


def _recalculate(conn, pool_id: str, sku: IngredientSKU) -> Tuple[int, float, float]:
    count, total = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(requested_qty), 0) FROM pool_participants WHERE pool_id = ?", (pool_id,)
    ).fetchone()
    total = qty(total)
    price = tier_price(sku, total)[0]
    conn.execute("UPDATE bulk_pools SET total_pooled_qty = ?, current_unit_price = ? WHERE pool_id = ?",
                 (total, price, pool_id))
    return count, total, price


def join_pool(pool_id: str, shop_id: str, quantity: float) -> BulkPoolJoinResponse:
    """Set this shop's quantity in the pool (re-joining replaces it) and reprice the pool.
    Raises LookupError (unknown pool/shop) or ValueError (closed pool, wrong neighbourhood)."""
    if not math.isfinite(quantity) or not 0 < quantity <= MAX_JOIN_QTY:
        raise ValueError(f"quantity must be a number between 0 and {MAX_JOIN_QTY:g}")
    quantity = qty(quantity)
    if quantity <= 0:
        raise ValueError("quantity rounds to zero")
    _lock_expired_pools()
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")  # check + upsert + reprice as one atomic write
        pool = conn.execute("SELECT * FROM bulk_pools WHERE pool_id = ?", (pool_id,)).fetchone()
        if not pool:
            raise LookupError(f"Pool '{pool_id}' not found")
        shop = conn.execute("SELECT neighborhood, menu_json FROM shops WHERE shop_id = ?", (shop_id,)).fetchone()
        if not shop:
            raise LookupError(f"Shop '{shop_id}' not found")
        if pool["status"] != PoolStatus.OPEN.value or pool["cutoff_time"] <= db.now_iso():
            raise ValueError(f"Pool '{pool_id}' is closed (cutoff {pool['cutoff_time']}), no longer accepting orders")
        if pool["sku_id"] not in SKU_MAP:
            raise ValueError(f"Pool '{pool_id}' has unknown sku_id '{pool['sku_id']}'")
        if shop["neighborhood"] != pool["neighborhood"]:
            raise ValueError(f"Pool '{pool_id}' is for {pool['neighborhood']} shops only")
        if not any(c.sku_id == pool["sku_id"] for item in db.MENU.validate_json(shop["menu_json"]) for c in item.recipe):
            raise ValueError(f"{pool['sku_id']} is not used in any of {shop_id}'s menu recipes")

        conn.execute(
            """INSERT INTO pool_participants VALUES (?, ?, ?, ?)
               ON CONFLICT(pool_id, shop_id) DO UPDATE SET requested_qty = excluded.requested_qty""",
            (pool_id, shop_id, quantity, db.now_iso()),
        )
        sku = SKU_MAP[pool["sku_id"]]
        count, total, price = _recalculate(conn, pool_id, sku)

    shop_savings = savings(sku.base_unit_price, price, quantity)
    pool_savings = savings(sku.base_unit_price, price, total)
    return BulkPoolJoinResponse(
        pool_id=pool_id,
        shop_id=shop_id,
        joined=True,
        new_participating_shop_count=count,
        new_total_pooled_qty=total,
        new_unit_price=price,
        shop_savings=shop_savings,
        message=(f"Your commitment in the {sku.name} pool is now {quantity:g}{sku.unit}. "
                 f"{count} shops, {total:g}{sku.unit} pooled. Price {price_str(sku.base_unit_price)} -> {price_str(price)}/{sku.unit}. "
                 f"You save ${shop_savings:.2f}; the pool saves ${pool_savings:.2f} in total."),
    )


def offers_for_shop(shop: ShopProfile) -> List[BulkPoolOffer]:
    """Open pools in the shop's neighbourhood for SKUs on its menu, priced for this shop."""
    _lock_expired_pools()
    menu_skus = {c.sku_id for item in shop.menu for c in item.recipe}
    with db.connect() as conn:
        conn.execute("BEGIN")  # one consistent snapshot across the three reads
        pools = conn.execute(
            "SELECT * FROM bulk_pools WHERE status = ? AND neighborhood = ? ORDER BY pool_id",
            (PoolStatus.OPEN.value, shop.neighborhood),
        ).fetchall()
        pools = [p for p in pools if p["sku_id"] in menu_skus]
        if not pools:
            return []
        counts = dict(conn.execute(
            "SELECT pool_id, COUNT(*) FROM pool_participants GROUP BY pool_id").fetchall())
        mine = dict(conn.execute(
            "SELECT pool_id, requested_qty FROM pool_participants WHERE shop_id = ?", (shop.shop_id,)).fetchall())

    suggested = {r.sku_id: r.recommended_order_qty
                 for r in run_forecast(shop, POOL_HORIZON_DAYS).order_recommendations}
    offers = []
    for p in pools:
        sku = SKU_MAP[p["sku_id"]]
        joined = p["pool_id"] in mine
        shop_qty = mine[p["pool_id"]] if joined else suggested.get(sku.sku_id, 0.0)
        # Not joined yet: quote the price the pool would hit *with* this shop's order.
        price_for_shop = p["current_unit_price"] if joined else tier_price(sku, p["total_pooled_qty"] + shop_qty)[0]
        _, next_min, next_price = tier_price(sku, p["total_pooled_qty"])
        offers.append(BulkPoolOffer(
            pool_id=p["pool_id"],
            sku_id=sku.sku_id,
            sku_name=sku.name,
            unit=sku.unit,
            neighborhood=p["neighborhood"],
            delivery_date=p["delivery_date"],
            cutoff_time=p["cutoff_time"],
            status=p["status"],
            participating_shop_count=counts.get(p["pool_id"], 0),
            total_pooled_qty=p["total_pooled_qty"],
            solo_unit_price=sku.base_unit_price,
            current_pooled_unit_price=p["current_unit_price"],
            next_tier_min_qty=next_min,
            next_tier_unit_price=next_price,
            shop_requested_qty=shop_qty,
            shop_has_joined=joined,
            estimated_shop_savings=savings(sku.base_unit_price, price_for_shop, shop_qty),
        ))
    return offers
