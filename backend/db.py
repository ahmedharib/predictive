"""SQLite storage for shops, inventory and bulk pools (stdlib sqlite3, zero setup)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
import math
from datetime import date, datetime
from pathlib import Path
from typing import Iterator, List, Optional, Tuple
from zoneinfo import ZoneInfo

from pydantic import TypeAdapter

from shared.catalog import SAMPLE_SHOPS
from shared.contracts import InventoryItem, MenuItem, ShopProfile

APP_TZ = ZoneInfo(os.getenv("APP_TIMEZONE", "Europe/Istanbul"))
DB_PATH = os.getenv("BACKEND_DB_PATH", str(Path(__file__).with_name("app.db")))

SCHEMA = """
CREATE TABLE IF NOT EXISTS shops (
    shop_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    business_type TEXT NOT NULL,
    neighborhood TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    whatsapp_number TEXT NOT NULL,
    menu_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory (
    shop_id TEXT NOT NULL REFERENCES shops(shop_id),
    sku_id TEXT NOT NULL,
    quantity_on_hand REAL NOT NULL,
    nearest_expiry_date TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (shop_id, sku_id)
);
CREATE TABLE IF NOT EXISTS bulk_pools (
    pool_id TEXT PRIMARY KEY,
    sku_id TEXT NOT NULL,
    neighborhood TEXT NOT NULL,
    delivery_date TEXT NOT NULL,
    cutoff_time TEXT NOT NULL,
    status TEXT NOT NULL,
    total_pooled_qty REAL NOT NULL DEFAULT 0,
    current_unit_price REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS pool_participants (
    pool_id TEXT NOT NULL REFERENCES bulk_pools(pool_id),
    shop_id TEXT NOT NULL REFERENCES shops(shop_id),
    requested_qty REAL NOT NULL,
    joined_at TEXT NOT NULL,
    PRIMARY KEY (pool_id, shop_id)
);
"""

MENU = TypeAdapter(List[MenuItem])


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """One short-lived connection per unit of work: safe across FastAPI threads + scheduler."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def is_empty() -> bool:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM shops").fetchone()[0] == 0


def now() -> datetime:
    """Naive local time in APP_TZ; every stored timestamp uses this clock."""
    return datetime.now(APP_TZ).replace(tzinfo=None)


def today() -> date:
    return now().date()


def now_iso() -> str:
    return now().isoformat(timespec="seconds")


# ---------- shops & inventory ----------

def insert_shop(shop: ShopProfile, conn: Optional[sqlite3.Connection] = None) -> None:
    """Raises sqlite3.IntegrityError if shop_id already exists."""
    if conn is None:
        with connect() as c:
            return insert_shop(shop, c)
    conn.execute(
        "INSERT INTO shops VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            shop.shop_id, shop.name, shop.business_type.value, shop.neighborhood,
            shop.latitude, shop.longitude, shop.whatsapp_number,
            MENU.dump_json(shop.menu).decode(),
        ),
    )
    conn.executemany(
        "INSERT INTO inventory VALUES (?, ?, ?, ?, ?)",
        [
            (
                shop.shop_id, inv.sku_id, inv.quantity_on_hand,
                inv.nearest_expiry_date.isoformat() if inv.nearest_expiry_date else None,
                inv.updated_at.isoformat(timespec="seconds"),
            )
            for inv in shop.inventory
        ],
    )


def _row_to_shop(conn: sqlite3.Connection, row: sqlite3.Row) -> ShopProfile:
    inv_rows = conn.execute(
        "SELECT * FROM inventory WHERE shop_id = ? ORDER BY sku_id", (row["shop_id"],)
    ).fetchall()
    return ShopProfile(
        shop_id=row["shop_id"],
        name=row["name"],
        business_type=row["business_type"],
        neighborhood=row["neighborhood"],
        latitude=row["lat"],
        longitude=row["lng"],
        whatsapp_number=row["whatsapp_number"],
        menu=MENU.validate_json(row["menu_json"]),
        inventory=[
            InventoryItem(
                sku_id=r["sku_id"],
                quantity_on_hand=r["quantity_on_hand"],
                nearest_expiry_date=r["nearest_expiry_date"],
                updated_at=r["updated_at"],
            )
            for r in inv_rows
        ],
    )


def get_shop(shop_id: str) -> Optional[ShopProfile]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM shops WHERE shop_id = ?", (shop_id,)).fetchone()
        return _row_to_shop(conn, row) if row else None


def list_shops() -> List[ShopProfile]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM shops ORDER BY shop_id").fetchall()
        return [_row_to_shop(conn, r) for r in rows]


def adjust_inventory(shop_id: str, sku_id: str, delta: float) -> Tuple[float, float]:
    """Apply delta atomically, creating the row on first delivery. Returns (previous, new).
    Raises ValueError for non-finite deltas or if stock would go negative."""
    if not math.isfinite(delta):
        raise ValueError("delta_qty must be a finite number")
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT quantity_on_hand FROM inventory WHERE shop_id = ? AND sku_id = ?", (shop_id, sku_id)
        ).fetchone()
        prev = row["quantity_on_hand"] if row else 0.0
        raw = prev + delta
        if not math.isfinite(raw):
            raise ValueError("resulting quantity is out of range")
        new = round(raw, 3)
        if raw < 0:
            raise ValueError(f"Only {prev:g} of {sku_id} on hand; cannot remove {-delta:g}")
        conn.execute(
            """INSERT INTO inventory (shop_id, sku_id, quantity_on_hand, updated_at) VALUES (?, ?, ?, ?)
               ON CONFLICT(shop_id, sku_id) DO UPDATE SET quantity_on_hand = excluded.quantity_on_hand,
               updated_at = excluded.updated_at""",
            (shop_id, sku_id, new, now_iso()),
        )
        return prev, new


# ---------- demo seed ----------

def _clone(base: ShopProfile, **changes) -> ShopProfile:
    return base.model_copy(update=changes, deep=True)


_BEAN, _BURGER = SAMPLE_SHOPS
# SYNTHETIC demo data (fictional shops/numbers). Extra Downtown neighbours so bulk pools have real participants during the demo.
DEMO_NEIGHBOR_SHOPS: List[ShopProfile] = [
    _clone(_BEAN, shop_id="shop_bean_02", name="Daily Grind Coffee",
           latitude=40.7139, longitude=-74.0071, whatsapp_number="+15550100003"),
    _clone(_BEAN, shop_id="shop_bean_03", name="Oat & About",
           latitude=40.7110, longitude=-74.0035, whatsapp_number="+15550100004"),
    _clone(_BURGER, shop_id="shop_burger_02", name="Patty Wagon",
           latitude=40.7152, longitude=-74.0058, whatsapp_number="+15550100005"),
]

# Quantities neighbours already committed, so the demo shows a price drop when shop_bean_01 joins
# (oat milk: 132 L at $3.78 -> crossing 150 L unlocks $3.36).
DEMO_COMMITMENTS = {
    "shop_bean_02": {"ING-OAT-MILK": 72.0, "ING-ARABICA-BEANS": 30.0},
    "shop_bean_03": {"ING-OAT-MILK": 60.0, "ING-ARABICA-BEANS": 25.0},
    "shop_burger_02": {"ING-BEEF-PATTY": 200.0, "ING-BRIOCHE-BUN": 144.0},
}


def seed_demo_data() -> None:
    """Wipe everything and load the demo shops + pre-committed neighbour pools."""
    from backend import bulk_engine  # lazy: bulk_engine imports this module

    init_db()
    with connect() as conn:
        for table in ("pool_participants", "bulk_pools", "inventory", "shops"):
            conn.execute(f"DELETE FROM {table}")
        for shop in [*SAMPLE_SHOPS, *DEMO_NEIGHBOR_SHOPS]:
            insert_shop(shop, conn)
    for shop_id, commitments in DEMO_COMMITMENTS.items():
        for sku_id, qty in commitments.items():
            pool_id = bulk_engine.ensure_pool(sku_id, "Downtown")
            bulk_engine.join_pool(pool_id, shop_id, qty)
