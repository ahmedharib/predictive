"""Open-Meteo daily weather (free, no key) with a 30-min cache and offline fallback."""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from typing import Dict, List, Tuple

import httpx

from backend.db import APP_TZ, now_iso, today

log = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL_S = 30 * 60
FALLBACK_TTL_S = 5 * 60  # don't hammer a dead network, but retry soon
DEFAULT_TEMP_C = 22.0

# Surfaced in /health so the team can see at a glance if the demo is on fallback weather.
last_status: Dict[str, str] = {"source": "none", "detail": "no request yet", "at": ""}

_cache: Dict[tuple, Tuple[float, List[dict]]] = {}


def _fallback(horizon_days: int, start_offset: int) -> List[dict]:
    start = today() + timedelta(days=start_offset)
    return [
        {"date": (start + timedelta(days=i)).isoformat(), "temp_c": DEFAULT_TEMP_C, "is_rainy": False}
        for i in range(horizon_days)
    ]


def get_weather(latitude: float, longitude: float, horizon_days: int = 1, start_offset: int = 1) -> List[dict]:
    """Daily forecast starting today + `start_offset` (1 = tomorrow), exactly `horizon_days` entries in the shape
    predict_shop() expects: [{"date": "2026-12-13", "temp_c": 31.0, "is_rainy": False}, ...]."""
    key = (round(latitude, 2), round(longitude, 2), horizon_days, start_offset, today())  # new day -> new "tomorrow"
    hit = _cache.get(key)
    if hit and hit[0] > time.time():
        return hit[1]

    try:
        resp = httpx.get(
            OPEN_METEO_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "daily": "temperature_2m_max,precipitation_sum",
                "timezone": str(APP_TZ),  # same calendar as the app, whatever the shop's coordinates
                "forecast_days": horizon_days + start_offset + 1,
            },
            timeout=5.0,
        )
        resp.raise_for_status()
        daily = resp.json()["daily"]
        days = [
            {
                "date": d,
                "temp_c": float(t) if t is not None else DEFAULT_TEMP_C,
                "is_rainy": (p or 0.0) > 1.0,
            }
            for d, t, p in zip(daily["time"], daily["temperature_2m_max"], daily["precipitation_sum"])
        ]
        start = (today() + timedelta(days=start_offset)).isoformat()
        days = [d for d in days if d["date"] >= start][:horizon_days]
        if len(days) != horizon_days:
            raise ValueError(f"expected {horizon_days} days, got {len(days)}")
        _cache[key] = (time.time() + CACHE_TTL_S, days)
        last_status.update(source="open-meteo", detail=f"{days[0]['date']}..{days[-1]['date']}", at=now_iso())
        return days
    except Exception as exc:  # venue Wi-Fi drops must never break a forecast
        log.warning("Open-Meteo unavailable (%s); using default weather", exc)
        days = _fallback(horizon_days, start_offset)
        last_status.update(source="fallback", detail=f"{type(exc).__name__}: {exc}"[:200], at=now_iso())
        _cache[key] = (time.time() + FALLBACK_TTL_S, days)
        return days
