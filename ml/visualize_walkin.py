"""Generate a pitch-ready 2-panel visualization of unseen walk-in generalization tests.

Imports and executes `predict_shop()` on the two unseen Istanbul walk-in cafés
from `ml/test_walkin.py`, saving:
    - ml/plots/5_walkin_unseen_test.png (300 DPI)

Run with:
    python -m ml.visualize_walkin
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.predictor import predict_shop
from ml.test_walkin import (
    build_beyazit_zero_history_shop,
    build_fatih_three_day_shop,
    inject_runtime_history,
)
from shared.contracts import RiskLevel

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
OUT_PATH = PLOTS_DIR / "5_walkin_unseen_test.png"

COLOR_DEMAND = "#1D4ED8"   # Deep Royal Blue
COLOR_STOCK = "#10B981"    # Emerald Green
COLOR_ORDER = "#F97316"    # Warm Orange
COLOR_COLD = "#3B82F6"     # Cool Blue
COLOR_HOT = "#EA580C"      # Hot Amber-Orange
COLOR_GRID = "#E2E8F0"

SKU_LABELS: Dict[str, str] = {
    "ING-OAT-MILK": "Barista Oat Milk\n(L)",
    "ING-CROISSANT-FROZEN": "Croissant Dough\n(pcs)",
    "ING-WHOLE-MILK": "Fresh Whole Milk\n(L)",
    "ING-ARABICA-BEANS": "Arabica Beans\n(kg)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.9)
    ax.set_axisbelow(True)


def generate_walkin_plot(out_path: Path = OUT_PATH) -> Path:
    """Run live predict_shop() on both unseen cafés and save the 2-panel 300 DPI PNG."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()

    # 1. Shop 1: Zero-History Day-1 Walk-In (Beyazit)
    beyazit_shop = build_beyazit_zero_history_shop(reference_date=date.today())
    b_res = predict_shop(beyazit_shop, horizon_days=1, weather_forecast=None)
    b_rec_map = {r.sku_id: r for r in b_res.order_recommendations}

    # Focus Panel 1 on the 4 core food/beverage SKUs so unit scales remain legible
    panel1_skus = [
        "ING-OAT-MILK",
        "ING-CROISSANT-FROZEN",
        "ING-WHOLE-MILK",
        "ING-ARABICA-BEANS",
    ]
    p1_labels = [SKU_LABELS[sid] for sid in panel1_skus]
    p1_demand = [float(b_rec_map[sid].predicted_usage) for sid in panel1_skus]
    p1_stock = [float(b_rec_map[sid].current_stock) for sid in panel1_skus]
    p1_order = [float(b_rec_map[sid].recommended_order_qty) for sid in panel1_skus]

    # 2. Shop 2: 3-Day Notebook Walk-In + Weather Flip (Fatih)
    fatih_shop = build_fatih_three_day_shop()
    manual_3day_history = {
        (fatih_shop.shop_id, "ITEM-ICED-OAT-LATTE"): [41, 49, 36],
        (fatih_shop.shop_id, "ITEM-FLAT-WHITE"): [39, 44, 35],
        (fatih_shop.shop_id, "ITEM-CROISSANT"): [28, 35, 25],
    }
    cold_rainy = [{"date": "2026-12-13", "temp_c": 8.0, "is_rainy": True}]
    hot_sunny = [{"date": "2026-12-14", "temp_c": 32.0, "is_rainy": False}]

    with inject_runtime_history(manual_3day_history):
        f_cold = predict_shop(fatih_shop, horizon_days=1, weather_forecast=cold_rainy)
        f_hot = predict_shop(fatih_shop, horizon_days=1, weather_forecast=hot_sunny)

    cold_map = {f.item_id: f for f in f_cold.item_forecasts}
    hot_map = {f.item_id: f for f in f_hot.item_forecasts}

    item_order = [f.item_id for f in f_cold.item_forecasts]
    p2_labels = [cold_map[iid].item_name.replace(" ", "\n", 1) for iid in item_order]
    p2_cold = [cold_map[iid].predicted_units for iid in item_order]
    p2_hot = [hot_map[iid].predicted_units for iid in item_order]

    # Build 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.0))
    fig.subplots_adjust(top=0.77, wspace=0.18)

    # ------------------------------------------------------------------
    # Panel 1 (Left): Inventory Optimization & Alerts (0-History Shop)
    # ------------------------------------------------------------------
    x1 = np.arange(len(p1_labels))
    w1 = 0.25
    bars_dem = ax1.bar(x1 - w1, p1_demand, w1, label="Predicted Daily Demand", color=COLOR_DEMAND, zorder=3)
    bars_stk = ax1.bar(x1, p1_stock, w1, label="Current Stock", color=COLOR_STOCK, zorder=3)
    bars_ord = ax1.bar(x1 + w1, p1_order, w1, label="Recommended Order Qty", color=COLOR_ORDER, zorder=3)

    _clean_axes(ax1)
    max_p1 = max(max(p1_demand), max(p1_stock), max(p1_order))
    ax1.set_ylim(0, max_p1 * 1.36)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(p1_labels)
    ax1.set_ylabel("Quantity (L / pcs / kg)")
    ax1.set_title("Cold-Start New Shop (0 History)\nInventory Optimization & Alerts", fontsize=11.5, pad=12)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    for bars, txt_color in ((bars_dem, "#1E3A8A"), (bars_stk, "#065F46"), (bars_ord, "#9A3412")):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.1f}" if 0 < val < 10 else f"{val:.0f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + max_p1 * 0.018,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=txt_color,
            )

    oat_rec = b_rec_map["ING-OAT-MILK"]
    crois_rec = b_rec_map["ING-CROISSANT-FROZEN"]

    if oat_rec.stockout_risk == RiskLevel.HIGH:
        ax1.annotate(
            f"HIGH Stockout Risk: Oat Milk\n({oat_rec.current_stock:.1f}L left vs {oat_rec.predicted_usage:.1f}L/day\n-> order {oat_rec.recommended_packs} pack = {oat_rec.recommended_order_qty:.0f}L)",
            xy=(0, oat_rec.current_stock + max_p1 * 0.06),
            xytext=(-0.38, max_p1 * 0.48),
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
        )

    if crois_rec.expiring_soon_qty > 0:
        ax1.annotate(
            f"Spoilage Alert: ~{crois_rec.expiring_soon_qty:.0f} Croissants\nExpiring Tomorrow (run promo bundle)",
            xy=(1 + 0.02, crois_rec.current_stock * 0.94),
            xytext=(1.45, max_p1 * 0.78),
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#92400E",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFBEB", edgecolor="#FCD34D"),
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.4),
        )

    # ------------------------------------------------------------------
    # Panel 2 (Right): Weather Sensitivity (3-Day Unseen Shop)
    # ------------------------------------------------------------------
    x2 = np.arange(len(p2_labels))
    w2 = 0.34
    bars_cold = ax2.bar(x2 - w2 / 2, p2_cold, w2, label="Cold & Rainy (8°C, Rain)", color=COLOR_COLD, zorder=3)
    bars_hot = ax2.bar(x2 + w2 / 2, p2_hot, w2, label="Hot & Sunny (32°C, Clear)", color=COLOR_HOT, zorder=3)

    _clean_axes(ax2)
    max_p2 = max(max(p2_cold), max(p2_hot))
    ax2.set_ylim(0, max_p2 * 1.32)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p2_labels)
    ax2.set_ylabel("Predicted Daily Units Sold")
    ax2.set_title("Unseen Shop Generalization\nWeather Sensitivity (8°C Rain vs. 32°C Clear)", fontsize=11.5, pad=12)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    for bar, val in zip(bars_cold, p2_cold):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_p2 * 0.02,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1E3A8A",
        )

    for bar, val_hot, val_cold in zip(bars_hot, p2_hot, p2_cold):
        pct = (val_hot - val_cold) / max(1, val_cold) * 100.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val_hot + max_p2 * 0.02,
            f"{val_hot} ({pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#9A3412",
        )

    iced_pct = (hot_map["ITEM-ICED-OAT-LATTE"].predicted_units - cold_map["ITEM-ICED-OAT-LATTE"].predicted_units) / max(
        1, cold_map["ITEM-ICED-OAT-LATTE"].predicted_units
    ) * 100.0
    flat_pct = (hot_map["ITEM-FLAT-WHITE"].predicted_units - cold_map["ITEM-FLAT-WHITE"].predicted_units) / max(
        1, cold_map["ITEM-FLAT-WHITE"].predicted_units
    ) * 100.0

    ax2.text(
        0.52,
        0.74,
        f"Weather Flip Impact (Fatih Cafe):\n"
        f"• Iced Oat Latte: {iced_pct:+.0f}% surge ({cold_map['ITEM-ICED-OAT-LATTE'].predicted_units} -> {hot_map['ITEM-ICED-OAT-LATTE'].predicted_units})\n"
        f"• Flat White: {flat_pct:+.0f}% drop ({cold_map['ITEM-FLAT-WHITE'].predicted_units} -> {hot_map['ITEM-FLAT-WHITE'].predicted_units})",
        transform=ax2.transAxes,
        va="top",
        fontsize=9,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )

    fig.suptitle(
        "Walk-In Unseen Café Verification (Beyazıt & Fatih)\n"
        "Out-of-Distribution Generalization Test on 2 Brand-New Unseen Istanbul Cafés (Zero Training History)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    saved = generate_walkin_plot()
    print(f"Saved walk-in generalization plot -> {saved}")


if __name__ == "__main__":
    main()
