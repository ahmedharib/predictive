"""Generate pitch-ready 300 DPI evaluation and insight charts in ml/plots/.

Outputs:
    - ml/plots/1_model_comparison.png
    - ml/plots/2_actual_vs_predicted.png
    - ml/plots/3_weather_sensitivity.png
    - ml/plots/4_feature_importance.png

Run with:
    python -m ml.visualize
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from ml.predictor import predict_shop
from ml.train import (
    METRICS_PATH,
    SALES_HISTORY_PATH,
    SHOPS_SEED_PATH,
    VAL_DAYS,
    build_training_dataframe,
    create_fallback_regressor,
    create_tabicl_regressor,
    encode_features,
)
from shared.catalog import SAMPLE_SHOPS

PLOTS_DIR = Path(__file__).resolve().parent / "plots"

# Cohesive pitch palette
COLOR_TABICL = "#1D4ED8"     # Deep Royal Blue
COLOR_LGBM = "#94A3B8"       # Slate Gray
COLOR_ACTUAL = "#0F172A"     # Charcoal
COLOR_COLD = "#3B82F6"       # Cool Blue
COLOR_HOT = "#F97316"        # Warm Amber/Orange
COLOR_ACCENT = "#0EA5E9"     # Sky Blue
COLOR_WEATHER = "#F59E0B"    # Highlight Amber
COLOR_GRID = "#E2E8F0"

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "rolling_mean_7d": "7-Day Rolling Mean (rolling_mean_7d)",
    "lag_7_units": "Same-Day Last Week (lag_7_units)",
    "day_of_week": "Day of Week (day_of_week)",
    "temp_c": "Temperature °C (temp_c)",
    "selling_price": "Menu Selling Price (selling_price)",
    "lag_1_units": "Yesterday's Units (lag_1_units)",
    "is_rainy": "Rain Indicator (is_rainy)",
    "business_type_coffee_shop": "Coffee Shop Type (business_type_coffee_shop)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.9)
    ax.set_axisbelow(True)


def plot_model_comparison(metrics: Dict[str, Any], out_path: Path) -> None:
    """1. Side-by-side TabICLv2 vs. LightGBM validation MAE and MAPE comparison."""
    models = ["TabICLv2\n(TabICLRegressor)", "LightGBM\n(LGBMRegressor)"]
    maes = [float(metrics["tabicl_v2_mae"]), float(metrics["lightgbm_mae"])]
    mapes = [float(metrics["tabicl_v2_mape"]), float(metrics["lightgbm_mape"])]
    colors = [COLOR_TABICL, COLOR_LGBM]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.4), constrained_layout=True)

    # Panel A: MAE
    bars1 = ax1.bar(models, maes, color=colors, width=0.52, edgecolor="none", zorder=3)
    _clean_axes(ax1)
    ax1.set_title("Validation MAE (Lower is Better)", pad=12)
    ax1.set_ylabel("Mean Absolute Error (units / day)")
    ax1.set_ylim(0, max(maes) * 1.28)
    for bar, val in zip(bars1, maes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(maes) * 0.03,
            f"{val:.2f} units",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    mae_gain = (maes[1] - maes[0]) / maes[1] * 100.0
    ax1.annotate(
        f"TabICLv2 reduces MAE by {mae_gain:.1f}%",
        xy=(0, maes[0]),
        xytext=(0.5, max(maes) * 1.16),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_TABICL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    # Panel B: MAPE
    bars2 = ax2.bar(models, mapes, color=colors, width=0.52, edgecolor="none", zorder=3)
    _clean_axes(ax2)
    ax2.set_title("Validation MAPE (Lower is Better)", pad=12)
    ax2.set_ylabel("Mean Absolute Percentage Error (%)")
    ax2.set_ylim(0, max(mapes) * 1.28)
    for bar, val in zip(bars2, mapes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(mapes) * 0.03,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    mape_gain = (mapes[1] - mapes[0]) / mapes[1] * 100.0
    ax2.annotate(
        f"TabICLv2 reduces MAPE by {mape_gain:.1f}%",
        xy=(0, mapes[0]),
        xytext=(0.5, max(mapes) * 1.16),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_TABICL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    fig.suptitle(
        f"14-Day Holdout Benchmark ({metrics['val_start_date']} to {metrics['val_end_date']}, n={metrics['val_rows']} rows)",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(out_path: Path) -> None:
    """2. 14-day validation time-series: Actual vs. TabICLv2 Predicted for shop_bean_01."""
    sales_df = pd.read_csv(SALES_HISTORY_PATH)
    with SHOPS_SEED_PATH.open("r", encoding="utf-8") as f:
        shops_data = json.load(f)

    feat_df = build_training_dataframe(sales_df, shops_data)
    unique_dates = sorted(feat_df["sale_date"].unique())
    val_cutoff = unique_dates[-VAL_DAYS]

    train_df = feat_df[feat_df["sale_date"] < val_cutoff].copy()
    val_df = feat_df[feat_df["sale_date"] >= val_cutoff].copy()

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train = encode_features(train_df, encoder, fit=True)
    y_train = train_df["units_sold"].astype(float).values
    X_val = encode_features(val_df, encoder, fit=False)

    try:
        model = create_tabicl_regressor()
        model.fit(X_train, y_train)
        model_label = "TabICLv2 Predicted"
    except Exception:
        model, fallback_name = create_fallback_regressor()
        model.fit(X_train, y_train)
        model_label = f"{fallback_name} Predicted"

    val_df["predicted_units"] = np.maximum(0.0, model.predict(X_val))

    bean_val = val_df[val_df["shop_id"] == "shop_bean_01"].copy()
    items = [
        ("ITEM-ICED-OAT-LATTE", "Iced Oat Latte"),
        ("ITEM-FLAT-WHITE", "Flat White"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, constrained_layout=True)

    for ax, (item_id, item_label) in zip(axes, items):
        sub = bean_val[bean_val["item_id"] == item_id].sort_values("sale_date")
        dates = pd.to_datetime(sub["sale_date"])
        actual = sub["units_sold"].values
        pred = sub["predicted_units"].values
        item_mae = float(np.mean(np.abs(actual - pred)))

        # Subtle shading on weekends (Sat/Sun)
        for dt_val in dates:
            if dt_val.weekday() >= 5:
                ax.axvspan(
                    dt_val - pd.Timedelta(hours=10),
                    dt_val + pd.Timedelta(hours=10),
                    color="#F1F5F9",
                    alpha=0.85,
                    zorder=0,
                )

        ax.plot(
            dates,
            actual,
            marker="o",
            markersize=6,
            linewidth=2.3,
            color=COLOR_ACTUAL,
            label="Actual Sales",
            zorder=4,
        )
        ax.plot(
            dates,
            pred,
            marker="s",
            markersize=5.5,
            linewidth=2.2,
            linestyle="--",
            color=COLOR_TABICL,
            label=model_label,
            zorder=5,
        )

        # Annotate rainy validation days subtly at top
        y_min = min(actual.min(), pred.min())
        y_max = max(actual.max(), pred.max())
        pad = max(4.0, (y_max - y_min) * 0.25)
        ax.set_ylim(max(0, y_min - pad * 0.6), y_max + pad * 1.1)

        for dt_val, act_val, pred_val, is_rain in zip(dates, actual, pred, sub["is_rainy"].values):
            if int(is_rain) == 1:
                anchor_y = max(float(act_val), float(pred_val))
                ax.annotate(
                    "Rain",
                    xy=(dt_val, anchor_y),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color="#0369A1",
                    fontweight="bold",
                )

        _clean_axes(ax)
        ax.set_title(f"{item_label}  (14-Day MAE: {item_mae:.2f} units/day)", loc="left", pad=8)
        ax.set_ylabel("Units Sold")
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=30, ha="right")
    axes[-1].set_xlabel("Validation Date (Shaded = Weekend)")

    fig.suptitle(
        "Morning Roast Cafe (shop_bean_01) — Actual vs. TabICLv2 Predicted Sales",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_weather_sensitivity(out_path: Path) -> None:
    """3. Grouped bar chart of predict_shop() on shop_bean_01: 8C Rain vs. 33C Clear."""
    bean_shop = next(s for s in SAMPLE_SHOPS if s.shop_id == "shop_bean_01")

    cold_rain = [{"date": "2026-12-13", "temp_c": 8.0, "is_rainy": True}]
    hot_clear = [{"date": "2026-12-13", "temp_c": 33.0, "is_rainy": False}]

    res_cold = predict_shop(bean_shop, horizon_days=1, weather_forecast=cold_rain)
    res_hot = predict_shop(bean_shop, horizon_days=1, weather_forecast=hot_clear)

    cold_map = {f.item_id: f.predicted_units for f in res_cold.item_forecasts}
    hot_map = {f.item_id: f.predicted_units for f in res_hot.item_forecasts}

    items = [
        ("ITEM-ICED-OAT-LATTE", "Iced Oat Latte\n(Cold Drink)"),
        ("ITEM-FLAT-WHITE", "Flat White\n(Hot Espresso)"),
        ("ITEM-CROISSANT", "Butter Croissant\n(Pastry)"),
    ]
    labels = [lbl for _, lbl in items]
    cold_vals = [cold_map[iid] for iid, _ in items]
    hot_vals = [hot_map[iid] for iid, _ in items]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.2, 5.6), constrained_layout=True)
    bars_cold = ax.bar(
        x - width / 2,
        cold_vals,
        width,
        label="Cold & Rainy (8°C, Rain)",
        color=COLOR_COLD,
        zorder=3,
    )
    bars_hot = ax.bar(
        x + width / 2,
        hot_vals,
        width,
        label="Hot & Sunny (33°C, Clear)",
        color=COLOR_HOT,
        zorder=3,
    )

    _clean_axes(ax)
    max_y = max(max(cold_vals), max(hot_vals))
    ax.set_ylim(0, max_y * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("Predicted Daily Units Sold")
    ax.set_title(
        "Weather Sensitivity Forecast — Morning Roast Cafe (shop_bean_01)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)

    for bar, val in zip(bars_cold, cold_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_y * 0.02,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1E3A8A",
        )
    for idx, (bar, val_hot, val_cold) in enumerate(zip(bars_hot, hot_vals, cold_vals)):
        pct = (val_hot - val_cold) / max(1, val_cold) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val_hot + max_y * 0.02,
            f"{val_hot} ({pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#9A3412",
        )

    # Highlight iced share shift in an unobtrusive callout box
    iced_share_cold = cold_vals[0] / max(1, cold_vals[0] + cold_vals[1]) * 100.0
    iced_share_hot = hot_vals[0] / max(1, hot_vals[0] + hot_vals[1]) * 100.0
    ax.text(
        0.02,
        0.94,
        f"Iced vs. Hot Espresso Mix:\n8°C Rain: {iced_share_cold:.0f}% Iced  ->  33°C Clear: {iced_share_hot:.0f}% Iced",
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(metrics: Dict[str, Any], out_path: Path) -> None:
    """4. Horizontal bar chart of the top 8 LightGBM feature importances."""
    importances: Dict[str, float] = metrics.get("feature_importances", {})
    top8 = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:8]
    # Reverse so highest importance appears at the top
    top8 = list(reversed(top8))

    labels = [FEATURE_DISPLAY_NAMES.get(k, k) for k, _ in top8]
    values = [float(v) for _, v in top8]

    # Highlight weather & calendar features distinctly from lag features
    bar_colors = [
        COLOR_WEATHER if k in ("temp_c", "is_rainy") else (COLOR_ACCENT if k == "day_of_week" else COLOR_TABICL)
        for k, _ in top8
    ]

    fig, ax = plt.subplots(figsize=(10.8, 5.6), constrained_layout=True)
    bars = ax.barh(labels, values, color=bar_colors, height=0.62, zorder=3)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.9)
    ax.set_axisbelow(True)

    max_v = max(values) if values else 1.0
    ax.set_xlim(0, max_v * 1.16)
    ax.set_xlabel("LightGBM Split Importance Score")
    ax.set_title(
        "Top 8 Demand Forecasting Drivers (LightGBM Feature Importance)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    for bar, val in zip(bars, values):
        ax.text(
            val + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )

    # Compact legend explaining color coding
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=COLOR_TABICL, label="Sales History / Price / Category"),
        Patch(facecolor=COLOR_ACCENT, label="Day-of-Week Seasonality"),
        Patch(facecolor=COLOR_WEATHER, label="Weather Signals (temp_c, is_rainy)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> List[Path]:
    """Generate all 4 pitch-ready plots into ml/plots/ and return saved paths."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()

    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    outputs = [
        PLOTS_DIR / "1_model_comparison.png",
        PLOTS_DIR / "2_actual_vs_predicted.png",
        PLOTS_DIR / "3_weather_sensitivity.png",
        PLOTS_DIR / "4_feature_importance.png",
    ]

    plot_model_comparison(metrics, outputs[0])
    plot_actual_vs_predicted(outputs[1])
    plot_weather_sensitivity(outputs[2])
    plot_feature_importance(metrics, outputs[3])
    return outputs


def main() -> None:
    paths = generate_all_plots()
    for p in paths:
        print(f"Saved plot -> {p}")


if __name__ == "__main__":
    main()
