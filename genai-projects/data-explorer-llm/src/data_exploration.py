"""Exploratory Data Analysis (EDA), IQR outlier analysis, and visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive backend so charts render reliably without a GUI window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Prevent matplotlib from treating pairs of '$' currency signs as LaTeX math.
plt.rcParams["text.parse_math"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "listings_cleaned.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CHARTS_DIR = DEFAULT_OUTPUT_DIR / "charts"
DEFAULT_SUMMARY_FILE = DEFAULT_OUTPUT_DIR / "analysis_summary.json"

# Clean, accessible color palette.
PALETTE = ["#2563EB", "#0D9488", "#F59E0B", "#DC2626", "#7C3AED"]
SLATE = "#334155"
MUTED = "#64748B"


def _round(value: float | int | np.floating | np.integer | None, digits: int = 2) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def load_cleaned_data(processed_file: Path = DEFAULT_PROCESSED_FILE) -> pd.DataFrame:
    """Load the cleaned Airbnb CSV dataset."""
    path = Path(processed_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at: {path}. Run data_cleaning.py first."
        )
    df = pd.read_csv(path, parse_dates=["last_review"])
    return df


def compute_iqr_stats(series: pd.Series) -> dict[str, Any]:
    """Compute IQR statistics and upper-tail outlier metrics for a numeric series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "q1": None,
            "median": None,
            "q3": None,
            "iqr": None,
            "lower_limit": None,
            "upper_limit": None,
            "outlier_count": 0,
            "outlier_rate_pct": 0.0,
            "max_value": None,
        }

    q1 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower_limit = max(0.0, q1 - (1.5 * iqr))
    upper_limit = q3 + (1.5 * iqr)
    outliers = clean[clean > upper_limit]

    return {
        "count": int(len(clean)),
        "q1": _round(q1),
        "median": _round(median),
        "q3": _round(q3),
        "iqr": _round(iqr),
        "lower_limit": _round(lower_limit),
        "upper_limit": _round(upper_limit),
        "outlier_count": int(len(outliers)),
        "outlier_rate_pct": _round((len(outliers) / len(clean)) * 100.0),
        "max_value": _round(clean.max()),
    }


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate verified summary statistics, IQR outliers, and 5 data-backed findings."""
    total_rows = int(len(df))
    priced_df = df[df["price"].notna()].copy()
    unpriced_df = df[df["price"].isna()].copy()
    has_price_pct = (len(priced_df) / total_rows) * 100.0 if total_rows else 0.0
    missing_price_pct = (len(unpriced_df) / total_rows) * 100.0 if total_rows else 0.0

    # Last review date bounds
    last_review_series = pd.to_datetime(df["last_review"], errors="coerce")
    min_review_date = last_review_series.min()
    max_review_date = last_review_series.max()

    # Room type distribution and pricing
    room_type_stats: list[dict[str, Any]] = []
    iqr_by_room_type: dict[str, dict[str, Any]] = {}
    for room, group in df.groupby("room_type"):
        room_prices = group["price"].dropna()
        iqr_stats = compute_iqr_stats(room_prices)
        iqr_by_room_type[str(room)] = iqr_stats
        room_type_stats.append(
            {
                "room_type": str(room),
                "total_listings": int(len(group)),
                "share_pct": _round((len(group) / total_rows) * 100.0),
                "priced_listings": int(len(room_prices)),
                "median_price": _round(room_prices.median()) if not room_prices.empty else None,
                "mean_price": _round(room_prices.mean()) if not room_prices.empty else None,
                "min_price": _round(room_prices.min()) if not room_prices.empty else None,
                "max_price": _round(room_prices.max()) if not room_prices.empty else None,
                "median_availability_365": _round(group["availability_365"].median(), 1),
            }
        )
    room_type_stats.sort(key=lambda item: item["total_listings"], reverse=True)

    # Borough analysis (if column exists)
    borough_stats: list[dict[str, Any]] = []
    top_neighbourhoods: list[dict[str, Any]] = []
    if "neighbourhood_group" in df.columns:
        for borough, group in df.groupby("neighbourhood_group"):
            b_prices = group["price"].dropna()
            borough_stats.append(
                {
                    "borough": str(borough),
                    "total_listings": int(len(group)),
                    "share_pct": _round((len(group) / total_rows) * 100.0),
                    "priced_listings": int(len(b_prices)),
                    "median_price": _round(b_prices.median()) if not b_prices.empty else None,
                    "mean_price": _round(b_prices.mean()) if not b_prices.empty else None,
                    "median_availability_365": _round(group["availability_365"].median(), 1),
                }
            )
        borough_stats.sort(key=lambda item: item["total_listings"], reverse=True)

    if "neighbourhood" in df.columns and "neighbourhood_group" in df.columns:
        nb_grouped = (
            priced_df.groupby(["neighbourhood", "neighbourhood_group"])["price"]
            .agg(["count", "median", "mean"])
            .reset_index()
        )
        # Filter to neighbourhoods with at least 30 priced listings for reliable medians.
        nb_reliable = nb_grouped[nb_grouped["count"] >= 30].sort_values(
            "median", ascending=False
        )
        for _, row in nb_reliable.head(10).iterrows():
            top_neighbourhoods.append(
                {
                    "neighbourhood": str(row["neighbourhood"]),
                    "borough": str(row["neighbourhood_group"]),
                    "priced_listings": int(row["count"]),
                    "median_price": _round(row["median"]),
                    "mean_price": _round(row["mean"]),
                }
            )

    # Availability patterns
    avail = df["availability_365"].dropna()
    availability_buckets = {
        "0_days": int((avail == 0).sum()),
        "1_to_90_days": int(((avail >= 1) & (avail <= 90)).sum()),
        "91_to_180_days": int(((avail >= 91) & (avail <= 180)).sum()),
        "181_to_364_days": int(((avail >= 181) & (avail <= 364)).sum()),
        "365_days": int((avail == 365).sum()),
    }
    availability_summary = {
        "overall_median_days": _round(avail.median(), 1) if not avail.empty else None,
        "overall_mean_days": _round(avail.mean(), 1) if not avail.empty else None,
        "zero_availability_count": int((avail == 0).sum()),
        "zero_availability_pct": _round((avail == 0).mean() * 100.0) if not avail.empty else 0.0,
        "full_year_available_count": int((avail == 365).sum()),
        "full_year_available_pct": _round((avail == 365).mean() * 100.0) if not avail.empty else 0.0,
        "priced_median_availability_days": _round(priced_df["availability_365"].median(), 1)
        if not priced_df.empty
        else None,
        "missing_price_median_availability_days": _round(
            unpriced_df["availability_365"].median(), 1
        )
        if not unpriced_df.empty
        else None,
        "buckets": availability_buckets,
    }

    # Minimum nights patterns (percentages computed over non-null minimum_nights)
    min_nights = df["minimum_nights"].dropna()
    min_nights_non_null = int(len(min_nights))
    min_nights_missing = int(df["minimum_nights"].isna().sum())
    short_term_mask = (min_nights >= 1) & (min_nights <= 6)
    mid_week_mask = (min_nights >= 7) & (min_nights <= 29)
    long_term_mask = min_nights >= 30
    min_nights_summary = {
        "non_null_count": min_nights_non_null,
        "missing_count": min_nights_missing,
        "median_nights": _round(min_nights.median(), 1) if min_nights_non_null else None,
        "count_30_plus_nights": int(long_term_mask.sum()),
        "pct_30_plus_nights": _round(long_term_mask.mean() * 100.0) if min_nights_non_null else 0.0,
        "count_exact_30_nights": int((min_nights == 30).sum()),
        "count_short_term_1_to_6": int(short_term_mask.sum()),
        "pct_short_term_1_to_6": _round(short_term_mask.mean() * 100.0) if min_nights_non_null else 0.0,
        "count_7_to_29_nights": int(mid_week_mask.sum()),
        "pct_7_to_29_nights": _round(mid_week_mask.mean() * 100.0) if min_nights_non_null else 0.0,
        "count_over_365_nights": int((min_nights > 365).sum()),
        "denominator_note": "Percentages are calculated over non-null minimum_nights rows.",
    }

    # Review activity
    zero_reviews_count = int((df["number_of_reviews"] == 0).sum())
    reviewed_df = df[df["number_of_reviews"] > 0]
    reviews_by_year = (
        last_review_series.dt.year.dropna().astype(int).value_counts().sort_index()
    )
    review_summary = {
        "unreviewed_count": zero_reviews_count,
        "unreviewed_pct": _round((zero_reviews_count / total_rows) * 100.0) if total_rows else 0.0,
        "reviewed_count": int(len(reviewed_df)),
        "overall_median_reviews": _round(df["number_of_reviews"].median(), 1) if total_rows else None,
        "reviewed_median_reviews": _round(reviewed_df["number_of_reviews"].median(), 1)
        if not reviewed_df.empty
        else None,
        "mean_reviews_per_month_reviewed": _round(reviewed_df["reviews_per_month"].mean(), 2)
        if not reviewed_df.empty
        else None,
        "last_review_min": str(min_review_date.date()) if pd.notna(min_review_date) else None,
        "last_review_max": str(max_review_date.date()) if pd.notna(max_review_date) else None,
        "recent_year_counts": {str(y): int(c) for y, c in reviews_by_year.tail(8).items()},
    }

    # Host concentration & licensing (optional columns)
    host_summary: dict[str, Any] = {}
    if "calculated_host_listings_count" in df.columns:
        hlc = df["calculated_host_listings_count"]
        unique_hosts = int(df["host_id"].nunique()) if "host_id" in df.columns else None
        hosts_10_plus = (
            int(df.loc[hlc >= 10, "host_id"].nunique())
            if "host_id" in df.columns
            else None
        )
        host_summary = {
            "unique_hosts_count": unique_hosts,
            "listings_by_single_listing_hosts": int((hlc == 1).sum()),
            "listings_by_single_listing_hosts_pct": _round((hlc == 1).mean() * 100.0)
            if total_rows
            else 0.0,
            "hosts_with_10_plus_listings": hosts_10_plus,
            "listings_by_10_plus_hosts": int((hlc >= 10).sum()),
            "listings_by_10_plus_hosts_pct": _round((hlc >= 10).mean() * 100.0)
            if total_rows
            else 0.0,
            "max_listings_by_single_host": int(hlc.max()) if total_rows else 0,
        }

    license_summary: dict[str, Any] = {}
    if "license_status" in df.columns:
        ls = df["license_status"]
        missing_lic = int((ls == "missing").sum())
        exempt_lic = int((ls == "exempt").sum())
        registered_lic = int((ls == "registered").sum())
        unknown_lic = int((ls == "unknown").sum())
        license_summary = {
            "missing_count": missing_lic,
            "missing_pct": _round((missing_lic / total_rows) * 100.0) if total_rows else 0.0,
            "exempt_count": exempt_lic,
            "exempt_pct": _round((exempt_lic / total_rows) * 100.0) if total_rows else 0.0,
            "registered_count": registered_lic,
            "registered_pct": _round((registered_lic / total_rows) * 100.0) if total_rows else 0.0,
            "unknown_count": unknown_lic,
            "unknown_pct": _round((unknown_lic / total_rows) * 100.0) if total_rows else 0.0,
        }
    elif "license" in df.columns:
        missing_lic = int(df["license"].isna().sum())
        exempt_lic = int((df["license"] == "Exempt").sum())
        other_lic = int((df["license"].notna() & (df["license"] != "Exempt")).sum())
        license_summary = {
            "missing_count": missing_lic,
            "missing_pct": _round((missing_lic / total_rows) * 100.0) if total_rows else 0.0,
            "exempt_count": exempt_lic,
            "exempt_pct": _round((exempt_lic / total_rows) * 100.0) if total_rows else 0.0,
            "non_exempt_non_null_count": other_lic,
            "non_exempt_non_null_pct": _round((other_lic / total_rows) * 100.0) if total_rows else 0.0,
        }

    overall_price_iqr = compute_iqr_stats(priced_df["price"])
    overall_price_mean = _round(priced_df["price"].mean()) if not priced_df.empty else None

    # Build 5 genuine, data-backed findings strictly from calculated numbers.
    room_lookup = {r["room_type"]: r for r in room_type_stats}
    entire_share = room_lookup.get("Entire home/apt", {}).get("share_pct")
    private_share = room_lookup.get("Private room", {}).get("share_pct")
    entire_med = room_lookup.get("Entire home/apt", {}).get("median_price")
    private_med = room_lookup.get("Private room", {}).get("median_price")
    hotel_med = room_lookup.get("Hotel room", {}).get("median_price")

    borough_by_price = sorted(
        [b for b in borough_stats if b["median_price"] is not None],
        key=lambda b: b["median_price"],
        reverse=True,
    )
    top_borough = borough_by_price[0] if borough_by_price else None
    bottom_borough = borough_by_price[-1] if borough_by_price else None

    highest_outlier_room = (
        max(
            iqr_by_room_type.items(),
            key=lambda item: item[1]["outlier_rate_pct"] or 0.0,
        )
        if iqr_by_room_type
        else None
    )

    unpriced_zero_avail_count = int((unpriced_df["availability_365"] == 0).sum())
    unpriced_zero_avail_pct = (
        _round((unpriced_zero_avail_count / len(unpriced_df)) * 100.0)
        if not unpriced_df.empty
        else 0.0
    )

    findings: list[dict[str, str]] = []

    if total_rows > 0 and entire_share is not None and private_share is not None:
        price_parts = [
            f"{rt} (${val})"
            for rt, val in [
                ("Hotel room", hotel_med),
                ("Entire home/apt", entire_med),
                ("Private room", private_med),
            ]
            if val is not None
        ]
        price_clause = (
            f" Median nightly prices differ sharply: {', '.join(price_parts)}."
            if price_parts
            else " No valid nightly price observations are available in this subset."
        )
        findings.append(
            {
                "id": "finding_1",
                "title": "Market dominated by Entire Homes/Apartments and Private Rooms",
                "detail": (
                    f"Entire home/apt ({entire_share}%) and Private room ({private_share}%) "
                    "account for the vast majority of listings, while Hotel room and Shared room "
                    f"make up a small niche.{price_clause}"
                ),
            }
        )

    if total_rows > 0:
        priced_avail_med = availability_summary["priced_median_availability_days"]
        priced_avail_text = (
            f"{priced_avail_med} days/year for priced listings"
            if priced_avail_med is not None
            else "no priced listings present"
        )
        findings.append(
            {
                "id": "finding_2",
                "title": "Missing prices strongly correlate with zero-availability listings",
                "detail": (
                    f"{len(unpriced_df):,} listings ({missing_price_pct:.2f}%) have missing prices. "
                    f"{unpriced_zero_avail_count:,} of them ({unpriced_zero_avail_pct:.2f}%) have 0 days available "
                    f"(median availability: {availability_summary['missing_price_median_availability_days']} days/year, "
                    f"vs. {priced_avail_text}) — "
                    "justifying keeping them flagged instead of dropping or imputing fake prices."
                ),
            }
        )

    if min_nights_summary["non_null_count"] > 0:
        findings.append(
            {
                "id": "finding_3",
                "title": "Minimum stays are heavily concentrated at 30+ nights",
                "detail": (
                    f"{min_nights_summary['count_30_plus_nights']:,} listings "
                    f"({min_nights_summary['pct_30_plus_nights']}% of {min_nights_summary['non_null_count']:,} non-null rows) "
                    f"require at least 30 nights per booking (median minimum stay: {min_nights_summary['median_nights']} nights), "
                    f"while {min_nights_summary['pct_short_term_1_to_6']}% allow 1–6 night short stays."
                ),
            }
        )

    if overall_price_iqr["count"] > 0 and highest_outlier_room is not None:
        findings.append(
            {
                "id": "finding_4",
                "title": "Heavily right-skewed prices with distinct outlier rates by room type",
                "detail": (
                    f"Overall mean price (${overall_price_mean}) is much higher than the median "
                    f"(${overall_price_iqr['median']}), with a maximum of ${overall_price_iqr['max_value']:,.2f} "
                    f"and an overall IQR upper-tail outlier rate of {overall_price_iqr['outlier_rate_pct']}%. "
                    f"Analyzed separately by room type, {highest_outlier_room[0]} has the highest "
                    f"outlier rate at {highest_outlier_room[1]['outlier_rate_pct']}% "
                    f"(upper limit: ${highest_outlier_room[1]['upper_limit']:,.2f})."
                ),
            }
        )

    if top_borough and bottom_borough and bottom_borough["median_price"]:
        ratio = round(top_borough["median_price"] / bottom_borough["median_price"], 2)
        findings.append(
            {
                "id": "finding_5",
                "title": "Strong geographic price gap across boroughs",
                "detail": (
                    f"{top_borough['borough']} commands the highest median nightly price "
                    f"(${top_borough['median_price']}), roughly {ratio}× higher than "
                    f"{bottom_borough['borough']} (${bottom_borough['median_price']}), "
                    f"and holds {top_borough['share_pct']}% of all listings."
                ),
            }
        )

    return {
        "data_context": {
            "note": (
                "Static snapshot of listings data. Missing prices are preserved (not imputed) "
                "and excluded from price denominators; review dates reflect the snapshot extraction window."
            ),
            "last_review_range": (
                f"{review_summary['last_review_min']} to {review_summary['last_review_max']}"
                if review_summary["last_review_min"]
                else None
            ),
        },
        "dataset_overview": {
            "total_listings": total_rows,
            "total_columns": int(df.shape[1]),
            "priced_listings": int(len(priced_df)),
            "priced_pct": _round(has_price_pct),
            "missing_price_listings": int(len(unpriced_df)),
            "missing_price_pct": _round(missing_price_pct),
            "borough_count": int(df["neighbourhood_group"].nunique())
            if "neighbourhood_group" in df.columns
            else 0,
            "neighbourhood_count": int(df["neighbourhood"].nunique())
            if "neighbourhood" in df.columns
            else 0,
            "overall_price_mean": overall_price_mean,
            "overall_price_median": overall_price_iqr["median"],
        },
        "room_type_summary": room_type_stats,
        "borough_summary": borough_stats,
        "top_10_neighbourhoods_min30": top_neighbourhoods,
        "availability_summary": availability_summary,
        "minimum_nights_summary": min_nights_summary,
        "review_summary": review_summary,
        "host_summary": host_summary,
        "license_summary": license_summary,
        "price_outliers_iqr": {
            "overall": overall_price_iqr,
            "by_room_type": iqr_by_room_type,
        },
        "key_findings": findings,
    }


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=SLATE, labelsize=10)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def generate_charts(
    df: pd.DataFrame,
    summary: dict[str, Any],
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> list[Path]:
    """Generate and save 6 clean, data-backed matplotlib visualizations."""
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    priced_df = df[df["price"].notna()].copy()

    # 1. Room Type Distribution
    rt_data = sorted(summary["room_type_summary"], key=lambda x: x["total_listings"])
    if rt_data:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        labels = [r["room_type"] for r in rt_data]
        counts = [r["total_listings"] for r in rt_data]
        shares = [r["share_pct"] for r in rt_data]
        # Highlight largest categories in calm blue/teal rather than alert red.
        bar_colors = ["#64748B", "#F59E0B", "#0D9488", "#2563EB"][-len(labels) :]
        bars = ax.barh(labels, counts, color=bar_colors, height=0.6)
        ax.set_title("Airbnb Listing Distribution by Room Type", fontsize=13, fontweight="bold", color=SLATE, pad=12)
        ax.set_xlabel("Number of Listings", fontsize=11, color=SLATE)
        ax.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        max_c = max(counts) if counts else 1
        ax.set_xlim(0, max_c * 1.24)
        for bar, cnt, pct in zip(bars, counts, shares):
            ax.text(
                bar.get_width() + max_c * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt:,} ({pct:.1f}%)",
                va="center",
                fontsize=9.5,
                color=SLATE,
                fontweight="bold",
            )
        fig.text(0.01, 0.01, f"n = {len(df):,} total listings", fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p1 = out_dir / "01_room_type_distribution.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved_paths.append(p1)

    # 2. Price Distribution (capped at 99th percentile for readability)
    if not priced_df.empty:
        p99 = float(priced_df["price"].quantile(0.99))
        clipped_prices = priced_df[priced_df["price"] <= p99]["price"]
        omitted_count = int(len(priced_df) - len(clipped_prices))
        median_p = summary["dataset_overview"]["overall_price_median"]
        mean_p = summary["dataset_overview"]["overall_price_mean"]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(clipped_prices, bins=45, color=PALETTE[0], edgecolor="white", alpha=0.88)
        if median_p is not None:
            ax.axvline(median_p, color="#DC2626", linestyle="--", linewidth=2, label=f"Median: ${median_p:,.0f}")
        if mean_p is not None and mean_p <= p99:
            ax.axvline(mean_p, color="#F59E0B", linestyle=":", linewidth=2.2, label=f"Mean: ${mean_p:,.0f}")
        ax.set_title("Nightly Price Distribution (Up to 99th Percentile)", fontsize=13, fontweight="bold", color=SLATE, pad=12)
        ax.set_xlabel("Nightly Price (USD)", fontsize=11, color=SLATE)
        ax.set_ylabel("Number of Listings", fontsize=11, color=SLATE)
        _apply_clean_style(ax)
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
        fig.text(
            0.01,
            0.01,
            f"Showing {len(clipped_prices):,} priced listings ≤ ${p99:,.0f} ({omitted_count:,} top-tail listings omitted; max = ${priced_df['price'].max():,.0f}).",
            fontsize=8.2,
            color=MUTED,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p2 = out_dir / "02_price_distribution.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_paths.append(p2)

    # 3. Median vs Mean Price by Borough
    b_sorted = sorted(
        [b for b in summary["borough_summary"] if b["median_price"] is not None],
        key=lambda x: x["median_price"],
        reverse=True,
    )
    if b_sorted:
        b_labels = [b["borough"] for b in b_sorted]
        b_medians = [b["median_price"] for b in b_sorted]
        b_means = [b["mean_price"] for b in b_sorted]
        x = np.arange(len(b_labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(9, 5))
        bars_med = ax.bar(x - width / 2, b_medians, width, label="Median Price", color=PALETTE[0])
        bars_mean = ax.bar(x + width / 2, b_means, width, label="Mean Price", color=PALETTE[1])
        ax.set_xticks(x)
        ax.set_xticklabels(b_labels)
        ax.set_title("Median vs. Mean Nightly Price by Borough", fontsize=13, fontweight="bold", color=SLATE, pad=12)
        ax.set_ylabel("Nightly Price (USD)", fontsize=11, color=SLATE)
        _apply_clean_style(ax)
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
        for bar in bars_med:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 6, f"${h:,.0f}", ha="center", va="bottom", fontsize=8.5, color=SLATE)
        for bar in bars_mean:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 6, f"${h:,.0f}", ha="center", va="bottom", fontsize=8.5, color=SLATE)
        fig.text(0.01, 0.01, f"Computed on n = {len(priced_df):,} listings with non-missing prices.", fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p3 = out_dir / "03_median_price_by_borough.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(p3)

    # 4. Availability Distribution: Priced vs Missing-Price Listings
    unpriced_avail = df[df["price"].isna()]["availability_365"].dropna()
    priced_avail = priced_df["availability_365"].dropna()
    if not priced_avail.empty or not unpriced_avail.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        bins = np.linspace(0, 365, 25)
        if not priced_avail.empty:
            ax.hist(priced_avail, bins=bins, alpha=0.72, color=PALETTE[0], label=f"Has price (n={len(priced_avail):,}, median={priced_avail.median():.0f}d)")
        if not unpriced_avail.empty:
            ax.hist(unpriced_avail, bins=bins, alpha=0.72, color=PALETTE[3], label=f"Missing price (n={len(unpriced_avail):,}, median={unpriced_avail.median():.0f}d)")
        ax.set_title("365-Day Availability: Priced vs. Missing-Price Listings", fontsize=13, fontweight="bold", color=SLATE, pad=12)
        ax.set_xlabel("Availability in Next 365 Days", fontsize=11, color=SLATE)
        ax.set_ylabel("Number of Listings", fontsize=11, color=SLATE)
        _apply_clean_style(ax)
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
        fig.text(0.01, 0.01, "Missing-price listings cluster heavily at 0 days available, consistent with flagging rather than dropping.", fontsize=8.2, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p4 = out_dir / "04_availability_distribution.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved_paths.append(p4)

    # 5. IQR Outlier Analysis by Room Type (Boxplot on log scale for full visibility)
    room_order = [
        r["room_type"]
        for r in summary["room_type_summary"]
        if r["priced_listings"] > 0
    ]
    if not priced_df.empty and room_order:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        data_groups = [
            priced_df.loc[priced_df["room_type"] == rt, "price"].values for rt in room_order
        ]
        bp = ax.boxplot(
            data_groups,
            tick_labels=room_order,
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.25, "markeredgecolor": MUTED},
            medianprops={"color": "#DC2626", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_yscale("log")
        log_ticks = [20, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000]
        min_p = float(priced_df["price"].min())
        max_p = float(priced_df["price"].max())
        visible_ticks = [t for t in log_ticks if min_p * 0.8 <= t <= max_p * 1.2]
        if visible_ticks:
            ax.set_yticks(visible_ticks)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${y:,.0f}"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title("Price Distribution & IQR Outliers by Room Type (Log Scale)", fontsize=13, fontweight="bold", color=SLATE, pad=12)
        ax.set_ylabel("Nightly Price (USD, log scale)", fontsize=11, color=SLATE)
        _apply_clean_style(ax)
        iqr_map = summary["price_outliers_iqr"]["by_room_type"]
        def _fmt_limit(val: float | None) -> str:
            if val is None:
                return "N/A"
            return f"${val:,.0f}" if float(val).is_integer() else f"${val:,.2f}"

        x_labels = [
            f"{rt}\nLimit: {_fmt_limit(iqr_map[rt]['upper_limit'])}\nOutliers: {iqr_map[rt]['outlier_rate_pct']}%"
            for rt in room_order
        ]
        ax.set_xticklabels(x_labels, fontsize=9.2)
        fig.text(0.01, 0.01, "Upper limit = Q3 + 1.5 × IQR calculated separately per room type.", fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p5 = out_dir / "05_price_outliers_iqr_boxplot.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved_paths.append(p5)

    # 6. Geographic Price Map (if latitude and longitude exist)
    if {"latitude", "longitude"}.issubset(priced_df.columns):
        geo_df = priced_df.dropna(subset=["latitude", "longitude", "price"]).copy()
        if not geo_df.empty:
            cap = float(geo_df["price"].quantile(0.95))
            fig, ax = plt.subplots(figsize=(8.2, 6.8))
            sc = ax.scatter(
                geo_df["longitude"],
                geo_df["latitude"],
                c=geo_df["price"].clip(upper=cap),
                cmap="viridis",
                s=5,
                alpha=0.55,
                edgecolors="none",
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.82)
            cbar.set_label(f"Nightly Price (USD, capped at 95th pct: ${cap:,.0f})", fontsize=9.5, color=SLATE)
            ax.set_title("Geographic Distribution of Priced Listings (NYC)", fontsize=13, fontweight="bold", color=SLATE, pad=12)
            ax.set_xlabel("Longitude", fontsize=11, color=SLATE)
            ax.set_ylabel("Latitude", fontsize=11, color=SLATE)
            # Preserve true NYC geographic proportions (~40.7° N latitude).
            mean_lat = float(geo_df["latitude"].mean())
            ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(color="#E2E8F0", linestyle="--", linewidth=0.6, alpha=0.7)
            fig.text(0.01, 0.01, f"n = {len(geo_df):,} priced listings plotted across {summary['dataset_overview']['borough_count']} boroughs.", fontsize=8.5, color=MUTED)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            p6 = out_dir / "06_geographic_price_map.png"
            fig.savefig(p6, dpi=150)
            plt.close(fig)
            saved_paths.append(p6)

    return saved_paths


def save_summary_json(
    summary: dict[str, Any],
    output_file: Path = DEFAULT_SUMMARY_FILE,
) -> Path:
    """Save aggregated EDA summary as formatted JSON."""
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path


def run_exploration_pipeline(
    df: pd.DataFrame | None = None,
    processed_file: Path = DEFAULT_PROCESSED_FILE,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    summary_file: Path = DEFAULT_SUMMARY_FILE,
) -> tuple[dict[str, Any], list[Path], Path]:
    """Run full EDA pipeline, save summary JSON, and generate visualizations."""
    data = df if df is not None else load_cleaned_data(processed_file)
    summary = compute_eda_summary(data)
    chart_paths = generate_charts(data, summary, charts_dir)
    saved_summary = save_summary_json(summary, summary_file)
    return summary, chart_paths, saved_summary


def print_eda_report(summary: dict[str, Any], chart_paths: list[Path]) -> None:
    """Print key IQR metrics and genuine findings to the console."""
    overview = summary["dataset_overview"]
    print("\n=== EXPLORATORY DATA ANALYSIS REPORT ===")
    print(
        f"Total listings: {overview['total_listings']:,} | "
        f"Priced: {overview['priced_listings']:,} ({overview['priced_pct']}%) | "
        f"Missing price: {overview['missing_price_listings']:,} ({overview['missing_price_pct']}%)"
    )
    med_str = f"${overview['overall_price_median']:,.2f}" if overview["overall_price_median"] is not None else "N/A"
    mean_str = f"${overview['overall_price_mean']:,.2f}" if overview["overall_price_mean"] is not None else "N/A"
    print(f"Overall price -> Median: {med_str} | Mean: {mean_str}")

    print("\n--- Price Outliers (IQR Method by Room Type) ---")
    for room, stats in summary["price_outliers_iqr"]["by_room_type"].items():
        r_med = f"${stats['median']:>6,.2f}" if stats["median"] is not None else "   N/A"
        r_lim = f"${stats['upper_limit']:>8,.2f}" if stats["upper_limit"] is not None else "     N/A"
        print(
            f"  {room:16s} | n={stats['count']:>6,} | Median: {r_med} | "
            f"Upper limit: {r_lim} | "
            f"Outliers: {stats['outlier_count']:>4,} ({stats['outlier_rate_pct']:.2f}%)"
        )

    print("\n--- Key Data-Backed Findings ---")
    for idx, finding in enumerate(summary["key_findings"], start=1):
        print(f"  {idx}. {finding['title']}")
        print(f"     {finding['detail']}")

    print(f"\nCharts generated ({len(chart_paths)}):")
    for path in chart_paths:
        print(f"  - {path}")


def main() -> None:
    """Run exploratory data analysis standalone."""
    summary, chart_paths, summary_file = run_exploration_pipeline()
    print_eda_report(summary, chart_paths)
    print(f"Summary JSON saved at: {summary_file}")


if __name__ == "__main__":
    main()
