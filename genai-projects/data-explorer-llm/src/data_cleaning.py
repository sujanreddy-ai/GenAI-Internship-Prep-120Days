"""Data loading, validation, and cleaning pipeline for Airbnb listings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Project root resolves reliably regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_FILE = PROJECT_ROOT / "data" / "raw" / "listings.csv"
DEFAULT_PROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "listings_cleaned.csv"

REQUIRED_COLUMNS = [
    "id",
    "room_type",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "last_review",
    "reviews_per_month",
    "availability_365",
]


def load_raw_data(raw_file: Path = DEFAULT_RAW_FILE) -> pd.DataFrame:
    """Load the raw Airbnb CSV dataset and verify required columns exist."""
    raw_path = Path(raw_file)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {raw_path}. "
            "Place listings.csv inside data/raw/ before running."
        )

    try:
        df = pd.read_csv(raw_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Raw dataset is empty: {raw_path}") from exc

    if df.empty:
        raise ValueError(f"Raw dataset contains no rows: {raw_path}")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Missing required column(s) in dataset: {', '.join(missing_cols)}"
        )

    return df


def _parse_price_column(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert price values (numeric or currency strings like '$120.50') to float."""
    if pd.api.types.is_numeric_dtype(series):
        parsed = pd.to_numeric(series, errors="coerce")
    else:
        cleaned_text = (
            series.astype("string")
            .str.strip()
            .str.replace(r"[$,]", "", regex=True)
        )
        parsed = pd.to_numeric(cleaned_text, errors="coerce")

    invalid_prices = int((series.notna() & parsed.isna()).sum())
    return parsed, invalid_prices


def inspect_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize raw dataset dimensions, types, missing values, and duplicates."""
    missing_counts = {
        col: int(count) for col, count in df.isna().sum().items() if count > 0
    }
    duplicate_ids = int(df["id"].duplicated().sum()) if "id" in df.columns else 0

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_counts,
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_ids": duplicate_ids,
    }


def clean_listings_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a cleaned copy of the Airbnb DataFrame and a validation report.

    Preserves all rows instead of silently dropping missing prices, because
    missing prices strongly correlate with zero-availability listings.
    """
    raw_report = inspect_raw_data(df)
    df_cleaned = df.copy()

    # Trim surrounding whitespace on text columns (keeping missing values as NA).
    text_columns = df_cleaned.select_dtypes(include=["object", "string"]).columns
    for col in text_columns:
        if col != "last_review":
            df_cleaned[col] = df_cleaned[col].astype("string").str.strip()

    # Parse last_review into datetime, coercing unparseable strings to NaT.
    df_cleaned["last_review"] = pd.to_datetime(
        df_cleaned["last_review"],
        errors="coerce",
    )
    invalid_dates = int(
        (df["last_review"].notna() & df_cleaned["last_review"].isna()).sum()
    )

    # Convert price to numeric format (handles currency strings if present).
    df_cleaned["price"], invalid_prices = _parse_price_column(df_cleaned["price"])

    # Coerce key numeric columns safely.
    numeric_cols = [
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "availability_365",
    ]
    for col in numeric_cols:
        if col in df_cleaned.columns:
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")

    # Fill reviews_per_month with 0.0 ONLY when the listing truly has 0 reviews.
    zero_review_missing = (
        df_cleaned["reviews_per_month"].isna()
        & (df_cleaned["number_of_reviews"] == 0)
    )
    reviews_filled_zero = int(zero_review_missing.sum())
    df_cleaned.loc[zero_review_missing, "reviews_per_month"] = 0.0

    # Treat negative prices as invalid data points by coercing to NaN (flag count).
    negative_price_mask = df_cleaned["price"].notna() & (df_cleaned["price"] < 0)
    negative_price_count = int(negative_price_mask.sum())
    if negative_price_count > 0:
        df_cleaned.loc[negative_price_mask, "price"] = pd.NA

    # Add explicit analytical flags rather than discarding rows with missing values.
    df_cleaned["has_price"] = df_cleaned["price"].notna()
    df_cleaned["has_reviews"] = df_cleaned["number_of_reviews"].fillna(0) > 0

    # Preserve unknown minimum_nights as <NA> instead of silently turning NaN into False.
    long_term_flag = pd.Series(pd.NA, index=df_cleaned.index, dtype="boolean")
    valid_min_nights = df_cleaned["minimum_nights"].notna()
    long_term_flag.loc[valid_min_nights] = (
        df_cleaned.loc[valid_min_nights, "minimum_nights"] >= 30
    )
    df_cleaned["is_long_term_min"] = long_term_flag

    # Classify license strings conservatively; unknown formats never default to registered.
    if "license" in df_cleaned.columns:
        license_clean = df_cleaned["license"].astype("string").str.strip().replace("", pd.NA)
        license_lower = license_clean.str.lower()
        is_exempt = license_lower.eq("exempt").fillna(False)
        is_registered = license_lower.str.match(r"^ose-strreg-\d+$").fillna(False)
        is_unknown = license_clean.notna() & ~is_exempt & ~is_registered

        license_status = pd.Series("missing", index=df_cleaned.index, dtype="string")
        license_status.loc[is_unknown] = "unknown"
        license_status.loc[is_registered] = "registered"
        license_status.loc[is_exempt] = "exempt"
        df_cleaned["license_status"] = license_status

    # Drop exact duplicate rows only if any exist.
    exact_dupes_before = int(df_cleaned.duplicated().sum())
    if exact_dupes_before > 0:
        df_cleaned = df_cleaned.drop_duplicates().reset_index(drop=True)

    # Note: last_review stays NaT for unreviewed listings (meaningful absence).
    cleaned_missing = {
        col: int(count)
        for col, count in df_cleaned.isna().sum().items()
        if count > 0
    }

    report: dict[str, Any] = {
        "raw": raw_report,
        "cleaned": {
            "rows": int(df_cleaned.shape[0]),
            "columns": int(df_cleaned.shape[1]),
            "rows_removed": int(df.shape[0] - df_cleaned.shape[0]),
            "missing_values": cleaned_missing,
            "last_review_dtype": str(df_cleaned["last_review"].dtype),
            "price_dtype": str(df_cleaned["price"].dtype),
        },
        "data_quality": {
            "invalid_dates_coerced": invalid_dates,
            "invalid_prices_coerced": invalid_prices,
            "negative_prices_coerced": negative_price_count,
            "reviews_per_month_filled_zero": reviews_filled_zero,
            "exact_duplicates_removed": exact_dupes_before,
            "rows_missing_price_preserved": int((~df_cleaned["has_price"]).sum()),
        },
    }
    return df_cleaned, report


def save_cleaned_data(
    df_cleaned: pd.DataFrame,
    output_file: Path = DEFAULT_PROCESSED_FILE,
) -> Path:
    """Save cleaned DataFrame to CSV and verify the output file exists and is non-empty."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(output_path, index=False)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise IOError(f"Failed to write cleaned dataset to: {output_path}")

    return output_path


def _display_path(path_value: str | Path) -> str:
    """Format paths relative to PROJECT_ROOT when possible so local user paths stay private."""
    raw_path = Path(path_value)
    if not raw_path.is_absolute():
        return str(raw_path).replace("\\", "/")
    resolved = raw_path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved)


def run_cleaning_pipeline(
    raw_file: Path = DEFAULT_RAW_FILE,
    processed_file: Path = DEFAULT_PROCESSED_FILE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full load -> validate -> clean -> save pipeline."""
    df_raw = load_raw_data(raw_file)
    df_cleaned, report = clean_listings_data(df_raw)
    saved_path = save_cleaned_data(df_cleaned, processed_file)
    report["output_file"] = _display_path(saved_path)
    report["output_size_bytes"] = int(saved_path.stat().st_size)
    return df_cleaned, report


def print_cleaning_report(report: dict[str, Any]) -> None:
    """Display a readable validation report for the cleaning step."""
    raw = report["raw"]
    cleaned = report["cleaned"]
    dq = report["data_quality"]

    print("=== DATA CLEANING REPORT ===")
    print(f"Original dataset shape : ({raw['rows']:,}, {raw['columns']})")
    print(f"Cleaned dataset shape  : ({cleaned['rows']:,}, {cleaned['columns']})")
    print(f"Exact duplicates found : {raw['exact_duplicates']:,} (removed: {dq['exact_duplicates_removed']:,})")
    print(f"Duplicate listing IDs  : {raw['duplicate_ids']:,}")
    print(f"last_review dtype      : {cleaned['last_review_dtype']}")
    print(f"price dtype            : {cleaned['price_dtype']}")
    print(f"Invalid dates -> NaT   : {dq['invalid_dates_coerced']:,}")
    print(f"Invalid prices -> NaN  : {dq['invalid_prices_coerced']:,}")
    print(f"reviews_per_month -> 0 : {dq['reviews_per_month_filled_zero']:,} (listings with 0 reviews)")
    print(f"Missing price kept     : {dq['rows_missing_price_preserved']:,} (flagged via has_price)")
    print("Missing values (raw)   :")
    for col, count in raw["missing_values"].items():
        print(f"  - {col}: {count:,}")
    print(f"Cleaned CSV saved at   : {report['output_file']}")
    print(f"Output file size       : {report['output_size_bytes'] / (1024 * 1024):.2f} MB")


def main() -> None:
    """Run data cleaning standalone."""
    _, report = run_cleaning_pipeline()
    print_cleaning_report(report)


if __name__ == "__main__":
    main()
