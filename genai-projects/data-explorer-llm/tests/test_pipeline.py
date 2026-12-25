"""Lightweight automated tests for the Airbnb Data Explorer + Gemini pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_cleaning import clean_listings_data, load_raw_data, save_cleaned_data
from src.data_exploration import compute_eda_summary, compute_iqr_stats, generate_charts
from src.gemini_cli import generate_gemini_summary, validate_summary_payload


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "name": [" Sunny Apt ", "Cozy Room", "Hotel Suite", "Shared Bed", "Luxury Loft", "No Price"],
            "neighbourhood_group": ["Manhattan", "Brooklyn", "Manhattan", "Queens", "Manhattan", "Bronx"],
            "neighbourhood": ["Midtown", "Williamsburg", "Midtown", "Astoria", "Tribeca", "Fordham"],
            "latitude": [40.75, 40.71, 40.76, 40.77, 40.72, 40.86],
            "longitude": [-73.98, -73.95, -73.97, -73.92, -74.00, -73.89],
            "room_type": [
                "Entire home/apt",
                "Private room",
                "Hotel room",
                "Shared room",
                "Entire home/apt",
                "Private room",
            ],
            "price": ["$200.00", "$100.00", "$600.00", "$60.00", "$2,500.00", None],
            "minimum_nights": [30, 30, 1, 2, 30, 30],
            "number_of_reviews": [10, 0, 5, 2, 1, 0],
            "last_review": ["2026-05-01", None, "not-a-date", "2025-01-10", "2026-02-14", None],
            "reviews_per_month": [0.5, None, 0.2, 0.1, 0.05, None],
            "calculated_host_listings_count": [1, 2, 15, 1, 1, 10],
            "availability_365": [300, 180, 350, 200, 100, 0],
            "license": [None, "Exempt", "12345", None, None, None],
        }
    )


def test_clean_listings_data_parses_types_and_preserves_missing_prices() -> None:
    raw = _sample_df()
    cleaned, report = clean_listings_data(raw)

    assert cleaned.shape[0] == raw.shape[0]
    assert report["data_quality"]["invalid_dates_coerced"] == 1
    assert report["data_quality"]["invalid_prices_coerced"] == 0
    assert report["data_quality"]["rows_missing_price_preserved"] == 1
    assert report["data_quality"]["reviews_per_month_filled_zero"] == 2
    assert pd.api.types.is_datetime64_any_dtype(cleaned["last_review"])
    assert pd.api.types.is_numeric_dtype(cleaned["price"])
    assert cleaned.loc[0, "price"] == 200.0
    assert cleaned.loc[4, "price"] == 2500.0
    assert bool(cleaned.loc[5, "has_price"]) is False
    assert cleaned.loc[0, "name"] == "Sunny Apt"


def test_load_raw_data_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_data(PROJECT_ROOT / "data" / "raw" / "does_not_exist.csv")


def test_save_cleaned_data_creates_nonempty_csv(tmp_path: Path) -> None:
    cleaned, _ = clean_listings_data(_sample_df())
    out = save_cleaned_data(cleaned, tmp_path / "processed" / "out.csv")
    assert out.exists()
    assert out.stat().st_size > 0
    reloaded = pd.read_csv(out)
    assert len(reloaded) == len(cleaned)


def test_compute_iqr_stats_detects_upper_outlier() -> None:
    series = pd.Series([100, 110, 115, 120, 125, 130, 500])
    stats = compute_iqr_stats(series)
    assert stats["count"] == 7
    assert stats["median"] == 120.0
    assert stats["outlier_count"] == 1
    assert stats["upper_limit"] < 500


def test_eda_summary_and_charts(tmp_path: Path) -> None:
    cleaned, _ = clean_listings_data(_sample_df())
    summary = compute_eda_summary(cleaned)

    assert summary["dataset_overview"]["total_listings"] == 6
    assert summary["dataset_overview"]["priced_listings"] == 5
    assert len(summary["key_findings"]) >= 3
    assert set(summary["price_outliers_iqr"]["by_room_type"].keys()) == {
        "Entire home/apt",
        "Private room",
        "Hotel room",
        "Shared room",
    }

    charts = generate_charts(cleaned, summary, tmp_path / "charts")
    assert len(charts) == 6
    for path in charts:
        assert path.exists() and path.stat().st_size > 0


def test_gemini_skipped_when_api_key_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    result = generate_gemini_summary({"dataset_overview": {}}, env_file=tmp_path / "missing.env")
    assert result["status"] == "skipped"
    assert result["summary"] is None


def test_gemini_success_with_mock_client() -> None:
    valid_payload = json.dumps(
        {
            "executive_summary": "Total listings: 6.",
            "key_findings": ["5 listings have valid prices."],
            "business_implications": ["Missing prices often signal zero availability."],
            "recommendations": ["Segment analysis by room type."],
            "limitations": ["Small synthetic test sample."],
        }
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text=valid_payload)
        )
    )
    result = generate_gemini_summary({"dataset_overview": {"total_listings": 6}}, client=fake_client)
    assert result["status"] == "success"
    assert result["summary"]["executive_summary"] == "Total listings: 6."


def test_gemini_handles_invalid_json_gracefully() -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text="not valid json")
        )
    )
    result = generate_gemini_summary({"dataset_overview": {}}, client=fake_client)
    assert result["status"] == "error"
    assert "Invalid response" in result["message"]


def test_gemini_handles_api_exception_gracefully() -> None:
    def _boom(**kwargs):
        raise RuntimeError("simulated network outage")

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=_boom))
    result = generate_gemini_summary({"dataset_overview": {}}, client=fake_client)
    assert result["status"] == "error"
    assert "RuntimeError" in result["message"]


def test_validate_summary_payload_rejects_missing_fields() -> None:
    with pytest.raises(ValueError):
        validate_summary_payload(json.dumps({"executive_summary": "Only one field"}))
