"""Automated unit and integration tests for the Airbnb Data Explorer + Gemini pipeline."""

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

from src.data_cleaning import (
    _display_path,
    clean_listings_data,
    load_raw_data,
    save_cleaned_data,
)
from src.data_exploration import compute_eda_summary, compute_iqr_stats, generate_charts
from src.gemini_cli import generate_gemini_summary, validate_summary_payload
from src.main import build_execution_report, run_pipeline


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "host_id": [101, 102, 103, 104, 101, 103],
            "name": [
                " Sunny Apt ",
                "Cozy Room",
                "Hotel Suite",
                "Shared Bed",
                "Luxury Loft",
                "No Price",
            ],
            "neighbourhood_group": [
                "Manhattan",
                "Brooklyn",
                "Manhattan",
                "Queens",
                "Manhattan",
                "Bronx",
            ],
            "neighbourhood": [
                "Midtown",
                "Williamsburg",
                "Midtown",
                "Astoria",
                "Tribeca",
                "Fordham",
            ],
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
            "minimum_nights": [30, 30, 1, 2, 14, None],
            "number_of_reviews": [10, 0, 5, 2, 1, 0],
            "last_review": [
                "2026-05-01",
                None,
                "not-a-date",
                "2025-01-10",
                "2026-02-14",
                None,
            ],
            "reviews_per_month": [0.5, None, 0.2, 0.1, 0.05, None],
            "calculated_host_listings_count": [2, 1, 15, 1, 2, 15],
            "availability_365": [300, 180, 350, 200, 100, 0],
            "license": [None, "Exempt", "OSE-STRREG-001", None, " exempt ", None],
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

    # Nullable boolean preserves NA for missing minimum_nights instead of False.
    assert bool(cleaned.loc[0, "is_long_term_min"]) is True
    assert bool(cleaned.loc[4, "is_long_term_min"]) is False
    assert pd.isna(cleaned.loc[5, "is_long_term_min"])

    # License status accurately separates missing, exempt, and registered.
    assert list(cleaned["license_status"]) == [
        "missing",
        "exempt",
        "registered",
        "missing",
        "exempt",
        "missing",
    ]


def test_clean_listings_data_license_handles_unknown_and_whitespace() -> None:
    df = _sample_df().iloc[:4].copy()
    df["license"] = ["   ", "PENDING-REVIEW", "ose-strreg-0000123", "12345"]
    cleaned, _ = clean_listings_data(df)
    assert list(cleaned["license_status"]) == [
        "missing",
        "unknown",
        "registered",
        "unknown",
    ]


def test_clean_listings_data_handles_duplicates_negative_and_invalid_prices() -> None:
    base = _sample_df()
    # Add an exact duplicate row and a row with negative/invalid price & missing reviews_per_month when reviews > 0.
    extra_row = base.iloc[[0]].copy()
    extra_row["id"] = 99
    extra_row["price"] = "-50.00"
    extra_row["number_of_reviews"] = 4
    extra_row["reviews_per_month"] = None

    bad_price_row = base.iloc[[1]].copy()
    bad_price_row["id"] = 100
    bad_price_row["price"] = "N/A"

    raw = pd.concat([base, base.iloc[[0]], extra_row, bad_price_row], ignore_index=True)
    cleaned, report = clean_listings_data(raw)

    assert report["raw"]["exact_duplicates"] == 1
    assert report["raw"]["duplicate_ids"] == 1
    assert report["data_quality"]["exact_duplicates_removed"] == 1
    assert report["data_quality"]["negative_prices_coerced"] == 1
    assert report["data_quality"]["invalid_prices_coerced"] == 1
    assert cleaned.shape[0] == len(raw) - 1

    # reviews_per_month must NOT be filled with 0.0 when number_of_reviews > 0.
    row_99 = cleaned.loc[cleaned["id"] == 99].iloc[0]
    assert pd.isna(row_99["price"])
    assert pd.isna(row_99["reviews_per_month"])


def test_load_raw_data_missing_empty_and_missing_columns(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.csv")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_data(empty_csv)

    bad_schema_csv = tmp_path / "bad_schema.csv"
    pd.DataFrame({"id": [1], "name": ["Only two cols"]}).to_csv(bad_schema_csv, index=False)
    with pytest.raises(KeyError):
        load_raw_data(bad_schema_csv)


def test_save_cleaned_data_creates_nonempty_csv(tmp_path: Path) -> None:
    cleaned, _ = clean_listings_data(_sample_df())
    out = save_cleaned_data(cleaned, tmp_path / "processed" / "out.csv")
    assert out.exists()
    assert out.stat().st_size > 0
    reloaded = pd.read_csv(out)
    assert len(reloaded) == len(cleaned)


def test_compute_iqr_stats_detects_upper_outlier_and_handles_empty() -> None:
    series = pd.Series([100, 110, 115, 120, 125, 130, 500])
    stats = compute_iqr_stats(series)
    assert stats["count"] == 7
    assert stats["median"] == 120.0
    assert stats["outlier_count"] == 1
    assert stats["upper_limit"] < 500

    empty_stats = compute_iqr_stats(pd.Series([], dtype="float64"))
    assert empty_stats["count"] == 0
    assert empty_stats["outlier_count"] == 0
    assert empty_stats["q1"] is None


def test_eda_summary_denominators_hosts_and_charts(tmp_path: Path) -> None:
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

    # Verify minimum-nights denominator & 7-29 bucket
    mn = summary["minimum_nights_summary"]
    assert mn["non_null_count"] == 5
    assert mn["missing_count"] == 1
    assert mn["count_7_to_29_nights"] == 1
    assert mn["count_30_plus_nights"] == 2
    assert mn["pct_30_plus_nights"] == 40.0

    # Verify unique host counts vs listing counts
    hosts = summary["host_summary"]
    assert hosts["unique_hosts_count"] == 4
    assert hosts["hosts_with_10_plus_listings"] == 1
    assert hosts["listings_by_10_plus_hosts"] == 2

    charts = generate_charts(cleaned, summary, tmp_path / "charts")
    assert len(charts) == 6
    for path in charts:
        assert path.exists() and path.stat().st_size > 0


def test_gemini_skipped_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    result = generate_gemini_summary(
        {"dataset_overview": {}}, env_file=tmp_path / "missing.env"
    )
    assert result["status"] == "skipped"
    assert result["summary"] is None


def test_gemini_success_with_mock_client() -> None:
    valid_payload = json.dumps(
        {
            "executive_summary": "Total listings: 6.",
            "key_findings": ["5 listings have valid prices."],
            "business_implications": ["Missing prices often correlate with zero availability."],
            "recommendations": ["Segment analysis by room type."],
            "limitations": ["Small synthetic test sample."],
        }
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text=valid_payload)
        )
    )
    result = generate_gemini_summary(
        {"dataset_overview": {"total_listings": 6}}, client=fake_client
    )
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


def test_gemini_handles_client_init_failure_gracefully(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=fake-key-for-test\n", encoding="utf-8")

    import google.genai as genai_module

    def _bad_client(**kwargs):
        raise ValueError("client init failed")

    monkeypatch.setattr(genai_module, "Client", _bad_client)
    result = generate_gemini_summary({"dataset_overview": {}}, env_file=env_file)
    assert result["status"] == "error"
    assert "Invalid response" in result["message"] or "failed" in result["message"]


def test_validate_summary_payload_rejects_missing_fields() -> None:
    with pytest.raises(ValueError):
        validate_summary_payload(json.dumps({"executive_summary": "Only one field"}))


def test_run_pipeline_end_to_end_synthetic_without_llm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    raw_csv = tmp_path / "raw" / "listings.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    _sample_df().to_csv(raw_csv, index=False)

    processed_csv = tmp_path / "processed" / "listings_cleaned.csv"
    charts_dir = tmp_path / "outputs" / "charts"
    summary_file = tmp_path / "outputs" / "analysis_summary.json"
    report_file = tmp_path / "outputs" / "execution_report.txt"

    result = run_pipeline(
        raw_file=raw_csv,
        processed_file=processed_csv,
        charts_dir=charts_dir,
        summary_file=summary_file,
        report_file=report_file,
        skip_llm=True,
    )

    assert processed_csv.exists()
    assert summary_file.exists()
    assert report_file.exists()
    assert len(result["chart_paths"]) == 6
    assert result["gemini_result"]["status"] == "skipped"


def test_execution_report_uses_relative_project_paths() -> None:
    cleaning_report = {
        "raw": {"rows": 6, "columns": 16},
        "cleaned": {"rows": 6, "columns": 20},
        "data_quality": {"invalid_dates_coerced": 1, "rows_missing_price_preserved": 1},
        "output_file": _display_path(PROJECT_ROOT / "data" / "processed" / "listings_cleaned.csv"),
    }
    eda_summary = {
        "dataset_overview": {
            "priced_listings": 5,
            "priced_pct": 83.33,
            "overall_price_median": 200.0,
            "overall_price_mean": 692.0,
        },
        "key_findings": [{"title": "Sample", "detail": "Details"}],
    }
    report_text = build_execution_report(
        cleaning_report=cleaning_report,
        eda_summary=eda_summary,
        chart_paths=[],
        summary_file=PROJECT_ROOT / "outputs" / "analysis_summary.json",
        gemini_result={"status": "skipped", "message": "skipped"},
        gemini_file=PROJECT_ROOT / "outputs" / "gemini_summary.json",
    )

    assert "C:\\Users\\" not in report_text
    assert "data/processed/listings_cleaned.csv" in report_text
    assert "outputs/analysis_summary.json" in report_text
    assert "outputs/gemini_summary.json" in report_text


def test_eda_handles_no_valid_prices_safely(tmp_path: Path) -> None:
    raw = _sample_df().assign(price=None)
    cleaned, _ = clean_listings_data(raw)
    summary = compute_eda_summary(cleaned)
    charts = generate_charts(cleaned, summary, tmp_path / "charts_no_price")

    assert summary["dataset_overview"]["priced_listings"] == 0
    assert summary["dataset_overview"]["overall_price_median"] is None
    assert all("$None" not in f["detail"] and "None days" not in f["detail"] for f in summary["key_findings"])
    # Skips price-dependent charts 02, 03, 05, 06; keeps 01 and 04.
    assert [p.name for p in charts] == [
        "01_room_type_distribution.png",
        "04_availability_distribution.png",
    ]


def test_eda_handles_no_valid_coordinates_safely(tmp_path: Path) -> None:
    raw = _sample_df().assign(latitude=None, longitude=None)
    cleaned, _ = clean_listings_data(raw)
    summary = compute_eda_summary(cleaned)
    charts = generate_charts(cleaned, summary, tmp_path / "charts_no_coords")

    assert len(charts) == 5
    assert all(p.name != "06_geographic_price_map.png" for p in charts)


def test_eda_handles_empty_dataframe_safely(tmp_path: Path) -> None:
    empty_raw = _sample_df().iloc[0:0].copy()
    cleaned, _ = clean_listings_data(empty_raw)
    summary = compute_eda_summary(cleaned)
    charts = generate_charts(cleaned, summary, tmp_path / "charts_empty")

    assert summary["dataset_overview"]["total_listings"] == 0
    assert summary["review_summary"]["unreviewed_pct"] == 0.0
    assert summary["license_summary"]["missing_pct"] == 0.0
    assert summary["key_findings"] == []
    assert charts == []


def test_eda_handles_all_missing_minimum_nights_safely(tmp_path: Path) -> None:
    raw = _sample_df().assign(minimum_nights=None)
    cleaned, _ = clean_listings_data(raw)
    summary = compute_eda_summary(cleaned)
    charts = generate_charts(cleaned, summary, tmp_path / "charts_no_min_nights")

    assert cleaned["is_long_term_min"].isna().all()
    assert summary["minimum_nights_summary"]["non_null_count"] == 0
    assert all(f["id"] != "finding_3" for f in summary["key_findings"])
    assert len(charts) == 6
