"""End-to-end runner for the Airbnb Data Explorer + Gemini application."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

# Support running both as `python src/main.py` and `python -m src.main`.
try:
    from .data_cleaning import (
        DEFAULT_PROCESSED_FILE,
        DEFAULT_RAW_FILE,
        _display_path,
        print_cleaning_report,
        run_cleaning_pipeline,
    )
    from .data_exploration import (
        DEFAULT_CHARTS_DIR,
        DEFAULT_SUMMARY_FILE,
        print_eda_report,
        run_exploration_pipeline,
    )
    from .gemini_cli import (
        DEFAULT_GEMINI_OUTPUT,
        generate_gemini_summary,
        print_gemini_result,
        save_gemini_result,
    )
except ImportError:
    from data_cleaning import (
        DEFAULT_PROCESSED_FILE,
        DEFAULT_RAW_FILE,
        _display_path,
        print_cleaning_report,
        run_cleaning_pipeline,
    )
    from data_exploration import (
        DEFAULT_CHARTS_DIR,
        DEFAULT_SUMMARY_FILE,
        print_eda_report,
        run_exploration_pipeline,
    )
    from gemini_cli import (
        DEFAULT_GEMINI_OUTPUT,
        generate_gemini_summary,
        print_gemini_result,
        save_gemini_result,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_FILE = PROJECT_ROOT / "outputs" / "execution_report.txt"


def build_execution_report(
    cleaning_report: dict[str, Any],
    eda_summary: dict[str, Any],
    chart_paths: list[Path],
    summary_file: Path,
    gemini_result: dict[str, Any],
    gemini_file: Path | None,
) -> str:
    """Format a concise text report capturing the full pipeline execution."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    overview = eda_summary["dataset_overview"]
    raw = cleaning_report["raw"]
    cleaned = cleaning_report["cleaned"]
    dq = cleaning_report["data_quality"]

    med_price = overview.get("overall_price_median")
    mean_price = overview.get("overall_price_mean")
    price_pair = (
        f"${med_price:,.2f} / ${mean_price:,.2f}"
        if med_price is not None and mean_price is not None
        else "N/A"
    )

    lines = [
        "DATA EXPLORER + GEMINI — EXECUTION REPORT",
        f"Run timestamp: {timestamp}",
        "-" * 50,
        f"Raw dataset shape       : ({raw['rows']:,}, {raw['columns']})",
        f"Cleaned dataset shape   : ({cleaned['rows']:,}, {cleaned['columns']})",
        f"Cleaned CSV output      : {_display_path(cleaning_report['output_file'])}",
        f"Invalid dates coerced   : {dq['invalid_dates_coerced']:,}",
        f"Missing prices kept     : {dq['rows_missing_price_preserved']:,}",
        f"Priced listings         : {overview['priced_listings']:,} ({overview['priced_pct']}%)",
        f"Median / Mean price     : {price_pair}",
        f"Charts generated        : {len(chart_paths)}",
        f"EDA JSON summary        : {_display_path(summary_file)}",
        f"Gemini status           : {gemini_result['status']} ({gemini_result['message']})",
    ]
    if gemini_file is not None:
        lines.append(f"Gemini JSON output      : {_display_path(gemini_file)}")

    lines.append("\nKEY DATA-BACKED FINDINGS:")
    for idx, finding in enumerate(eda_summary["key_findings"], start=1):
        lines.append(f"{idx}. {finding['title']}")
        lines.append(f"   {finding['detail']}")

    return "\n".join(lines) + "\n"


def run_pipeline(
    raw_file: Path = DEFAULT_RAW_FILE,
    processed_file: Path = DEFAULT_PROCESSED_FILE,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    summary_file: Path = DEFAULT_SUMMARY_FILE,
    gemini_output: Path = DEFAULT_GEMINI_OUTPUT,
    report_file: Path = DEFAULT_REPORT_FILE,
    skip_llm: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Execute cleaning, EDA, charting, optional Gemini summary, and reporting."""
    # 1. Load & Clean
    df_cleaned, cleaning_report = run_cleaning_pipeline(
        raw_file=raw_file,
        processed_file=processed_file,
    )
    print_cleaning_report(cleaning_report)

    # 2. Explore & Visualize
    eda_summary, chart_paths, saved_summary = run_exploration_pipeline(
        df=df_cleaned,
        charts_dir=charts_dir,
        summary_file=summary_file,
    )
    print_eda_report(eda_summary, chart_paths)

    # 3. Gemini Summary (optional / graceful fallback)
    gemini_saved_path: Path | None = None
    if skip_llm:
        gemini_result = {
            "status": "skipped",
            "model": model or "N/A",
            "message": "Gemini step skipped via --skip-llm flag.",
            "summary": None,
        }
    else:
        gemini_result = generate_gemini_summary(eda_summary, model=model)
        if gemini_result["status"] == "success":
            gemini_saved_path = save_gemini_result(gemini_result, gemini_output)

    print_gemini_result(gemini_result)

    # 4. Save Execution Report
    report_text = build_execution_report(
        cleaning_report=cleaning_report,
        eda_summary=eda_summary,
        chart_paths=chart_paths,
        summary_file=saved_summary,
        gemini_result=gemini_result,
        gemini_file=gemini_saved_path,
    )
    report_path = Path(report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nExecution report saved at: {report_path}")

    return {
        "cleaning_report": cleaning_report,
        "eda_summary": eda_summary,
        "chart_paths": chart_paths,
        "summary_file": saved_summary,
        "gemini_result": gemini_result,
        "gemini_file": gemini_saved_path,
        "report_file": report_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Airbnb Data Explorer + Gemini pipeline."
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the Gemini API summarization step.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the Gemini model name (e.g. gemini-2.5-flash).",
    )
    args = parser.parse_args()
    run_pipeline(skip_llm=args.skip_llm, model=args.model)


if __name__ == "__main__":
    main()
