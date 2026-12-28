"""Gemini API integration for summarizing aggregated Airbnb EDA findings.

Uses Google's current official `google-genai` Python SDK with structured JSON
output. Never sends raw listing rows — only aggregated, verified metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_SUMMARY_FILE = PROJECT_ROOT / "outputs" / "analysis_summary.json"
DEFAULT_GEMINI_OUTPUT = PROJECT_ROOT / "outputs" / "gemini_summary.json"
DEFAULT_MODEL = "gemini-2.5-flash"


class AnalyticalSummary(BaseModel):
    """Structured JSON schema returned by Gemini."""

    executive_summary: str = Field(
        description="Concise 2-4 sentence overview strictly grounded in the provided metrics."
    )
    key_findings: list[str] = Field(
        description="3-5 bullet points citing exact numbers from the provided analysis summary."
    )
    business_implications: list[str] = Field(
        description="Practical implications for hosts, guests, or marketplace analysts."
    )
    recommendations: list[str] = Field(
        description="Actionable next steps grounded in the observed data."
    )
    limitations: list[str] = Field(
        description="Data quality caveats such as missing prices, skewness, or lack of booking history."
    )


def _load_env_file(env_file: Path) -> None:
    """Load environment variables from .env if present (never overrides shell vars)."""
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)


def get_api_key(env_file: Path = DEFAULT_ENV_FILE) -> str | None:
    """Return GEMINI_API_KEY (or GOOGLE_API_KEY) without logging it."""
    _load_env_file(env_file)

    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value and not value.startswith("your_"):
            return value
    return None


def get_model_name(explicit_model: str | None = None, env_file: Path = DEFAULT_ENV_FILE) -> str:
    """Resolve the Gemini model name from CLI flag, environment, or default."""
    if explicit_model:
        return explicit_model.strip()
    _load_env_file(env_file)
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def build_prompt(summary: dict[str, Any]) -> str:
    """Construct a grounded prompt containing only aggregated EDA metrics."""
    compact_json = json.dumps(summary, indent=2)
    return (
        "Analyze the following AGGREGATED Airbnb exploratory data analysis report.\n\n"
        "STRICT RULES:\n"
        "1. Use ONLY the numbers, percentages, and categories present in the JSON below.\n"
        "2. Do NOT invent, estimate, or round away important statistics.\n"
        "3. Do NOT claim causality (for example, do not assert why regulations occurred "
        "beyond noting patterns observable in the data).\n"
        "4. Explicitly mention missing-price rows, skewed price distributions, and the lack "
        "of actual booking/revenue data inside limitations.\n\n"
        f"AGGREGATED_METRICS_JSON:\n{compact_json}"
    )


def _extract_response_text(response: Any) -> str:
    """Safely extract text content from a google-genai response object."""
    text = getattr(response, "text", None)
    if not text or not isinstance(text, str):
        raise ValueError("Gemini returned an empty or non-text response.")
    return text.strip()


def validate_summary_payload(raw_text: str) -> AnalyticalSummary:
    """Parse and validate JSON text against the AnalyticalSummary Pydantic schema."""
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Gemini response was not valid JSON: {exc.msg}") from exc

    try:
        return AnalyticalSummary.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Gemini JSON did not match expected schema: {exc}") from exc


def generate_gemini_summary(
    summary: dict[str, Any],
    model: str | None = None,
    env_file: Path = DEFAULT_ENV_FILE,
    client: Any | None = None,
) -> dict[str, Any]:
    """Generate a structured analytical summary via Gemini with safe error handling.

    Returns a dictionary with status in {'success', 'skipped', 'error'}.
    Passing an injected `client` makes unit testing easy without network calls.
    """
    selected_model = get_model_name(explicit_model=model, env_file=env_file)
    system_instruction = (
        "You are a careful senior data analyst writing an executive brief. "
        "Every number you cite must come directly from the provided JSON metrics."
    )
    prompt = build_prompt(summary)

    try:
        config: Any
        if client is None:
            api_key = get_api_key(env_file=env_file)
            if not api_key:
                return {
                    "status": "skipped",
                    "model": selected_model,
                    "message": (
                        "Gemini API key not configured. To enable AI summaries, copy "
                        ".env.example to .env and set GEMINI_API_KEY."
                    ),
                    "summary": None,
                }

            try:
                from google import genai
                from google.genai import types
            except ImportError:
                return {
                    "status": "error",
                    "model": selected_model,
                    "message": (
                        "The 'google-genai' package is not installed. "
                        "Install it with: python -m pip install google-genai"
                    ),
                    "summary": None,
                }

            client = genai.Client(api_key=api_key)
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=AnalyticalSummary,
            )
        else:
            try:
                from google.genai import types

                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=AnalyticalSummary,
                )
            except ImportError:
                config = {
                    "system_instruction": system_instruction,
                    "temperature": 0.2,
                    "response_mime_type": "application/json",
                }

        response = client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=config,
        )
        raw_text = _extract_response_text(response)
        validated = validate_summary_payload(raw_text)
        return {
            "status": "success",
            "model": selected_model,
            "message": "Gemini analytical summary generated successfully.",
            "summary": validated.model_dump(),
        }
    except ValueError as exc:
        return {
            "status": "error",
            "model": selected_model,
            "message": f"Invalid response from Gemini: {exc}",
            "summary": None,
        }
    except Exception as exc:  # noqa: BLE001 — catch SDK/network/auth/init errors gracefully
        # Never dump potential secrets or massive tracebacks to the user.
        error_type = type(exc).__name__
        return {
            "status": "error",
            "model": selected_model,
            "message": f"Gemini API call failed ({error_type}). Check your API key, quota, or network connection.",
            "summary": None,
        }


def save_gemini_result(
    result: dict[str, Any],
    output_file: Path = DEFAULT_GEMINI_OUTPUT,
) -> Path:
    """Save Gemini output payload to JSON."""
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out_path


def print_gemini_result(result: dict[str, Any]) -> None:
    """Print the Gemini summary or helpful fallback message."""
    print("\n=== GEMINI ANALYTICAL SUMMARY ===")
    status = result.get("status")
    print(f"Status: {status} | Model: {result.get('model')}")
    print(result.get("message", ""))

    parsed = result.get("summary")
    if status != "success" or not parsed:
        return

    print("\nExecutive Summary:")
    print(f"  {parsed['executive_summary']}")

    for section_key, title in [
        ("key_findings", "Key Findings"),
        ("business_implications", "Business Implications"),
        ("recommendations", "Recommendations"),
        ("limitations", "Limitations"),
    ]:
        print(f"\n{title}:")
        for item in parsed.get(section_key, []):
            print(f"  - {item}")


def main() -> None:
    """CLI entry point to summarize outputs/analysis_summary.json using Gemini."""
    parser = argparse.ArgumentParser(
        description="Generate a structured Gemini summary from aggregated Airbnb EDA metrics."
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
        help="Path to the aggregated EDA JSON summary.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_GEMINI_OUTPUT,
        help="Where to write the Gemini JSON summary when successful.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Optional Gemini model override (default: {DEFAULT_MODEL}).",
    )
    args = parser.parse_args()

    if not args.summary_file.exists():
        print(
            f"Summary file not found: {args.summary_file}\n"
            "Run data_exploration.py or main.py first."
        )
        return

    try:
        eda_summary = json.loads(args.summary_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Failed to read valid JSON from {args.summary_file}: {exc}")
        return

    result = generate_gemini_summary(eda_summary, model=args.model)
    print_gemini_result(result)

    if result["status"] == "success":
        saved = save_gemini_result(result, args.output_file)
        print(f"\nGemini summary saved at: {saved}")


if __name__ == "__main__":
    main()
