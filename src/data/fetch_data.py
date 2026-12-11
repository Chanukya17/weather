"""
src/data/fetch_data.py
======================
Downloads hourly historical weather data from the Open-Meteo Archive API
(https://archive-api.open-meteo.com) — no API key required.

Usage (CLI):
    python -m src.data.fetch_data
    python -m src.data.fetch_data --city "Mumbai" --lat 19.0760 --lon 72.8777
    python -m src.data.fetch_data --start 2019-01-01 --end 2024-01-01
    python -m src.data.fetch_data --output data/raw/mumbai.csv

Fetched variables (hourly):
    temperature_2m, relative_humidity_2m, surface_pressure,
    wind_speed_10m, precipitation, cloud_cover
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("fetch_data")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
]

DEFAULT_CITY = "Bengaluru"
DEFAULT_LAT = 12.9716
DEFAULT_LON = 77.5946
DEFAULT_YEARS_BACK = 5

# Retry configuration
MAX_RETRIES = 5
BACKOFF_BASE = 2.0  # seconds; delay = BACKOFF_BASE ** attempt


# ---------------------------------------------------------------------------
# Core fetching logic
# ---------------------------------------------------------------------------

def _build_params(
    lat: float,
    lon: float,
    start: str,
    end: str,
    timezone: str = "auto",
) -> dict:
    return {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": timezone,
        "wind_speed_unit": "ms",   # metres per second
    }


def fetch_raw_json(
    lat: float,
    lon: float,
    start: str,
    end: str,
    timeout: float = 60.0,
) -> dict:
    """
    Call the Open-Meteo Archive API with exponential-backoff retries.

    Returns the parsed JSON dict on success.
    Raises RuntimeError after MAX_RETRIES exhausted.
    """
    params = _build_params(lat, lon, start, end)
    log.info("Requesting Open-Meteo Archive: lat=%s lon=%s %s → %s", lat, lon, start, end)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.get(BASE_URL, params=params)

            if response.status_code == 200:
                log.info("API responded 200 OK (attempt %d/%d)", attempt, MAX_RETRIES)
                return response.json()

            # 429 = rate-limited; 5xx = server error — both are retryable
            if response.status_code in {429, 500, 502, 503, 504}:
                wait = BACKOFF_BASE ** attempt
                log.warning(
                    "HTTP %d — retrying in %.1fs (attempt %d/%d)",
                    response.status_code, wait, attempt, MAX_RETRIES,
                )
                time.sleep(wait)
                continue

            # Non-retryable client error
            response.raise_for_status()

        except httpx.TimeoutException:
            wait = BACKOFF_BASE ** attempt
            log.warning("Request timed out — retrying in %.1fs (attempt %d/%d)", wait, attempt, MAX_RETRIES)
            time.sleep(wait)

        except httpx.RequestError as exc:
            wait = BACKOFF_BASE ** attempt
            log.warning("Network error (%s) — retrying in %.1fs (attempt %d/%d)", exc, wait, attempt, MAX_RETRIES)
            time.sleep(wait)

    raise RuntimeError(f"Failed to fetch data after {MAX_RETRIES} attempts.")


def parse_to_dataframe(raw: dict) -> pd.DataFrame:
    """
    Convert the Open-Meteo JSON response into a tidy pandas DataFrame
    with a DatetimeTZAware index named 'timestamp'.
    """
    hourly = raw.get("hourly", {})
    if not hourly:
        raise ValueError("API response contains no 'hourly' data.")

    df = pd.DataFrame(hourly)

    # Parse and set the timestamp index
    df["timestamp"] = pd.to_datetime(df["time"], utc=False)
    df = df.drop(columns=["time"]).set_index("timestamp")

    # Enforce consistent column order
    expected_cols = HOURLY_VARIABLES
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"API response missing columns: {missing}")

    return df[expected_cols]


def audit_dataframe(df: pd.DataFrame, city: str) -> None:
    """Log row count, date range, and per-column missing-value summary."""
    log.info("── Data audit for %s ──────────────────────────", city)
    log.info("  Rows      : %d", len(df))
    log.info("  Date range: %s → %s", df.index.min(), df.index.max())

    null_counts = df.isnull().sum()
    total_nulls = null_counts.sum()

    if total_nulls == 0:
        log.info("  Missing   : none ✓")
    else:
        log.warning("  Missing values detected:")
        for col, n in null_counts[null_counts > 0].items():
            pct = 100.0 * n / len(df)
            log.warning("    %-30s %5d rows  (%.2f%%)", col, n, pct)

    log.info("────────────────────────────────────────────────")


def save_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    log.info("Saved %d rows → %s", len(df), output_path.resolve())


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def download_weather(
    city: str = DEFAULT_CITY,
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    start: str | None = None,
    end: str | None = None,
    output: Path | str = Path("data/raw/weather_hourly.csv"),
) -> pd.DataFrame:
    """
    Full pipeline: fetch → parse → audit → save.

    Parameters
    ----------
    city   : Human-readable label (used only for logging).
    lat    : Latitude  (decimal degrees).
    lon    : Longitude (decimal degrees).
    start  : ISO date string "YYYY-MM-DD"; defaults to 5 years ago.
    end    : ISO date string "YYYY-MM-DD"; defaults to yesterday.
    output : Destination CSV path.

    Returns
    -------
    pd.DataFrame with DatetimeIndex and 6 feature columns.
    """
    today = date.today()
    if end is None:
        end = (today - timedelta(days=1)).isoformat()
    if start is None:
        start = (today - timedelta(days=DEFAULT_YEARS_BACK * 365)).isoformat()

    log.info("City: %s | lat=%.4f lon=%.4f | %s → %s", city, lat, lon, start, end)

    raw = fetch_raw_json(lat, lon, start, end)
    df = parse_to_dataframe(raw)
    audit_dataframe(df, city)
    save_csv(df, Path(output))

    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    today = date.today()
    default_end = (today - timedelta(days=1)).isoformat()
    default_start = (today - timedelta(days=DEFAULT_YEARS_BACK * 365)).isoformat()

    p = argparse.ArgumentParser(
        prog="fetch_data",
        description=(
            "Download hourly historical weather data from Open-Meteo "
            "and save to CSV."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    location = p.add_argument_group("Location")
    location.add_argument(
        "--city",
        default=DEFAULT_CITY,
        help="Human-readable city name (used for logging only).",
    )
    location.add_argument(
        "--lat",
        type=float,
        default=DEFAULT_LAT,
        help="Latitude in decimal degrees.",
    )
    location.add_argument(
        "--lon",
        type=float,
        default=DEFAULT_LON,
        help="Longitude in decimal degrees.",
    )

    dates = p.add_argument_group("Date range")
    dates.add_argument(
        "--start",
        default=default_start,
        metavar="YYYY-MM-DD",
        help="Start date (inclusive).",
    )
    dates.add_argument(
        "--end",
        default=default_end,
        metavar="YYYY-MM-DD",
        help="End date (inclusive).",
    )

    p.add_argument(
        "--output",
        default="data/raw/weather_hourly.csv",
        metavar="PATH",
        help="Destination CSV file path.",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )

    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Adjust log level from CLI flag
    logging.getLogger().setLevel(args.log_level)
    log.setLevel(args.log_level)

    try:
        download_weather(
            city=args.city,
            lat=args.lat,
            lon=args.lon,
            start=args.start,
            end=args.end,
            output=Path(args.output),
        )
    except Exception as exc:
        log.error("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
