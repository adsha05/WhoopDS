"""Ingest raw wearable CSV files into typed Bronze Parquet tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

# Resolve paths from this file, not from the terminal's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
BRONZE_DATA_DIR = PROJECT_ROOT / "data" / "bronze"

# Backward-compatible names for code that imports RAW_DIR or BRONZE_DIR.
RAW_DIR = RAW_DATA_DIR
BRONZE_DIR = BRONZE_DATA_DIR

RAW_FILES = {
    "users": "users.csv",
    "daily_health": "daily_health.csv",
    "sleep_sessions": "sleep_sessions.csv",
    "workouts": "workouts.csv",
    "heart_rate_samples": "heart_rate_samples.csv",
}

EXPECTED_COLUMNS = {
    "users": {
        "user_id", "age", "sex", "height_cm", "weight_kg", "fitness_level",
        "max_hr", "baseline_hrv", "baseline_rhr", "device_version", "signup_date",
    },
    "daily_health": {
        "user_id", "date", "cycle_id", "sleep_hours", "sleep_performance",
        "sleep_consistency", "workout_flag", "workout_duration_minutes",
        "avg_workout_hr", "strain_score", "hrv_rmssd", "resting_hr",
        "skin_temp_delta", "spo2", "respiratory_rate", "data_completeness",
        "illness_flag", "recovery_score", "recovery_zone",
    },
    "sleep_sessions": {
        "sleep_id", "user_id", "cycle_id", "sleep_start", "sleep_end",
        "sleep_hours", "awake_minutes", "light_sleep_minutes",
        "rem_sleep_minutes", "deep_sleep_minutes", "sleep_performance",
        "sleep_consistency", "respiratory_rate", "data_completeness",
    },
    "workouts": {
        "workout_id", "user_id", "cycle_id", "activity_type", "start_time",
        "end_time", "duration_minutes", "avg_hr", "max_hr_observed",
        "strain_score", "data_completeness",
    },
    "heart_rate_samples": {
        "user_id", "cycle_id", "timestamp", "heart_rate", "activity_state",
        "signal_quality", "data_completeness",
    },
}


def _sql_path(path: Path) -> str:
    """Escape an absolute filesystem path for a DuckDB SQL string."""
    return str(path.resolve()).replace("'", "''")


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def validate_raw_files(raw_dir: Path = RAW_DATA_DIR) -> None:
    """Fail before ingestion if a raw file or required column is missing."""
    raw_dir = Path(raw_dir)
    errors: list[str] = []

    for table_name, file_name in RAW_FILES.items():
        input_path = raw_dir / file_name
        if not input_path.is_file():
            errors.append(f"missing file: {input_path}")
            continue

        columns = set(pd.read_csv(input_path, nrows=0).columns)
        missing_columns = sorted(EXPECTED_COLUMNS[table_name] - columns)
        if missing_columns:
            errors.append(f"{file_name} missing columns: {missing_columns}")

    if errors:
        raise ValueError("Raw data validation failed:\n- " + "\n- ".join(errors))


def ingest_file(
    table_name: str,
    file_name: str,
    raw_dir: Path = RAW_DATA_DIR,
    bronze_dir: Path = BRONZE_DATA_DIR,
) -> int:
    """Ingest one CSV with DuckDB so large files are not loaded into Python memory."""
    if table_name not in RAW_FILES:
        raise ValueError(f"Unknown raw table: {table_name}")

    input_path = Path(raw_dir) / file_name
    output_path = Path(bronze_dir) / f"{table_name}.parquet"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing raw file: {input_path.resolve()}")

    ensure_dir(output_path.parent)
    source = _sql_path(input_path)
    destination = _sql_path(output_path)
    print(f"Ingesting {input_path.resolve()}...")

    with duckdb.connect() as connection:
        connection.execute(
            f"""
            COPY (
                SELECT *, current_timestamp AS ingested_at
                FROM read_csv_auto('{source}', header = true, sample_size = -1)
            )
            TO '{destination}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        row_count = connection.execute(
            f"SELECT count(*) FROM read_parquet('{destination}')"
        ).fetchone()[0]

    print(f"Saved bronze table: {output_path.resolve()} | rows={row_count}")
    return row_count


def ingest_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    bronze_dir: Path = BRONZE_DATA_DIR,
) -> dict[str, int]:
    """Validate and ingest all five raw datasets."""
    raw_dir, bronze_dir = Path(raw_dir), Path(bronze_dir)
    validate_raw_files(raw_dir)
    ensure_dir(bronze_dir)
    return {
        table_name: ingest_file(table_name, file_name, raw_dir, bronze_dir)
        for table_name, file_name in RAW_FILES.items()
    }


def run_ingestion() -> dict[str, int]:
    """Backward-compatible entry point using the project data directories."""
    return ingest_raw_data()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--bronze-dir", type=Path, default=BRONZE_DATA_DIR)
    args = parser.parse_args()
    counts = ingest_raw_data(args.raw_dir, args.bronze_dir)
    print(f"Bronze ingestion complete: {counts}")


if __name__ == "__main__":
    main()
