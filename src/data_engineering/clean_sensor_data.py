from pathlib import Path

import pandas as pd

try:
    from src.data_engineering.data_quality_checks import (
        validate_users,
        validate_daily_health,
        validate_sleep_sessions,
        validate_workouts,
        validate_heart_rate_samples,
    )
except ModuleNotFoundError:
    # Supports direct execution: python src/data_engineering/clean_sensor_data.py
    from data_quality_checks import (
        validate_users,
        validate_daily_health,
        validate_sleep_sessions,
        validate_workouts,
        validate_heart_rate_samples,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRONZE_DATA_DIR = PROJECT_ROOT / "data" / "bronze"
SILVER_DATA_DIR = PROJECT_ROOT / "data" / "silver"

# Backward-compatible aliases.
BRONZE_DIR = BRONZE_DATA_DIR
SILVER_DIR = SILVER_DATA_DIR


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_bronze(
    table_name: str,
    bronze_dir: str | Path = BRONZE_DATA_DIR,
) -> pd.DataFrame:
    path = Path(bronze_dir) / f"{table_name}.parquet"

    if not path.is_file():
        raise FileNotFoundError(f"Missing bronze file: {path.resolve()}")
    return pd.read_parquet(path)


def write_silver(
    df: pd.DataFrame,
    table_name: str,
    silver_dir: str | Path = SILVER_DATA_DIR,
) -> None:
    path = Path(silver_dir) / f"{table_name}.parquet"
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)
    print(f"Saved silver table: {path.resolve()} | shape={df.shape}")


def clean_users(bronze_dir: str | Path = BRONZE_DATA_DIR) -> pd.DataFrame:
    df = read_bronze("users", bronze_dir)

    df = df.drop_duplicates(subset=["user_id"]).copy()

    df["user_id"] = df["user_id"].astype(int)
    df["age"] = df["age"].astype(int)
    df["height_cm"] = df["height_cm"].astype(float)
    df["weight_kg"] = df["weight_kg"].astype(float)
    df["max_hr"] = df["max_hr"].astype(float)
    df["baseline_hrv"] = df["baseline_hrv"].astype(float)
    df["baseline_rhr"] = df["baseline_rhr"].astype(float)
    df["signup_date"] = pd.to_datetime(df["signup_date"])

    df["sex"] = df["sex"].str.lower().str.strip()
    df["fitness_level"] = df["fitness_level"].str.lower().str.strip()
    df["device_version"] = df["device_version"].str.upper().str.strip()

    df = df[
        df["age"].between(18, 100)
        & df["height_cm"].between(120, 230)
        & df["weight_kg"].between(30, 250)
        & df["max_hr"].between(100, 220)
        & df["sex"].isin(["male", "female"])
        & df["fitness_level"].isin(["low", "medium", "high"])
    ].copy()

    validate_users(df)

    return df


def clean_daily_health(bronze_dir: str | Path = BRONZE_DATA_DIR) -> pd.DataFrame:
    df = read_bronze("daily_health", bronze_dir)

    df = df.drop_duplicates(subset=["user_id", "date"]).copy()

    df["user_id"] = df["user_id"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    df["workout_flag"] = df["workout_flag"].astype(int)
    df["illness_flag"] = df["illness_flag"].astype(int)

    numeric_cols = [
        "sleep_hours",
        "sleep_performance",
        "sleep_consistency",
        "workout_duration_minutes",
        "avg_workout_hr",
        "strain_score",
        "hrv_rmssd",
        "resting_hr",
        "skin_temp_delta",
        "spo2",
        "respiratory_rate",
        "data_completeness",
        "recovery_score",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["recovery_zone"] = df["recovery_zone"].str.lower().str.strip()

    # Remove physiologically impossible rows.
    df = df[
        df["sleep_hours"].between(0, 16)
        & df["sleep_performance"].between(0, 100)
        & df["strain_score"].between(0, 21)
        & df["hrv_rmssd"].between(1, 250)
        & df["resting_hr"].between(30, 130)
        & df["spo2"].between(80, 100)
        & df["respiratory_rate"].between(6, 35)
        & df["data_completeness"].between(0, 1)
        & df["recovery_score"].between(0, 100)
    ].copy()

    validate_daily_health(df)

    return df


def clean_sleep_sessions(bronze_dir: str | Path = BRONZE_DATA_DIR) -> pd.DataFrame:
    df = read_bronze("sleep_sessions", bronze_dir)

    df = df.drop_duplicates(subset=["sleep_id"]).copy()

    df["user_id"] = df["user_id"].astype(int)
    df["sleep_start"] = pd.to_datetime(df["sleep_start"])
    df["sleep_end"] = pd.to_datetime(df["sleep_end"])

    numeric_cols = [
        "sleep_hours",
        "awake_minutes",
        "light_sleep_minutes",
        "rem_sleep_minutes",
        "deep_sleep_minutes",
        "sleep_performance",
        "sleep_consistency",
        "respiratory_rate",
        "data_completeness",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["sleep_hours"].between(0, 16)
        & df["sleep_performance"].between(0, 100)
        & df["data_completeness"].between(0, 1)
    ].copy()

    validate_sleep_sessions(df)

    return df


def clean_workouts(bronze_dir: str | Path = BRONZE_DATA_DIR) -> pd.DataFrame:
    df = read_bronze("workouts", bronze_dir)

    df = df.drop_duplicates(subset=["workout_id"]).copy()

    df["user_id"] = df["user_id"].astype(int)
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.to_datetime(df["end_time"])
    df["activity_type"] = df["activity_type"].str.lower().str.strip()

    numeric_cols = [
        "duration_minutes",
        "avg_hr",
        "max_hr_observed",
        "strain_score",
        "data_completeness",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["duration_minutes"].between(0, 300)
        & df["avg_hr"].between(0, 220)
        & df["max_hr_observed"].between(0, 230)
        & df["strain_score"].between(0, 21)
        & df["data_completeness"].between(0, 1)
    ].copy()

    validate_workouts(df)

    return df


def clean_heart_rate_samples(bronze_dir: str | Path = BRONZE_DATA_DIR) -> pd.DataFrame:
    df = read_bronze("heart_rate_samples", bronze_dir)

    df = df.drop_duplicates(subset=["user_id", "timestamp"]).copy()

    df["user_id"] = df["user_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["heart_rate"] = pd.to_numeric(df["heart_rate"], errors="coerce")
    df["signal_quality"] = pd.to_numeric(df["signal_quality"], errors="coerce")
    df["data_completeness"] = pd.to_numeric(df["data_completeness"], errors="coerce")
    df["activity_state"] = df["activity_state"].str.lower().str.strip()

    df = df[
        df["heart_rate"].between(30, 230)
        & df["signal_quality"].between(0, 1)
        & df["data_completeness"].between(0, 1)
    ].copy()

    validate_heart_rate_samples(df)

    return df


def clean_sensor_data(
    bronze_dir: str | Path = BRONZE_DATA_DIR,
    silver_dir: str | Path = SILVER_DATA_DIR,
) -> dict[str, int]:
    """Clean all Bronze tables, write Silver outputs, and return row counts."""
    bronze_dir, silver_dir = Path(bronze_dir), Path(silver_dir)
    ensure_dir(silver_dir)

    tables = {
        "users": clean_users(bronze_dir),
        "daily_health": clean_daily_health(bronze_dir),
        "sleep_sessions": clean_sleep_sessions(bronze_dir),
        "workouts": clean_workouts(bronze_dir),
        "heart_rate_samples": clean_heart_rate_samples(bronze_dir),
    }
    for table_name, frame in tables.items():
        write_silver(frame, table_name, silver_dir)
    return {table_name: len(frame) for table_name, frame in tables.items()}


def run_cleaning() -> dict[str, int]:
    """Backward-compatible entry point using the project data directories."""
    return clean_sensor_data()


if __name__ == "__main__":
    run_cleaning()
