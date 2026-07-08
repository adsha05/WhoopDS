from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_DATA_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_DATA_DIR = PROJECT_ROOT / "data" / "gold"

# Backward-compatible aliases.
SILVER_DIR = SILVER_DATA_DIR
GOLD_DIR = GOLD_DATA_DIR


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_silver(
    table_name: str,
    silver_dir: str | Path = SILVER_DATA_DIR,
) -> pd.DataFrame:
    path = Path(silver_dir) / f"{table_name}.parquet"

    if not path.is_file():
        raise FileNotFoundError(f"Missing silver file: {path.resolve()}")
    return pd.read_parquet(path)


def write_gold(
    df: pd.DataFrame,
    table_name: str,
    gold_dir: str | Path = GOLD_DATA_DIR,
) -> None:
    path = Path(gold_dir) / f"{table_name}.parquet"
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)
    print(f"Saved gold table: {path.resolve()} | shape={df.shape}")


def build_user_baselines(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.sort_values(["user_id", "date"]).copy()

    # Shift first so today's target does not leak into today's baseline.
    daily["hrv_30d_baseline"] = (
        daily.groupby("user_id")["hrv_rmssd"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean())
    )

    daily["rhr_30d_baseline"] = (
        daily.groupby("user_id")["resting_hr"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean())
    )

    daily["sleep_30d_baseline"] = (
        daily.groupby("user_id")["sleep_hours"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean())
    )

    daily["strain_30d_baseline"] = (
        daily.groupby("user_id")["strain_score"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean())
    )

    baselines = daily[
        [
            "user_id",
            "date",
            "cycle_id",
            "hrv_30d_baseline",
            "rhr_30d_baseline",
            "sleep_30d_baseline",
            "strain_30d_baseline",
        ]
    ].copy()

    return baselines


def build_daily_recovery_features(
    users: pd.DataFrame,
    daily: pd.DataFrame,
    baselines: pd.DataFrame
) -> pd.DataFrame:
    df = daily.merge(
        users[
            [
                "user_id",
                "age",
                "sex",
                "height_cm",
                "weight_kg",
                "fitness_level",
                "max_hr",
                "device_version",
            ]
        ],
        on="user_id",
        how="left",
    )

    df = df.merge(
        baselines,
        on=["user_id", "date", "cycle_id"],
        how="left",
    )

    df = df.sort_values(["user_id", "date"]).copy()

    # Previous-day and next-day features.
    df["strain_yesterday"] = df.groupby("user_id")["strain_score"].shift(1)
    df["recovery_yesterday"] = df.groupby("user_id")["recovery_score"].shift(1)
    df["sleep_yesterday"] = df.groupby("user_id")["sleep_hours"].shift(1)
    df["next_day_recovery_score"] = df.groupby("user_id")["recovery_score"].shift(-1)

    # Delta-from-baseline features.
    df["hrv_delta_from_baseline"] = df["hrv_rmssd"] - df["hrv_30d_baseline"]
    df["rhr_delta_from_baseline"] = df["resting_hr"] - df["rhr_30d_baseline"]
    df["sleep_delta_from_baseline"] = df["sleep_hours"] - df["sleep_30d_baseline"]
    df["strain_delta_from_baseline"] = df["strain_score"] - df["strain_30d_baseline"]

    # Calendar features.
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["date"].dt.month

    # Simple flags.
    df["low_data_quality_flag"] = (df["data_completeness"] < 0.8).astype(int)
    df["high_strain_flag"] = (df["strain_score"] >= 15).astype(int)
    df["low_sleep_flag"] = (df["sleep_hours"] < 6).astype(int)
    df["elevated_temp_flag"] = (df["skin_temp_delta"].abs() >= 0.7).astype(int)

    return df


def build_sleep_features(sleep: pd.DataFrame) -> pd.DataFrame:
    df = sleep.copy()

    total_minutes = df["sleep_hours"] * 60

    df["awake_pct"] = df["awake_minutes"] / total_minutes
    df["light_sleep_pct"] = df["light_sleep_minutes"] / total_minutes
    df["rem_sleep_pct"] = df["rem_sleep_minutes"] / total_minutes
    df["deep_sleep_pct"] = df["deep_sleep_minutes"] / total_minutes

    df["sleep_efficiency"] = 1 - df["awake_pct"]
    df["low_sleep_quality_flag"] = (df["sleep_performance"] < 60).astype(int)

    return df


def build_workout_features(workouts: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    df = workouts.merge(
        users[["user_id", "max_hr", "fitness_level"]],
        on="user_id",
        how="left",
    )

    df["avg_hr_pct_max"] = df["avg_hr"] / df["max_hr"]
    df["max_hr_pct_max"] = df["max_hr_observed"] / df["max_hr"]

    df["workout_intensity_bucket"] = pd.cut(
        df["avg_hr_pct_max"],
        bins=[0, 0.6, 0.75, 0.9, 1.5],
        labels=["low", "moderate", "hard", "very_hard"],
    )

    return df


def build_heart_rate_windows(heart_rate: pd.DataFrame) -> pd.DataFrame:
    df = heart_rate.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour

    hourly = (
        df.groupby(["user_id", "cycle_id", "date", "hour"])
        .agg(
            avg_hr=("heart_rate", "mean"),
            min_hr=("heart_rate", "min"),
            max_hr=("heart_rate", "max"),
            hr_std=("heart_rate", "std"),
            avg_signal_quality=("signal_quality", "mean"),
            avg_data_completeness=("data_completeness", "mean"),
            samples_count=("heart_rate", "count"),
        )
        .reset_index()
    )

    return hourly


def build_feature_tables(
    silver_dir: str | Path = SILVER_DATA_DIR,
    gold_dir: str | Path = GOLD_DATA_DIR,
) -> dict[str, int]:
    """Build all Gold feature tables and return their row counts."""
    silver_dir, gold_dir = Path(silver_dir), Path(gold_dir)
    ensure_dir(gold_dir)

    users = read_silver("users", silver_dir)
    daily = read_silver("daily_health", silver_dir)
    sleep = read_silver("sleep_sessions", silver_dir)
    workouts = read_silver("workouts", silver_dir)
    heart_rate = read_silver("heart_rate_samples", silver_dir)

    daily["date"] = pd.to_datetime(daily["date"])

    baselines = build_user_baselines(daily)
    recovery_features = build_daily_recovery_features(users, daily, baselines)
    sleep_features = build_sleep_features(sleep)
    workout_features = build_workout_features(workouts, users)
    heart_rate_windows = build_heart_rate_windows(heart_rate)

    tables = {
        "gold_user_baselines": baselines,
        "gold_daily_recovery_features": recovery_features,
        "gold_sleep_features": sleep_features,
        "gold_workout_features": workout_features,
        "gold_heart_rate_hourly_windows": heart_rate_windows,
    }
    for table_name, frame in tables.items():
        write_gold(frame, table_name, gold_dir)
    return {table_name: len(frame) for table_name, frame in tables.items()}


def run_feature_build() -> dict[str, int]:
    """Backward-compatible entry point using the project data directories."""
    return build_feature_tables()


if __name__ == "__main__":
    run_feature_build()
