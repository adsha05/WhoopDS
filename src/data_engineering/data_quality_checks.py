import pandas as pd


def check_not_empty(df: pd.DataFrame, table_name: str) -> None:
    if df.empty:
        raise ValueError(f"{table_name} is empty")


def check_required_columns(df: pd.DataFrame, required_columns: list[str], table_name: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"{table_name} is missing columns: {missing}")


def check_null_rate(df: pd.DataFrame, column: str, max_null_rate: float, table_name: str) -> None:
    null_rate = df[column].isna().mean()

    if null_rate > max_null_rate:
        raise ValueError(
            f"{table_name}.{column} null rate too high: {null_rate:.2%}"
        )


def check_range(
    df: pd.DataFrame,
    column: str,
    min_value: float,
    max_value: float,
    table_name: str
) -> None:
    bad_rows = df[~df[column].between(min_value, max_value)]

    if len(bad_rows) > 0:
        raise ValueError(
            f"{table_name}.{column} has {len(bad_rows)} values outside "
            f"[{min_value}, {max_value}]"
        )


def validate_users(df: pd.DataFrame) -> None:
    table = "users"

    check_not_empty(df, table)
    check_required_columns(
        df,
        [
            "user_id",
            "age",
            "sex",
            "height_cm",
            "weight_kg",
            "fitness_level",
            "max_hr",
            "baseline_hrv",
            "baseline_rhr",
            "device_version",
        ],
        table,
    )

    check_range(df, "age", 18, 90, table)
    check_range(df, "height_cm", 120, 230, table)
    check_range(df, "weight_kg", 30, 250, table)
    check_range(df, "max_hr", 100, 220, table)


def validate_daily_health(df: pd.DataFrame) -> None:
    table = "daily_health"

    check_not_empty(df, table)
    check_required_columns(
        df,
        [
            "user_id",
            "date",
            "cycle_id",
            "sleep_hours",
            "sleep_performance",
            "strain_score",
            "hrv_rmssd",
            "resting_hr",
            "skin_temp_delta",
            "spo2",
            "respiratory_rate",
            "data_completeness",
            "recovery_score",
            "recovery_zone",
        ],
        table,
    )

    check_range(df, "sleep_hours", 0, 16, table)
    check_range(df, "sleep_performance", 0, 100, table)
    check_range(df, "strain_score", 0, 21, table)
    check_range(df, "hrv_rmssd", 1, 250, table)
    check_range(df, "resting_hr", 30, 130, table)
    check_range(df, "spo2", 80, 100, table)
    check_range(df, "respiratory_rate", 6, 35, table)
    check_range(df, "data_completeness", 0, 1, table)
    check_range(df, "recovery_score", 0, 100, table)


def validate_sleep_sessions(df: pd.DataFrame) -> None:
    table = "sleep_sessions"

    check_not_empty(df, table)
    check_required_columns(
        df,
        [
            "sleep_id",
            "user_id",
            "cycle_id",
            "sleep_start",
            "sleep_end",
            "sleep_hours",
            "awake_minutes",
            "light_sleep_minutes",
            "rem_sleep_minutes",
            "deep_sleep_minutes",
            "sleep_performance",
        ],
        table,
    )

    check_range(df, "sleep_hours", 0, 16, table)
    check_range(df, "sleep_performance", 0, 100, table)


def validate_workouts(df: pd.DataFrame) -> None:
    table = "workouts"

    check_not_empty(df, table)
    check_required_columns(
        df,
        [
            "workout_id",
            "user_id",
            "cycle_id",
            "activity_type",
            "start_time",
            "end_time",
            "duration_minutes",
            "avg_hr",
            "max_hr_observed",
            "strain_score",
        ],
        table,
    )

    check_range(df, "duration_minutes", 0, 300, table)
    check_range(df, "avg_hr", 0, 220, table)
    check_range(df, "max_hr_observed", 0, 230, table)
    check_range(df, "strain_score", 0, 21, table)


def validate_heart_rate_samples(df: pd.DataFrame) -> None:
    table = "heart_rate_samples"

    check_not_empty(df, table)
    check_required_columns(
        df,
        [
            "user_id",
            "cycle_id",
            "timestamp",
            "heart_rate",
            "activity_state",
            "signal_quality",
            "data_completeness",
        ],
        table,
    )

    check_range(df, "heart_rate", 30, 230, table)
    check_range(df, "signal_quality", 0, 1, table)
    check_range(df, "data_completeness", 0, 1, table)
