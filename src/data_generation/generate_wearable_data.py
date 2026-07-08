import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


RAW_DATA_DIR = "data/raw"


def create_directories():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)


def generate_users(n_users=1000):
    users = []

    for user_id in range(1, n_users + 1):
        age = np.random.randint(18, 65)
        sex = np.random.choice(["male", "female"])
        height_cm = np.random.normal(172, 10)
        weight_kg = np.random.normal(75, 15)

        fitness_level = np.random.choice(
            ["low", "medium", "high"],
            p=[0.30, 0.50, 0.20]
        )

        if fitness_level == "high":
            max_hr = 205 - age + np.random.normal(0, 5)
            baseline_hrv = np.random.normal(70, 15)
            baseline_rhr = np.random.normal(52, 6)
        elif fitness_level == "medium":
            max_hr = 200 - age + np.random.normal(0, 6)
            baseline_hrv = np.random.normal(52, 13)
            baseline_rhr = np.random.normal(61, 7)
        else:
            max_hr = 195 - age + np.random.normal(0, 7)
            baseline_hrv = np.random.normal(38, 10)
            baseline_rhr = np.random.normal(70, 8)

        users.append({
            "user_id": user_id,
            "age": age,
            "sex": sex,
            "height_cm": round(height_cm, 1),
            "weight_kg": round(weight_kg, 1),
            "fitness_level": fitness_level,
            "max_hr": round(max_hr, 1),
            "baseline_hrv": round(max(10, baseline_hrv), 1),
            "baseline_rhr": round(max(35, baseline_rhr), 1),
            "device_version": np.random.choice(["WHOOP_4_STYLE", "WHOOP_5_STYLE"]),
            "signup_date": "2025-12-01"
        })

    return pd.DataFrame(users)


def calculate_strain(avg_hr, max_hr, duration_minutes):
    intensity = avg_hr / max_hr
    raw_score = duration_minutes * (intensity ** 2.2)
    strain = 21 * (1 - np.exp(-raw_score / 180))
    return float(np.clip(strain, 0, 21))


def generate_daily_health(users_df, start_date="2026-01-01", n_days=90):
    rows = []

    dates = pd.date_range(start_date, periods=n_days)

    for _, user in users_df.iterrows():
        user_id = user["user_id"]
        baseline_hrv = user["baseline_hrv"]
        baseline_rhr = user["baseline_rhr"]
        max_hr = user["max_hr"]
        fitness_level = user["fitness_level"]

        for date in dates:
            day_of_week = date.dayofweek
            is_weekend = day_of_week in [5, 6]

            sleep_hours = np.random.normal(7.2, 1.1)
            if is_weekend:
                sleep_hours += np.random.normal(0.4, 0.4)

            sleep_hours = np.clip(sleep_hours, 3.5, 10.5)

            sleep_consistency = np.random.uniform(60, 100)
            sleep_performance = (
                60
                + 5.5 * (sleep_hours - 6.5)
                + 0.18 * sleep_consistency
                + np.random.normal(0, 6)
            )
            sleep_performance = np.clip(sleep_performance, 0, 100)

            workout_flag = np.random.choice([0, 1], p=[0.55, 0.45])

            if workout_flag:
                if fitness_level == "high":
                    workout_duration = np.random.normal(65, 20)
                    avg_hr = np.random.normal(max_hr * 0.72, 10)
                elif fitness_level == "medium":
                    workout_duration = np.random.normal(45, 18)
                    avg_hr = np.random.normal(max_hr * 0.68, 12)
                else:
                    workout_duration = np.random.normal(30, 15)
                    avg_hr = np.random.normal(max_hr * 0.62, 12)

                workout_duration = np.clip(workout_duration, 10, 150)
                avg_hr = np.clip(avg_hr, 90, max_hr)
                strain_score = calculate_strain(avg_hr, max_hr, workout_duration)
            else:
                workout_duration = 0
                avg_hr = 0
                strain_score = np.random.uniform(1, 6)

            hrv_rmssd = (
                baseline_hrv
                + 1.2 * (sleep_hours - 7)
                - 0.7 * max(strain_score - 10, 0)
                + np.random.normal(0, 8)
            )
            hrv_rmssd = np.clip(hrv_rmssd, 8, 180)

            resting_hr = (
                baseline_rhr
                - 0.25 * (sleep_hours - 7)
                + 0.35 * max(strain_score - 10, 0)
                + np.random.normal(0, 4)
            )
            resting_hr = np.clip(resting_hr, 35, 110)

            skin_temp_delta = np.random.normal(0, 0.25)

            # Occasionally simulate illness/stress signal
            illness_flag = np.random.choice([0, 1], p=[0.97, 0.03])
            if illness_flag:
                skin_temp_delta += np.random.uniform(0.6, 1.4)
                resting_hr += np.random.uniform(4, 10)
                hrv_rmssd -= np.random.uniform(8, 20)

            spo2 = np.random.normal(97.5, 1.0)
            spo2 = np.clip(spo2, 90, 100)

            respiratory_rate = np.random.normal(15.5, 1.2)
            respiratory_rate = np.clip(respiratory_rate, 10, 24)

            data_completeness = np.random.uniform(0.85, 1.0)
            if np.random.random() < 0.04:
                data_completeness = np.random.uniform(0.35, 0.75)

            recovery_score = (
                70
                + 0.42 * (hrv_rmssd - baseline_hrv)
                - 0.95 * (resting_hr - baseline_rhr)
                + 0.22 * (sleep_performance - 75)
                - 1.25 * max(strain_score - 10, 0)
                - 8.0 * abs(skin_temp_delta)
                + 0.8 * (spo2 - 97)
                - 12 * illness_flag
                + np.random.normal(0, 5)
            )

            recovery_score = np.clip(recovery_score, 0, 100)

            if recovery_score >= 67:
                recovery_zone = "green"
            elif recovery_score >= 34:
                recovery_zone = "yellow"
            else:
                recovery_zone = "red"

            rows.append({
                "user_id": user_id,
                "date": date.date(),
                "cycle_id": f"{user_id}_{date.strftime('%Y%m%d')}",
                "sleep_hours": round(sleep_hours, 2),
                "sleep_performance": round(sleep_performance, 2),
                "sleep_consistency": round(sleep_consistency, 2),
                "workout_flag": workout_flag,
                "workout_duration_minutes": round(workout_duration, 2),
                "avg_workout_hr": round(avg_hr, 2),
                "strain_score": round(strain_score, 2),
                "hrv_rmssd": round(hrv_rmssd, 2),
                "resting_hr": round(resting_hr, 2),
                "skin_temp_delta": round(skin_temp_delta, 2),
                "spo2": round(spo2, 2),
                "respiratory_rate": round(respiratory_rate, 2),
                "data_completeness": round(data_completeness, 3),
                "illness_flag": illness_flag,
                "recovery_score": round(recovery_score, 2),
                "recovery_zone": recovery_zone
            })

    return pd.DataFrame(rows)


def generate_sleep_sessions(daily_df):
    rows = []

    for _, row in daily_df.iterrows():
        sleep_start = pd.to_datetime(row["date"]) - pd.Timedelta(hours=np.random.uniform(0.5, 1.5))
        sleep_start = sleep_start + pd.Timedelta(hours=23)

        sleep_end = sleep_start + pd.Timedelta(hours=row["sleep_hours"])

        awake_minutes = max(5, np.random.normal(35, 18))
        rem_minutes = row["sleep_hours"] * 60 * np.random.uniform(0.18, 0.27)
        deep_minutes = row["sleep_hours"] * 60 * np.random.uniform(0.12, 0.23)
        light_minutes = row["sleep_hours"] * 60 - awake_minutes - rem_minutes - deep_minutes

        rows.append({
            "sleep_id": f"sleep_{row['cycle_id']}",
            "user_id": row["user_id"],
            "cycle_id": row["cycle_id"],
            "sleep_start": sleep_start,
            "sleep_end": sleep_end,
            "sleep_hours": row["sleep_hours"],
            "awake_minutes": round(awake_minutes, 2),
            "light_sleep_minutes": round(max(0, light_minutes), 2),
            "rem_sleep_minutes": round(max(0, rem_minutes), 2),
            "deep_sleep_minutes": round(max(0, deep_minutes), 2),
            "sleep_performance": row["sleep_performance"],
            "sleep_consistency": row["sleep_consistency"],
            "respiratory_rate": row["respiratory_rate"],
            "data_completeness": row["data_completeness"]
        })

    return pd.DataFrame(rows)


def generate_workouts(daily_df):
    workout_rows = daily_df[daily_df["workout_flag"] == 1].copy()
    rows = []

    activity_types = ["running", "cycling", "strength", "walking", "basketball", "yoga"]

    for _, row in workout_rows.iterrows():
        start_time = pd.to_datetime(row["date"]) + pd.Timedelta(hours=np.random.uniform(6, 20))
        end_time = start_time + pd.Timedelta(minutes=row["workout_duration_minutes"])

        max_hr_observed = row["avg_workout_hr"] + np.random.uniform(15, 45)

        rows.append({
            "workout_id": f"workout_{row['cycle_id']}",
            "user_id": row["user_id"],
            "cycle_id": row["cycle_id"],
            "activity_type": np.random.choice(activity_types),
            "start_time": start_time,
            "end_time": end_time,
            "duration_minutes": row["workout_duration_minutes"],
            "avg_hr": row["avg_workout_hr"],
            "max_hr_observed": round(max_hr_observed, 2),
            "strain_score": row["strain_score"],
            "data_completeness": row["data_completeness"]
        })

    return pd.DataFrame(rows)


def generate_heart_rate_samples(daily_df, sample_every_minutes=30):
    rows = []

    for _, row in daily_df.iterrows():
        date = pd.to_datetime(row["date"])

        for minute in range(0, 24 * 60, sample_every_minutes):
            timestamp = date + pd.Timedelta(minutes=minute)

            hour = timestamp.hour

            if 0 <= hour <= 6:
                hr = row["resting_hr"] + np.random.normal(2, 4)
                activity_state = "sleep"
            elif 7 <= hour <= 9:
                hr = row["resting_hr"] + np.random.normal(18, 8)
                activity_state = "morning"
            elif 10 <= hour <= 17:
                hr = row["resting_hr"] + np.random.normal(25, 12)
                activity_state = "daytime"
            elif 18 <= hour <= 21:
                hr = row["resting_hr"] + np.random.normal(22, 12)
                activity_state = "evening"
            else:
                hr = row["resting_hr"] + np.random.normal(8, 6)
                activity_state = "night"

            if row["workout_flag"] == 1 and np.random.random() < 0.08:
                hr = row["avg_workout_hr"] + np.random.normal(0, 12)
                activity_state = "workout"

            hr = np.clip(hr, 35, 210)

            rows.append({
                "user_id": row["user_id"],
                "cycle_id": row["cycle_id"],
                "timestamp": timestamp,
                "heart_rate": round(hr, 2),
                "activity_state": activity_state,
                "signal_quality": round(np.random.uniform(0.75, 1.0), 3),
                "data_completeness": row["data_completeness"]
            })

    return pd.DataFrame(rows)


def main():
    create_directories()

    print("Generating users...")
    users_df = generate_users(n_users=1000)

    print("Generating daily health data...")
    daily_df = generate_daily_health(users_df, n_days=90)

    print("Generating sleep sessions...")
    sleep_df = generate_sleep_sessions(daily_df)

    print("Generating workouts...")
    workouts_df = generate_workouts(daily_df)

    print("Generating heart-rate samples...")
    heart_rate_df = generate_heart_rate_samples(daily_df)

    users_df.to_csv(f"{RAW_DATA_DIR}/users.csv", index=False)
    daily_df.to_csv(f"{RAW_DATA_DIR}/daily_health.csv", index=False)
    sleep_df.to_csv(f"{RAW_DATA_DIR}/sleep_sessions.csv", index=False)
    workouts_df.to_csv(f"{RAW_DATA_DIR}/workouts.csv", index=False)
    heart_rate_df.to_csv(f"{RAW_DATA_DIR}/heart_rate_samples.csv", index=False)

    print("Data generation complete.")
    print(f"Users: {users_df.shape}")
    print(f"Daily health: {daily_df.shape}")
    print(f"Sleep sessions: {sleep_df.shape}")
    print(f"Workouts: {workouts_df.shape}")
    print(f"Heart-rate samples: {heart_rate_df.shape}")


if __name__ == "__main__":
    main()