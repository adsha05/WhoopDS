import pandas as pd

files = [
    "users.csv",
    "daily_health.csv",
    "sleep_sessions.csv",
    "workouts.csv",
    "heart_rate_samples.csv"
]

for file in files:
    path = f"data/raw/{file}"
    df = pd.read_csv(path)

    print("\n" + "=" * 80)
    print(file)
    print("=" * 80)
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumns:", list(df.columns))