# PulseIQ Wearable Platform

Phase 1 creates a reproducible synthetic wearable dataset modeled after common
fitness-tracker signals. It includes user profiles, daily health and recovery,
sleep sessions, workouts, and intraday heart-rate samples.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Generate data

From this directory:

```bash
python src/data_generation/generate_wearable_data.py
```

The default run creates 1,000 users over 90 days in `data/raw/`:

- `users.csv`
- `daily_health.csv`
- `sleep_sessions.csv`
- `workouts.csv`
- `heart_rate_samples.csv`

For a smaller development run:

```bash
python src/data_generation/generate_wearable_data.py --users 20 --days 7
```

## Test

```bash
pytest
```

## Phase 2 data pipeline

Convert raw CSVs into typed Bronze Parquet tables, clean them into Silver, build
Gold daily and user feature tables, and run quality checks:

```bash
python -m src.data_engineering.run_phase2_pipeline
```

The quality report is written to `data/gold/data_quality_report.json`.

## Analytics and dashboard

Run the eight DuckDB SQL analyses and materialize their outputs:

```bash
python -m src.analytics.run_analytics_queries
```

Launch the dashboard:

```bash
streamlit run src/dashboard/app.py
```
