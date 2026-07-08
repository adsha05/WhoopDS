"""Execute analytics SQL files against Silver and Gold Parquet tables."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = Path(__file__).resolve().parent / "sql"
DATA_DIR = PROJECT_ROOT / "data"
ANALYTICS_DIR = DATA_DIR / "analytics"

VIEW_FILES = {
    "silver_users": DATA_DIR / "silver" / "users.parquet",
    "silver_daily_health": DATA_DIR / "silver" / "daily_health.parquet",
    "silver_sleep_sessions": DATA_DIR / "silver" / "sleep_sessions.parquet",
    "silver_workouts": DATA_DIR / "silver" / "workouts.parquet",
    "gold_daily_recovery_features": (
        DATA_DIR / "gold" / "gold_daily_recovery_features.parquet"
    ),
}


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def register_views(connection: duckdb.DuckDBPyConnection) -> None:
    """Expose required Parquet datasets as SQL views."""
    missing = [str(path) for path in VIEW_FILES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Analytics inputs are missing. Run Phase 2 first:\n- " + "\n- ".join(missing)
        )
    for view_name, path in VIEW_FILES.items():
        connection.execute(
            f"CREATE OR REPLACE VIEW {view_name} AS "
            f"SELECT * FROM read_parquet('{_sql_path(path)}')"
        )


def run_analytics_queries(
    sql_dir: Path = SQL_DIR,
    output_dir: Path = ANALYTICS_DIR,
) -> dict[str, int]:
    """Run every numbered SQL file and save each result as CSV and Parquet."""
    sql_dir, output_dir = Path(sql_dir), Path(output_dir)
    query_files = sorted(sql_dir.glob("[0-9][0-9]_*.sql"))
    if not query_files:
        raise FileNotFoundError(f"No analytics SQL files found in {sql_dir.resolve()}")
    output_dir.mkdir(parents=True, exist_ok=True)

    row_counts: dict[str, int] = {}
    with duckdb.connect() as connection:
        register_views(connection)
        for query_file in query_files:
            result = connection.execute(query_file.read_text(encoding="utf-8")).fetchdf()
            output_name = query_file.stem
            result.to_csv(output_dir / f"{output_name}.csv", index=False)
            result.to_parquet(output_dir / f"{output_name}.parquet", index=False)
            row_counts[output_name] = len(result)
            print(f"{output_name}: {len(result):,} rows")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queries": row_counts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return row_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path, default=SQL_DIR)
    parser.add_argument("--output-dir", type=Path, default=ANALYTICS_DIR)
    args = parser.parse_args()
    counts = run_analytics_queries(args.sql_dir, args.output_dir)
    print(f"Analytics build complete: {len(counts)} queries")


if __name__ == "__main__":
    main()
