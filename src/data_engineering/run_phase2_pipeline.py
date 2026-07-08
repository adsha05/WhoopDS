from ingest_raw_data import run_ingestion
from clean_sensor_data import run_cleaning
from build_feature_tables import run_feature_build


def main():
    print("\nPHASE 2 PIPELINE STARTED")
    print("=" * 80)

    print("\nStep 1: Ingest raw data into bronze layer")
    run_ingestion()

    print("\nStep 2: Clean bronze data into silver layer")
    run_cleaning()

    print("\nStep 3: Build gold feature tables")
    run_feature_build()

    print("\nPHASE 2 PIPELINE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()