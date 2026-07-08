import os
import pandas as pd


REPORT_DIR = "src/models/reports"


def safe_read_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def main():
    report_files = {
        "Recovery Score Model": "recovery_model_metrics.csv",
        "Recovery Zone Classifier": "recovery_zone_classifier_metrics.csv",
        "Sleep Performance Model": "sleep_model_metrics.csv",
        "Next-Day Recovery Model": "next_day_recovery_model_metrics.csv",
    }

    print("\nMODEL EVALUATION SUMMARY")
    print("=" * 80)

    for title, file_name in report_files.items():
        path = os.path.join(REPORT_DIR, file_name)
        df = safe_read_csv(path)

        print(f"\n{title}")
        print("-" * 80)

        if df is None:
            print("Missing report.")
        else:
            print(df)


if __name__ == "__main__":
    main()