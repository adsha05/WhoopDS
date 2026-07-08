import subprocess


scripts = [
    "src/models/train_recovery_model.py",
    "src/models/train_recovery_zone_classifier.py",
    "src/models/train_sleep_model.py",
    "src/models/train_next_day_recovery_model.py",
]


def main():
    print("\nPHASE 4 DATA SCIENCE MODEL TRAINING STARTED")
    print("=" * 80)

    for script in scripts:
        print(f"\nRunning {script}")
        subprocess.run(["python", script], check=True)

    print("\nPHASE 4 DATA SCIENCE MODEL TRAINING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()