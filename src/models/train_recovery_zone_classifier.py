import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


GOLD_PATH = "data/gold/gold_daily_recovery_features.parquet"
MODEL_DIR = "models"
REPORT_DIR = "src/models/reports"


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_data():
    df = pd.read_parquet(GOLD_PATH)

    df = df.dropna(
        subset=[
            "hrv_30d_baseline",
            "rhr_30d_baseline",
            "sleep_30d_baseline",
            "strain_30d_baseline",
            "strain_yesterday",
            "recovery_yesterday",
        ]
    ).copy()

    return df


def get_features():
    numeric_features = [
        "sleep_hours",
        "sleep_performance",
        "sleep_consistency",
        "strain_score",
        "strain_yesterday",
        "recovery_yesterday",
        "hrv_rmssd",
        "resting_hr",
        "skin_temp_delta",
        "spo2",
        "respiratory_rate",
        "data_completeness",
        "hrv_30d_baseline",
        "rhr_30d_baseline",
        "sleep_30d_baseline",
        "strain_30d_baseline",
        "hrv_delta_from_baseline",
        "rhr_delta_from_baseline",
        "sleep_delta_from_baseline",
        "strain_delta_from_baseline",
        "low_data_quality_flag",
        "high_strain_flag",
        "low_sleep_flag",
        "elevated_temp_flag",
        "age",
        "max_hr",
        "day_of_week",
        "is_weekend",
    ]

    categorical_features = [
        "sex",
        "fitness_level",
        "device_version",
    ]

    return numeric_features, categorical_features


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )


def evaluate_classification(name, y_true, y_pred):
    return {
        "model_name": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
    }


def main():
    ensure_dirs()

    df = load_data()
    numeric_features, categorical_features = get_features()

    X = df[numeric_features + categorical_features]
    y = df["recovery_zone"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    candidate_models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        ),
    }

    results = []
    trained_pipelines = {}

    for name, model in candidate_models.items():
        print(f"Training {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        metrics = evaluate_classification(name, y_test, preds)
        results.append(metrics)
        trained_pipelines[name] = pipeline

        print(metrics)

    results_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    best_model_name = results_df.iloc[0]["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    preds = best_pipeline.predict(X_test)

    report = classification_report(y_test, preds, output_dict=True)
    confusion = confusion_matrix(y_test, preds)

    joblib.dump(best_pipeline, f"{MODEL_DIR}/recovery_zone_classifier.pkl")

    results_df.to_csv(f"{REPORT_DIR}/recovery_zone_classifier_metrics.csv", index=False)

    with open(f"{REPORT_DIR}/recovery_zone_classification_report.json", "w") as f:
        json.dump(report, f, indent=4)

    pd.DataFrame(confusion).to_csv(
        f"{REPORT_DIR}/recovery_zone_confusion_matrix.csv",
        index=False,
    )

    print(f"\nBest model: {best_model_name}")
    print("Saved model to models/recovery_zone_classifier.pkl")


if __name__ == "__main__":
    main()