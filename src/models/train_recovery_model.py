import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "gold_daily_recovery_features.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = Path(__file__).resolve().parent / "reports"


def ensure_dirs():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    if not GOLD_PATH.is_file():
        raise FileNotFoundError(
            f"Missing Gold feature table: {GOLD_PATH}. "
            "Run `python -m src.data_engineering.build_feature_tables` first."
        )
    df = pd.read_parquet(GOLD_PATH)

    # Drop rows where rolling baselines are unavailable.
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

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def evaluate_regression(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)

    return {
        "model_name": name,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def main():
    ensure_dirs()

    df = load_data()
    numeric_features, categorical_features = get_features()

    X = df[numeric_features + categorical_features]
    y = df["recovery_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    candidate_models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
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

        metrics = evaluate_regression(name, y_test, preds)
        results.append(metrics)
        trained_pipelines[name] = pipeline

        print(metrics)

    results_df = pd.DataFrame(results).sort_values("mae")
    best_model_name = results_df.iloc[0]["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    print(f"\nBest model: {best_model_name}")

    model_path = MODEL_DIR / "recovery_model.pkl"
    metrics_path = REPORT_DIR / "recovery_model_metrics.csv"
    info_path = REPORT_DIR / "recovery_model_info.json"

    joblib.dump(best_pipeline, model_path)
    results_df.to_csv(metrics_path, index=False)

    model_info = {
        "target": "recovery_score",
        "best_model": best_model_name,
        "features": numeric_features + categorical_features,
        "metrics": results_df.to_dict(orient="records"),
    }

    with info_path.open("w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=4)

    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved model metadata to {info_path}")


if __name__ == "__main__":
    main()
