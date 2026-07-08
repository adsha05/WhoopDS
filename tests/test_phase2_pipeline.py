from src.data_engineering.run_phase2_pipeline import run_phase2_pipeline
from src.data_generation.generate_wearable_data import generate_all


def test_phase2_pipeline_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    bronze = tmp_path / "bronze"
    silver = tmp_path / "silver"
    gold = tmp_path / "gold"
    generated = generate_all(
        n_users=5,
        n_days=4,
        sample_every_minutes=120,
        output_dir=raw,
        seed=21,
    )

    result = run_phase2_pipeline(raw, bronze, silver, gold)

    assert result["quality_status"] == "passed"
    assert result["bronze_row_counts"]["daily_health"] == 20
    assert result["silver_row_counts"]["daily_health"] == 20
    assert result["gold_row_counts"] == {
        "user_daily_features": 20,
        "user_summary_features": 5,
    }
    assert result["bronze_row_counts"]["heart_rate_samples"] == len(
        generated["heart_rate_samples"]
    )
    assert (gold / "data_quality_report.json").is_file()
