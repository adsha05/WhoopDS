import pandas as pd
import pytest

from src.data_generation.generate_wearable_data import (
    calculate_strain,
    generate_all,
)


def test_generate_all_writes_expected_datasets(tmp_path):
    datasets = generate_all(
        n_users=3,
        n_days=2,
        sample_every_minutes=60,
        output_dir=tmp_path,
        seed=7,
    )

    assert set(datasets) == {
        "users",
        "daily_health",
        "sleep_sessions",
        "workouts",
        "heart_rate_samples",
    }
    assert datasets["users"].shape == (3, 11)
    assert datasets["daily_health"].shape == (6, 19)
    assert datasets["sleep_sessions"].shape == (6, 14)
    assert datasets["heart_rate_samples"].shape == (144, 7)

    for name, expected in datasets.items():
        written = pd.read_csv(tmp_path / f"{name}.csv")
        assert written.shape == expected.shape


def test_generation_is_reproducible(tmp_path):
    first = generate_all(2, 2, sample_every_minutes=120, output_dir=tmp_path / "a", seed=9)
    second = generate_all(2, 2, sample_every_minutes=120, output_dir=tmp_path / "b", seed=9)

    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_strain_is_bounded_and_sampling_interval_is_valid(tmp_path):
    assert 0 <= calculate_strain(140, 190, 45) <= 21
    with pytest.raises(ValueError, match="positive divisor"):
        generate_all(1, 1, sample_every_minutes=17, output_dir=tmp_path)
