import numpy as np
import pandas as pd
import pytest

from federated.dp_fl.config import GNBConfig
from federated.dp_fl.preprocessing import (
    PreprocessingError,
    preprocess_features,
    preprocess_single_sample,
)


@pytest.fixture
def config():
    result = GNBConfig()
    result.validate()
    return result


@pytest.fixture
def raw_data():
    return pd.DataFrame({
        "glucose_level": [100.0, 400.0],
        "stress_level": [0.5, 1.2],
        "heart_rate": [80.0, 250.0],
        "blood_pressure_systolic": [120.0, 300.0],
        "gender": ["Female", "Male"],
        "health_event": [0, 1],
    })


def test_valid_preprocessing_and_clipping(config, raw_data):
    X = preprocess_features(raw_data, config)

    assert X.shape == (2, 6)
    assert np.isfinite(X).all()
    assert np.all((X >= 0) & (X <= 1))
    assert np.all(X[1, :4] == 1.0)
    assert np.array_equal(X[:, 4:], [[1, 0], [0, 1]])


def test_single_sample_preprocessing(config):
    sample = {
        "glucose_level": 100.0,
        "stress_level": 0.5,
        "heart_rate": 80.0,
        "blood_pressure_systolic": 120.0,
        "gender": "Female",
    }

    X = preprocess_single_sample(sample, config)
    assert X.shape == (1, 6)
    assert np.isfinite(X).all()


def test_missing_feature_rejected(config, raw_data):
    bad = raw_data.drop(columns=["heart_rate"])

    with pytest.raises(PreprocessingError, match="Missing required"):
        preprocess_features(bad, config)


def test_invalid_gender_rejected(config, raw_data):
    bad = raw_data.copy()
    bad.loc[0, "gender"] = "Unknown"

    with pytest.raises(PreprocessingError, match="Unexpected gender"):
        preprocess_features(bad, config)


def test_missing_numeric_value_rejected(config, raw_data):
    bad = raw_data.copy()
    bad.loc[0, "glucose_level"] = np.nan

    with pytest.raises(PreprocessingError):
        preprocess_features(bad, config)


def test_non_finite_numeric_value_rejected(config, raw_data):
    bad = raw_data.copy()
    bad.loc[0, "heart_rate"] = np.inf

    with pytest.raises(PreprocessingError):
        preprocess_features(bad, config)
