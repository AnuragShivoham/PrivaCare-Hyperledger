
import numpy as np
import pandas as pd

try:
    from .config import GNBConfig
except ImportError:
    from config import GNBConfig


class PreprocessingError(ValueError):
    pass


def validate_feature_columns(df, config):
    required_columns = {
        "glucose_level",
        "stress_level",
        "heart_rate",
        "blood_pressure_systolic",
        "gender",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise PreprocessingError(
            f"Missing required feature columns: {sorted(missing_columns)}"
        )


def preprocess_features(
    df: pd.DataFrame,
    config: GNBConfig,
) -> np.ndarray:

    validate_feature_columns(df, config)

    numeric_columns = [
        "glucose_level",
        "stress_level",
        "heart_rate",
        "blood_pressure_systolic",
    ]

    numeric_data = df[numeric_columns].copy()

    for column in numeric_columns:
        numeric_data[column] = pd.to_numeric(
            numeric_data[column],
            errors="raise",
        )

    if numeric_data.isnull().any().any():
        raise PreprocessingError(
            "Missing numeric feature values detected."
        )

    if not np.isfinite(numeric_data.to_numpy()).all():
        raise PreprocessingError(
            "Non-finite numeric feature values detected."
        )

    # Normalize numeric features using configured bounds.
    for column in numeric_columns:

        lower, upper = config.feature_bounds[column]

        numeric_data[column] = (
            numeric_data[column].clip(lower, upper) - lower
        ) / (upper - lower)

    # Encode the original gender column.
    gender = df["gender"].astype(str).str.lower()

    valid_genders = {"female", "male"}

    if not set(gender.unique()).issubset(valid_genders):
        raise PreprocessingError(
            f"Unexpected gender values: {set(gender.unique())}"
        )

    gender_female = (gender == "female").astype(float)
    gender_male = (gender == "male").astype(float)

    encoded_gender = pd.DataFrame({
        "gender_female": gender_female,
        "gender_male": gender_male,
    }, index=df.index)

    # Reconstruct features in configured order.
    feature_data = pd.concat(
        [numeric_data, encoded_gender],
        axis=1,
    )

    feature_data = feature_data[config.feature_names]

    X = feature_data.to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise PreprocessingError(
            "Preprocessing generated non-finite values."
        )

    return X


def preprocess_single_sample(
    sample: dict,
    config: GNBConfig,
) -> np.ndarray:

    df = pd.DataFrame([sample])

    return preprocess_features(df, config)
