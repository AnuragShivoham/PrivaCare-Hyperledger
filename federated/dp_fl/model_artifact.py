"""Versioned, portable JSON artifacts for MediBELL federated DP-GNB."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

try:
    from .config import GNBConfig
    from .server import GlobalGNBModel
except ImportError:
    from config import GNBConfig
    from server import GlobalGNBModel


ARTIFACT_SCHEMA_VERSION = 1
MODEL_TYPE = "GaussianNaiveBayes"
PREPROCESSING_VERSION = 1


class ModelArtifactError(ValueError):
    """Raised when a model artifact is invalid or incompatible."""


def _validate_model(model, config):
    config.validate()

    classes = np.asarray(model.classes)
    priors = np.asarray(model.class_priors, dtype=np.float64)
    means = np.asarray(model.means, dtype=np.float64)
    variances = np.asarray(model.variances, dtype=np.float64)

    n_classes = len(config.class_labels)
    n_features = len(config.feature_names)

    if classes.shape != (n_classes,):
        raise ModelArtifactError("Invalid model classes shape")

    if classes.tolist() != config.class_labels:
        raise ModelArtifactError("Model classes do not match configuration")

    if list(model.feature_names) != config.feature_names:
        raise ModelArtifactError(
            "Model feature order does not match configuration"
        )

    if priors.shape != (n_classes,):
        raise ModelArtifactError("Invalid class priors shape")

    if means.shape != (n_classes, n_features):
        raise ModelArtifactError("Invalid model means shape")

    if variances.shape != (n_classes, n_features):
        raise ModelArtifactError("Invalid model variances shape")

    for name, array in (
        ("class priors", priors),
        ("means", means),
        ("variances", variances),
    ):
        if not np.isfinite(array).all():
            raise ModelArtifactError(f"Non-finite values in {name}")

    if np.any(priors < 0) or not np.isclose(priors.sum(), 1.0, atol=1e-8):
        raise ModelArtifactError("Invalid class priors")

    if np.any(variances <= 0):
        raise ModelArtifactError("Model variances must be positive")

    if not np.isfinite(config.variance_floor) or config.variance_floor <= 0:
        raise ModelArtifactError("Invalid variance floor")


def save_model_artifact(
    model: GlobalGNBModel,
    path,
    config: GNBConfig,
    training_metadata=None,
):
    """Validate, atomically save, and SHA-256 hash the exact JSON bytes."""

    _validate_model(model, config)

    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "preprocessing_version": PREPROCESSING_VERSION,
        "classes": np.asarray(model.classes).tolist(),
        "class_priors": np.asarray(model.class_priors).tolist(),
        "feature_names": list(model.feature_names),
        "means": np.asarray(model.means, dtype=np.float64).tolist(),
        "variances": np.asarray(model.variances, dtype=np.float64).tolist(),
        "preprocessing": {
            "feature_bounds": {
                name: list(config.feature_bounds[name])
                for name in config.feature_names
            },
        },
        "variance_floor": float(config.variance_floor),
        "training_metadata": training_metadata or {},
    }

    try:
        encoded = json.dumps(
            artifact,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModelArtifactError(
            "Artifact metadata is not JSON serializable"
        ) from exc

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)

        os.replace(temporary_path, destination)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    exact_bytes = destination.read_bytes()

    return {
        "path": str(destination),
        "sha256": hashlib.sha256(exact_bytes).hexdigest(),
        "size_bytes": len(exact_bytes),
    }


def load_model_artifact(path):
    """Load and validate an artifact; return model, config, and metadata."""

    source = Path(path)

    if not source.is_file():
        raise FileNotFoundError(f"Model artifact not found: {source}")

    try:
        artifact = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ModelArtifactError("Invalid artifact JSON") from exc

    if not isinstance(artifact, dict):
        raise ModelArtifactError("Artifact root must be a JSON object")

    if artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ModelArtifactError("Unsupported artifact schema version")

    if artifact.get("model_type") != MODEL_TYPE:
        raise ModelArtifactError("Unsupported model type")

    if artifact.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ModelArtifactError("Unsupported preprocessing version")

    required = {
        "schema_version",
        "model_type",
        "preprocessing_version",
        "classes",
        "class_priors",
        "feature_names",
        "means",
        "variances",
        "preprocessing",
        "variance_floor",
        "training_metadata",
    }

    if set(artifact) != required:
        raise ModelArtifactError("Artifact fields do not match schema")

    preprocessing = artifact["preprocessing"]
    if not isinstance(preprocessing, dict):
        raise ModelArtifactError("Invalid preprocessing configuration")

    bounds = preprocessing.get("feature_bounds")
    if not isinstance(bounds, dict):
        raise ModelArtifactError("Missing feature bounds")

    feature_names = artifact["feature_names"]
    if not isinstance(feature_names, list) or not feature_names:
        raise ModelArtifactError("Invalid feature names")

    if len(feature_names) != len(set(feature_names)):
        raise ModelArtifactError("Duplicate feature names")

    if set(bounds) != set(feature_names):
        raise ModelArtifactError("Feature bounds do not match feature names")

    try:
        normalized_bounds = {}
        for name in feature_names:
            pair = bounds[name]
            if not isinstance(pair, list) or len(pair) != 2:
                raise ModelArtifactError(f"Invalid bounds for {name}")

            lower, upper = map(float, pair)

            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ModelArtifactError(f"Non-finite bounds for {name}")

            if lower >= upper:
                raise ModelArtifactError(f"Invalid bounds for {name}")

            normalized_bounds[name] = (lower, upper)

        config = GNBConfig(
            feature_names=feature_names,
            feature_bounds=normalized_bounds,
            class_labels=artifact["classes"],
            variance_floor=float(artifact["variance_floor"]),
        )
        config.validate()

        model = GlobalGNBModel(
            classes=np.asarray(artifact["classes"]),
            # Raw counts are deliberately excluded from the deployable artifact.
            class_counts=np.zeros(len(artifact["classes"]), dtype=np.float64),
            class_priors=np.asarray(artifact["class_priors"], dtype=np.float64),
            means=np.asarray(artifact["means"], dtype=np.float64),
            variances=np.asarray(artifact["variances"], dtype=np.float64),
            feature_names=list(feature_names),
        )

        _validate_model(model, config)

    except ModelArtifactError:
        raise
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ModelArtifactError("Invalid model artifact parameters") from exc

    metadata = artifact["training_metadata"]
    if not isinstance(metadata, dict):
        raise ModelArtifactError("Training metadata must be an object")

    return model, config, metadata
