import hashlib
import json

import numpy as np
import pytest

from federated.dp_fl.config import GNBConfig
from federated.dp_fl.server import GlobalGNBModel
from federated.dp_fl.model_artifact import (
    ModelArtifactError,
    load_model_artifact,
    save_model_artifact,
)


def make_model(config):
    return GlobalGNBModel(
        classes=np.array(config.class_labels),
        class_counts=np.array([100.0, 100.0, 100.0, 100.0]),
        class_priors=np.array([0.25, 0.25, 0.25, 0.25]),
        means=np.full((4, 6), 0.5),
        variances=np.full((4, 6), 0.1),
        feature_names=list(config.feature_names),
    )


def test_artifact_round_trip_and_prediction_parity(tmp_path):
    config = GNBConfig()
    original = make_model(config)
    path = tmp_path / "model.json"

    result = save_model_artifact(
        original,
        path,
        config,
        {"round_id": 1, "number_of_clients": 4},
    )

    loaded, loaded_config, metadata = load_model_artifact(path)

    assert loaded_config.feature_names == config.feature_names
    assert metadata["round_id"] == 1
    assert not np.any(loaded.class_counts)

    assert np.array_equal(loaded.classes, original.classes)
    assert np.allclose(loaded.class_priors, original.class_priors)
    assert np.allclose(loaded.means, original.means)
    assert np.allclose(loaded.variances, original.variances)

    X = np.array([[0.2, 0.3, 0.4, 0.5, 1.0, 0.0]])

    assert np.allclose(
        loaded.predict_proba(X),
        original.predict_proba(X),
    )

    exact_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["sha256"] == exact_hash
    assert result["size_bytes"] == path.stat().st_size


def test_artifact_does_not_serialize_raw_class_counts(tmp_path):
    config = GNBConfig()
    path = tmp_path / "model.json"

    save_model_artifact(make_model(config), path, config)

    artifact = json.loads(path.read_text())

    assert "class_counts" not in artifact


def test_rejects_non_finite_model_parameters(tmp_path):
    config = GNBConfig()
    model = make_model(config)
    model.means[0, 0] = np.nan

    with pytest.raises(ModelArtifactError):
        save_model_artifact(model, tmp_path / "bad.json", config)


def test_rejects_non_positive_variances(tmp_path):
    config = GNBConfig()
    model = make_model(config)
    model.variances[0, 0] = 0.0

    with pytest.raises(ModelArtifactError):
        save_model_artifact(model, tmp_path / "bad.json", config)


def test_rejects_invalid_priors(tmp_path):
    config = GNBConfig()
    model = make_model(config)
    model.class_priors = np.array([0.5, 0.5, 0.5, 0.5])

    with pytest.raises(ModelArtifactError):
        save_model_artifact(model, tmp_path / "bad.json", config)


def test_rejects_unsupported_schema(tmp_path):
    config = GNBConfig()
    path = tmp_path / "model.json"

    save_model_artifact(make_model(config), path, config)

    artifact = json.loads(path.read_text())
    artifact["schema_version"] = 999
    path.write_text(json.dumps(artifact))

    with pytest.raises(ModelArtifactError):
        load_model_artifact(path)


def test_rejects_corrupt_json(tmp_path):
    path = tmp_path / "corrupt.json"
    path.write_text("{invalid json")

    with pytest.raises(ModelArtifactError):
        load_model_artifact(path)


def test_rejects_modified_feature_dimensions(tmp_path):
    config = GNBConfig()
    path = tmp_path / "model.json"

    save_model_artifact(make_model(config), path, config)

    artifact = json.loads(path.read_text())
    artifact["means"] = [[0.1, 0.2]]
    path.write_text(json.dumps(artifact))

    with pytest.raises(ModelArtifactError):
        load_model_artifact(path)


def test_rejects_mismatched_feature_order(tmp_path):
    config = GNBConfig()
    model = make_model(config)
    model.feature_names = list(reversed(config.feature_names))

    with pytest.raises(ModelArtifactError, match="feature order"):
        save_model_artifact(model, tmp_path / "bad.json", config)


def test_artifact_preserves_privacy_accounting_metadata(tmp_path):
    config = GNBConfig()
    path = tmp_path / "privacy_model.json"

    privacy_metadata = {
        "privacy_accounting_scope": "per_client_per_round",
        "global_composition_status": "conservative_bound_within_execution",
        "accounting_persistence": "single_execution_only",
        "composition_summary": {
            "global_epsilon_bound": 4.0,
            "global_delta_bound": 4e-5,
            "release_count": 4,
        },
    }

    save_model_artifact(
        make_model(config), path, config, privacy_metadata
    )

    _, _, metadata = load_model_artifact(path)

    for key, value in privacy_metadata.items():
        assert metadata[key] == value
