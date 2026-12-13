
"""
Tests for MediBELL evaluation module.
"""

import numpy as np

from evaluation import (
    evaluate_model,
    compare_models,
    print_evaluation,
    print_model_comparison,
)


class DummyModel:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        if len(X) != len(self.predictions):
            raise ValueError("Prediction length mismatch")

        return self.predictions


def run_tests():

    # -------------------------------------------------
    # TEST 1: Known predictions and expected metrics
    # -------------------------------------------------

    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])

    y_pred = np.array([0, 1, 2, 3, 0, 1, 1, 3])

    X_test = np.zeros((8, 6))

    model = DummyModel(y_pred)

    result = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_true,
        class_labels=[0, 1, 2, 3],
        model_name="Dummy-Test",
    )

    assert result.sample_count == 8
    assert result.accuracy == 0.875
    assert result.confusion_matrix.shape == (4, 4)
    assert len(result.per_class_metrics) == 4

    print("Basic evaluation test passed.")

    # -------------------------------------------------
    # TEST 2: Missing class prediction behavior
    # -------------------------------------------------

    y_true_missing = np.array([0, 0, 1, 1, 2, 2])

    y_pred_missing = np.array([0, 0, 1, 1, 1, 1])

    X_missing = np.zeros((6, 6))

    model_missing = DummyModel(y_pred_missing)

    result_missing = evaluate_model(
        model=model_missing,
        X_test=X_missing,
        y_test=y_true_missing,
        class_labels=[0, 1, 2, 3],
        model_name="Missing-Class-Test",
    )

    assert result_missing.confusion_matrix.shape == (4, 4)
    assert result_missing.per_class_metrics["2"]["recall"] == 0.0
    assert result_missing.per_class_metrics["3"]["support"] == 0.0

    print("Missing-class test passed.")

    # -------------------------------------------------
    # TEST 3: Model comparison
    # -------------------------------------------------

    model_a = DummyModel([0, 1, 2, 3, 0, 1, 1, 3])
    model_b = DummyModel([0, 1, 1, 3, 0, 1, 2, 3])

    models = {
        "Model-A": model_a,
        "Model-B": model_b,
    }

    comparison = compare_models(
        models=models,
        X_test=X_test,
        y_test=y_true,
        class_labels=[0, 1, 2, 3],
    )

    assert len(comparison) == 2
    assert "Model-A" in comparison
    assert "Model-B" in comparison

    print("Model comparison test passed.")

    # -------------------------------------------------
    # TEST 4: Serialization
    # -------------------------------------------------

    result_dict = result.to_dict()

    assert isinstance(result_dict, dict)
    assert "accuracy" in result_dict
    assert isinstance(result_dict["confusion_matrix"], list)

    print("Serialization test passed.")

    # -------------------------------------------------
    # TEST 5: Display output
    # -------------------------------------------------

    print_evaluation(result)
    print_model_comparison(comparison)

    print("\nALL EVALUATION TESTS PASSED.")


if __name__ == "__main__":
    run_tests()


def test_evaluation_suite():
    run_tests()
