
"""
MediBELL Model Evaluation Module.

Evaluates classification models without modifying their parameters.
Supports global federated models exposing predict(X) and optionally
predict_proba(X).

Metrics:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Weighted F1
- Per-class metrics
- Confusion matrix
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


@dataclass
class EvaluationResult:
    model_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    confusion_matrix: np.ndarray
    class_labels: List[Any]
    per_class_metrics: Dict[str, Dict[str, float]]
    sample_count: int

    def to_dict(self):
        return {
            "model_name": self.model_name,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "class_labels": self.class_labels,
            "per_class_metrics": self.per_class_metrics,
            "sample_count": self.sample_count,
        }


def evaluate_model(
    model,
    X_test,
    y_test,
    class_labels=None,
    model_name="model",
):
    """
    Evaluate a fitted classification model.

    Parameters
    ----------
    model:
        Model exposing predict(X).

    X_test:
        Test features. Must be preprocessed using the same pipeline
        and feature ordering used during model training.

    y_test:
        Ground-truth labels.

    class_labels:
        Complete class list. Supplying this is recommended to ensure
        that missing classes still appear in the confusion matrix.

    model_name:
        Human-readable model name.

    Returns
    -------
    EvaluationResult
    """

    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)

    if len(X_test) == 0:
        raise ValueError("X_test cannot be empty")

    if len(y_test) == 0:
        raise ValueError("y_test cannot be empty")

    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test length mismatch")

    if pd_is_missing(y_test):
        raise ValueError("y_test contains missing labels")

    y_pred = np.asarray(model.predict(X_test))

    if len(y_pred) != len(y_test):
        raise ValueError("Model prediction count mismatch")

    if pd_is_missing(y_pred):
        raise ValueError("Model returned missing predictions")

    if class_labels is None:
        class_labels = np.unique(
            np.concatenate((y_test, y_pred))
        ).tolist()
    else:
        class_labels = list(class_labels)

    unknown_labels = (
        set(np.unique(y_test).tolist())
        | set(np.unique(y_pred).tolist())
    ) - set(class_labels)

    if unknown_labels:
        raise ValueError(
            f"Labels missing from class_labels: {unknown_labels}"
        )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_labels,
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    per_class = {}

    for label in class_labels:
        key = str(label)
        values = report.get(key, {})

        per_class[key] = {
            "precision": float(values.get("precision", 0.0)),
            "recall": float(values.get("recall", 0.0)),
            "f1": float(values.get("f1-score", 0.0)),
            "support": float(values.get("support", 0.0)),
        }

    return EvaluationResult(
        model_name=model_name,
        accuracy=float(accuracy_score(y_test, y_pred)),
        macro_precision=float(
            precision_score(
                y_test,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        macro_recall=float(
            recall_score(
                y_test,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        macro_f1=float(
            f1_score(
                y_test,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        weighted_f1=float(
            f1_score(
                y_test,
                y_pred,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        confusion_matrix=cm,
        class_labels=class_labels,
        per_class_metrics=per_class,
        sample_count=int(len(y_test)),
    )


def pd_is_missing(values):
    """
    Missing-value detection without making pandas a dependency
    of the evaluation module.
    """
    import pandas as pd

    return bool(pd.isna(values).any())


def compare_models(
    models,
    X_test,
    y_test,
    class_labels=None,
):
    """
    Evaluate multiple models on the exact same test set.

    models:
        Dictionary mapping model names to fitted model objects.

    Returns:
        Dictionary of EvaluationResult objects.
    """

    if not models:
        raise ValueError("models dictionary cannot be empty")

    results = {}

    for name, model in models.items():
        results[name] = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
            class_labels=class_labels,
            model_name=name,
        )

    return results


def print_evaluation(result: EvaluationResult):
    """Print readable evaluation output."""

    print("\n" + "=" * 60)
    print(f"MODEL: {result.model_name}")
    print("=" * 60)

    print(f"Samples evaluated : {result.sample_count}")
    print(f"Accuracy         : {result.accuracy:.4f}")
    print(f"Macro Precision : {result.macro_precision:.4f}")
    print(f"Macro Recall    : {result.macro_recall:.4f}")
    print(f"Macro F1       : {result.macro_f1:.4f}")
    print(f"Weighted F1    : {result.weighted_f1:.4f}")

    print("\nPer-class performance:")

    for label, metrics in result.per_class_metrics.items():
        print(f"\nClass {label}")
        print(f"  Precision : {metrics['precision']:.4f}")
        print(f"  Recall    : {metrics['recall']:.4f}")
        print(f"  F1       : {metrics['f1']:.4f}")
        print(f"  Support   : {int(metrics['support'])}")

    print("\nConfusion matrix:")
    print(result.confusion_matrix)

    print("=" * 60)


def print_model_comparison(results):
    """Print a compact model comparison table."""

    print("\nMODEL COMPARISON")
    print("-" * 90)

    header = (
        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Macro P':>12}"
        f"{'Macro R':>12}"
        f"{'Macro F1':>12}"
        f"{'Weighted F1':>15}"
    )

    print(header)
    print("-" * 90)

    for name, result in results.items():
        print(
            f"{name:<25}"
            f"{result.accuracy:>12.4f}"
            f"{result.macro_precision:>12.4f}"
            f"{result.macro_recall:>12.4f}"
            f"{result.macro_f1:>12.4f}"
            f"{result.weighted_f1:>15.4f}"
        )

    print("-" * 90)
