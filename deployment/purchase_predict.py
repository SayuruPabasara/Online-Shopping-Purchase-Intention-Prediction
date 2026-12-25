"""Supervised purchase intention inference helper for the Streamlit UI.

Loads the repository's serialized supervised pipelines (Random Forest, SVM,
and Decision Tree) directly without requiring the FastAPI server.
"""
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import sklearn.compose._column_transformer as _ct
from sklearn.impute import SimpleImputer

# Compatibility shim for unpickling scikit-learn 1.6.x ColumnTransformer pipelines on 1.7+/1.8+
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATHS: Dict[str, Path] = {
    "Random Forest": REPO_ROOT / "individual_models" / "IT25100153_Random_Forest" / "random_forest_pipeline.joblib",
    "SVM": REPO_ROOT / "backend" / "models" / "svm_model.joblib",
    "Decision Tree": REPO_ROOT / "backend" / "models" / "decision_tree_model.joblib",
}

MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    "Random Forest": {
        "tagline": "Best overall ranking (ROC-AUC 0.9320, PR-AUC 0.7398)",
        "test_accuracy": 0.8849,
        "test_precision": 0.6068,
        "test_recall": 0.7513,
        "test_f1": 0.6713,
        "test_roc_auc": 0.9320,
    },
    "SVM": {
        "tagline": "Balanced RBF kernel margin (ROC-AUC 0.8997, F1 0.6419)",
        "test_accuracy": 0.8747,
        "test_precision": 0.5759,
        "test_recall": 0.7251,
        "test_f1": 0.6419,
        "test_roc_auc": 0.8997,
    },
    "Decision Tree": {
        "tagline": "Highest buyer sensitivity (Recall 81.94%)",
        "test_accuracy": 0.8500,
        "test_precision": 0.5098,
        "test_recall": 0.8194,
        "test_f1": 0.6285,
        "test_roc_auc": 0.8928,
    },
}

ALL_FEATURES: List[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

VALID_MONTHS: List[str] = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VALID_VISITOR_TYPES: List[str] = ["Returning_Visitor", "New_Visitor", "Other"]

_MODEL_CACHE: Dict[str, Any] = {}


def _patch_sklearn_compat(estimator: Any) -> None:
    """Patch scikit-learn 1.6.x SimpleImputer attributes when loaded on 1.8+."""
    if isinstance(estimator, SimpleImputer) and not hasattr(estimator, "_fill_dtype"):
        if hasattr(estimator, "_fit_dtype"):
            estimator._fill_dtype = estimator._fit_dtype
    if hasattr(estimator, "named_steps"):
        for step in estimator.named_steps.values():
            _patch_sklearn_compat(step)
    if hasattr(estimator, "transformers_"):
        for _, trans, _ in estimator.transformers_:
            if trans not in ("drop", "passthrough"):
                _patch_sklearn_compat(trans)


def load_supervised_model(model_name: str):
    """Load and cache a supervised pipeline by display name."""
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_PATHS)}.")
    if model_name not in _MODEL_CACHE:
        path = MODEL_PATHS[model_name]
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        model = joblib.load(path)
        _patch_sklearn_compat(model)
        _MODEL_CACHE[model_name] = model
    return _MODEL_CACHE[model_name]


def _prepare_dataframe(features: Dict[str, Any], model_name: str) -> pd.DataFrame:
    row = {col: features[col] for col in ALL_FEATURES}
    # SVM and Decision Tree pipelines expect numeric 0/1 for Weekend; Random Forest accepts bool
    row["Weekend"] = bool(row["Weekend"]) if model_name == "Random Forest" else int(bool(row["Weekend"]))
    return pd.DataFrame([row])


def predict_purchase(features: Dict[str, Any], model_name: str = "Random Forest") -> Dict[str, Any]:
    """Run single-session purchase intention inference with the chosen model."""
    model = load_supervised_model(model_name)
    input_df = _prepare_dataframe(features, model_name)
    proba = float(model.predict_proba(input_df)[0][1])
    pred = int(model.predict(input_df)[0])
    is_purchase = bool(pred == 1)
    return {
        "model": model_name,
        "prediction": is_purchase,
        "prediction_label": "Purchase" if is_purchase else "No Purchase",
        "probability": round(proba, 4),
    }


def predict_all_models(features: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run all 3 supervised models on the same session for side-by-side comparison."""
    return [predict_purchase(features, name) for name in MODEL_PATHS]


def benchmark_table() -> pd.DataFrame:
    """Return held-out test set metrics (N = 2,466) for all 3 supervised models."""
    rows = []
    for name, meta in MODEL_METADATA.items():
        rows.append(
            {
                "Model": name,
                "Test ROC-AUC": meta["test_roc_auc"],
                "Test F1": meta["test_f1"],
                "Test Precision": meta["test_precision"],
                "Test Recall": meta["test_recall"],
                "Test Accuracy": meta["test_accuracy"],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    high_intent = {
        "Administrative": 3,
        "Administrative_Duration": 85.0,
        "Informational": 1,
        "Informational_Duration": 20.0,
        "ProductRelated": 35,
        "ProductRelated_Duration": 1450.0,
        "BounceRates": 0.005,
        "ExitRates": 0.018,
        "PageValues": 28.5,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    low_intent = {
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 2,
        "ProductRelated_Duration": 30.0,
        "BounceRates": 0.18,
        "ExitRates": 0.19,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
        "Month": "May",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    for label, sample in [("High-Intent", high_intent), ("Low-Intent", low_intent)]:
        results = predict_all_models(sample)
        for r in results:
            assert 0.0 <= r["probability"] <= 1.0
        print(f"{label}:", results)

