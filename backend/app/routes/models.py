import os
import secrets
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, status
from backend.app.services.model_service import (
    get_all_model_results,
    get_model_comparison,
    get_feature_importances,
    retrain_models,
)

router = APIRouter(prefix="/api", tags=["Models"])


@router.get("/models/results")
def api_models_results():
    """Retrieve full test evaluation metrics, hyperparameters, and cross-validation stats."""
    return get_all_model_results()


@router.get("/models/comparison")
def api_models_comparison():
    """Retrieve comparative metrics table, best model selector, and objective rationale."""
    return get_model_comparison()


@router.get("/features/importance")
def api_features_importance():
    """Retrieve Permutation Feature Importance for SVM and Gini Importance for Decision Tree."""
    return get_feature_importances()


@router.post("/retrain")
def api_retrain_models(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    """Trigger retraining of both SVM and Decision Tree pipelines (requires RETRAIN_API_KEY)."""
    expected_key = os.getenv("RETRAIN_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retraining is disabled in this environment. Set RETRAIN_API_KEY to enable.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-API-Key header.",
        )
    return retrain_models()
