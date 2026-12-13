"""Model registry for classification and regression estimators wrapped in Scikit-learn Pipelines."""

from dataclasses import dataclass
from typing import Callable

from fastapi import status
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.core.errors import AppError
from backend.schemas.dataset import TaskType
from backend.schemas.training import ModelInfo


@dataclass(frozen=True)
class ModelSpec:
    """Definition of a registered ML estimator."""

    key: str
    name: str
    task_type: TaskType
    description: str
    factory: Callable[[], BaseEstimator]


CLASSIFICATION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="logistic_regression",
        name="Logistic Regression",
        task_type="classification",
        description="Linear probabilistic classifier with L2 regularization.",
        factory=lambda: LogisticRegression(max_iter=1000, random_state=42),
    ),
    ModelSpec(
        key="random_forest",
        name="Random Forest Classifier",
        task_type="classification",
        description="Bagged ensemble of decision trees for robust non-linear classification.",
        factory=lambda: RandomForestClassifier(n_estimators=150, random_state=42),
    ),
    ModelSpec(
        key="gradient_boosting",
        name="Gradient Boosting Classifier",
        task_type="classification",
        description="Sequential boosted trees optimizing classification loss.",
        factory=lambda: GradientBoostingClassifier(random_state=42),
    ),
    ModelSpec(
        key="svc",
        name="Support Vector Classifier",
        task_type="classification",
        description="RBF-kernel support vector machine with probability calibration.",
        factory=lambda: SVC(probability=True, random_state=42),
    ),
    ModelSpec(
        key="knn",
        name="K-Nearest Neighbors Classifier",
        task_type="classification",
        description="Distance-based classifier predicting from 5 nearest neighbors.",
        factory=lambda: KNeighborsClassifier(n_neighbors=5),
    ),
    ModelSpec(
        key="decision_tree",
        name="Decision Tree Classifier",
        task_type="classification",
        description="Interpretable single decision tree classifier.",
        factory=lambda: DecisionTreeClassifier(random_state=42),
    ),
)

REGRESSION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="linear_regression",
        name="Linear Regression",
        task_type="regression",
        description="Ordinary least squares linear regression baseline.",
        factory=lambda: LinearRegression(),
    ),
    ModelSpec(
        key="ridge",
        name="Ridge Regression",
        task_type="regression",
        description="L2-regularized linear regression resilient to multicollinearity.",
        factory=lambda: Ridge(random_state=42),
    ),
    ModelSpec(
        key="random_forest",
        name="Random Forest Regressor",
        task_type="regression",
        description="Bagged ensemble of regression trees capturing non-linear patterns.",
        factory=lambda: RandomForestRegressor(n_estimators=150, random_state=42),
    ),
    ModelSpec(
        key="gradient_boosting",
        name="Gradient Boosting Regressor",
        task_type="regression",
        description="Sequential boosted trees minimizing squared error.",
        factory=lambda: GradientBoostingRegressor(random_state=42),
    ),
    ModelSpec(
        key="svr",
        name="Support Vector Regressor",
        task_type="regression",
        description="RBF-kernel support vector regression.",
        factory=lambda: SVR(),
    ),
    ModelSpec(
        key="decision_tree",
        name="Decision Tree Regressor",
        task_type="regression",
        description="Interpretable single regression tree.",
        factory=lambda: DecisionTreeRegressor(random_state=42),
    ),
)

_REGISTRY_BY_TASK: dict[TaskType, dict[str, ModelSpec]] = {
    "classification": {spec.key: spec for spec in CLASSIFICATION_MODELS},
    "regression": {spec.key: spec for spec in REGRESSION_MODELS},
}


def get_models_for_task(task_type: TaskType) -> list[ModelSpec]:
    """Return ordered ModelSpec entries for the requested task type."""
    return list(_REGISTRY_BY_TASK[task_type].values())


def list_models(task_type: TaskType) -> list[ModelInfo]:
    """Return public ModelInfo items for a task type."""
    return [
        ModelInfo(
            key=spec.key,
            name=spec.name,
            task_type=spec.task_type,
            description=spec.description,
        )
        for spec in get_models_for_task(task_type)
    ]


def get_model_spec(task_type: TaskType, model_key: str) -> ModelSpec:
    """Look up a registered ModelSpec or raise a structured AppError."""
    spec = _REGISTRY_BY_TASK[task_type].get(model_key)
    if spec is None:
        available = list(_REGISTRY_BY_TASK[task_type].keys())
        raise AppError(
            message=f"Model '{model_key}' is not available for task '{task_type}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_model_key",
            details={"task_type": task_type, "model_key": model_key, "available_models": available},
        )
    return spec


def build_model_pipeline(preprocessor: ColumnTransformer, estimator: BaseEstimator) -> Pipeline:
    """Wrap preprocessing ColumnTransformer and estimator inside a unified Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )
