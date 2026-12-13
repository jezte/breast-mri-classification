
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_REGISTRY = {
    "knn": {
        "estimator": KNeighborsClassifier,
        "scale_features": True,
    },
    "logistic_regression": {
        "estimator": LogisticRegression,
        "scale_features": True,
    },
    "random_forest": {
        "estimator": RandomForestClassifier,
        "scale_features": False,
    },
}


def tune_model(
    X_train,
    y_train,
    groups_train,
    model_name: str,
    parameter_grid: dict[str, list[Any]],
    n_splits: int = 5,
    random_seed: int = 42,
    scoring: str = "roc_auc",
) -> GridSearchCV:
    """Tune a classifier using stratified, patient-grouped cross-validation.

    Scaling is performed independently within each cross-validation fold.
    Samples belonging to the same patient are kept in the same fold.
    """
    if model_name not in MODEL_REGISTRY:
        available_models = ", ".join(MODEL_REGISTRY)
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available models: {available_models}"
        )

    if not parameter_grid:
        raise ValueError("The parameter grid cannot be empty.")

    model_config = MODEL_REGISTRY[model_name]
    estimator_class = model_config["estimator"]

    estimator_kwargs = {}

    if model_name in {"logistic_regression", "random_forest"}:
        estimator_kwargs["random_state"] = random_seed

    if model_name == "logistic_regression":
        estimator_kwargs["max_iter"] = 2000

    classifier = estimator_class(**estimator_kwargs)

    scaler = (
        StandardScaler()
        if model_config["scale_features"]
        else "passthrough"
    )

    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", classifier),
    ])

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_train, y_train, groups=groups_train)

    return search
