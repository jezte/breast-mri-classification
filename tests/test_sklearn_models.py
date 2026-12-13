
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from mri_classification.sklearn_models import tune_model

MODEL_PARAMETERS = {
    "knn": {
        "classifier__n_neighbors": [1, 3],
        "classifier__metric": ["euclidean"],
    },
    "logistic_regression": {
        "classifier__C": [1],
        "classifier__solver": ["liblinear"],
    },
    "random_forest": {
        "classifier__n_estimators": [10],
        "classifier__max_depth": [None, 5],
    },
}


@pytest.mark.parametrize("model_name", MODEL_PARAMETERS)
@pytest.mark.parametrize("n_splits", [2, 5])
def test_tune_model_keeps_patients_separate(model_name, n_splits):
    rng = np.random.default_rng(42)

    groups = np.repeat(np.arange(10), 2)
    y = np.tile([0, 1], 10)

    X = pd.DataFrame({
        "feature_a": rng.normal(size=20),
        "feature_b": rng.normal(size=20),
    })

    search = tune_model(
        X_train=X,
        y_train=y,
        groups_train=groups,
        model_name=model_name,
        parameter_grid=MODEL_PARAMETERS[model_name],
        n_splits=n_splits,
        random_seed=42,
    )

    assert search.best_estimator_ is not None
    assert search.best_params_ is not None

    for train_idx, validation_idx in search.cv.split(X, y, groups):
        train_groups = set(groups[train_idx])
        validation_groups = set(groups[validation_idx])

        assert train_groups.isdisjoint(validation_groups)


@pytest.mark.parametrize(
    ("model_name", "should_scale"),
    [
        ("knn", True),
        ("logistic_regression", True),
        ("random_forest", False),
    ],
)
def test_model_pipeline_scaling(model_name, should_scale):
    rng = np.random.default_rng(42)

    groups = np.repeat(np.arange(10), 2)
    y = np.tile([0, 1], 10)

    X = pd.DataFrame({
        "feature_a": rng.normal(size=20),
        "feature_b": rng.normal(size=20),
    })

    search = tune_model(
        X_train=X,
        y_train=y,
        groups_train=groups,
        model_name=model_name,
        parameter_grid=MODEL_PARAMETERS[model_name],
        n_splits=2,
        random_seed=42,
    )

    scaler = search.best_estimator_.named_steps["scaler"]

    if should_scale:
        assert isinstance(scaler, StandardScaler)
    else:
        assert scaler == "passthrough"


def test_tune_model_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        tune_model(
            X_train=pd.DataFrame({"feature_a": [0, 1]}),
            y_train=np.array([0, 1]),
            groups_train=np.array([1, 2]),
            model_name="unknown_model",
            parameter_grid={"classifier__C": [1]},
        )
