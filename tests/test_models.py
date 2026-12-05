from __future__ import annotations

import numpy as np
import pandas as pd

from tacit_agent.models import ResidualAdditiveRegressor


def _ridge() -> dict[str, object]:
    return {
        "entrypoint": "tacit_agent.models:SklearnRegressorAdapter",
        "params": {
            "estimator_entrypoint": "sklearn.linear_model:Ridge",
            "estimator_params": {"alpha": 0.01},
            "standardize": True,
        },
    }


def test_residual_additive_regressor_preserves_and_extends_parent() -> None:
    values = np.linspace(-2.0, 2.0, 200)
    residual_feature = np.sin(2.0 * values)
    features = pd.DataFrame(
        {
            "branch_0__x": values,
            "branch_1__sin_x": residual_feature,
        }
    )
    target = pd.Series(2.0 * values + residual_feature)
    parent_only = ResidualAdditiveRegressor(
        base_model=_ridge(), residual_model=_ridge(), residual_weight=0.0
    ).fit(features, target)
    augmented = ResidualAdditiveRegressor(
        base_model=_ridge(), residual_model=_ridge(), residual_weight=1.0
    ).fit(features, target)

    parent_error = np.mean(np.square(parent_only.predict(features) - target))
    augmented_error = np.mean(np.square(augmented.predict(features) - target))

    assert augmented_error < parent_error * 0.1
