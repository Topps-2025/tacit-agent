import pandas as pd

from tacit_agent.models import ConfiguredLinearScoreModel, SklearnRegressorAdapter


def test_generic_sklearn_adapter_loads_estimator_from_entrypoint() -> None:
    features = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    target = pd.Series([-2.0, 0.0, 2.0])
    model = SklearnRegressorAdapter(
        estimator_entrypoint="sklearn.linear_model:Ridge",
        estimator_params={"alpha": 0.01},
        standardize=True,
    )

    predictions = model.fit(features, target).predict(features)

    assert len(predictions) == 3
    assert predictions[0] < predictions[-1]


def test_configured_linear_score_is_target_free_and_generic() -> None:
    features = pd.DataFrame({"value": [0.2, 0.8], "risk": [0.5, 0.1]})
    model = ConfiguredLinearScoreModel(
        coefficients={"value": 1.0, "risk": -0.5}
    )

    predictions = model.fit(features, pd.Series([99.0, -99.0])).predict(features)

    assert predictions[1] > predictions[0]
