import pytest

from tacit_agent import ExperimentRecord, ResearchAction, ResearchContext, TacitRule


@pytest.fixture
def context() -> ResearchContext:
    return ResearchContext(
        context_id="ctx-001",
        factor_group="price-volume",
        horizon="20d",
        representation="time-domain",
    )


@pytest.fixture
def action() -> ResearchAction:
    return ResearchAction(
        action_id="act-001",
        model_family="gradient-boosted-trees",
        operator="fit-and-evaluate",
        estimated_cost=2.0,
    )


def test_experiment_record_is_serializable(
    context: ResearchContext, action: ResearchAction
) -> None:
    record = ExperimentRecord(
        experiment_id="exp-001",
        context=context,
        action=action,
        metrics={"rank_ic": 0.03},
        reward=0.5,
        split_id="walk-forward-01",
        seed=7,
        code_revision="abc123",
    )

    payload = record.to_dict()

    assert payload["context"]["factor_group"] == "price-volume"
    assert payload["action"]["model_family"] == "gradient-boosted-trees"
    assert payload["metrics"]["rank_ic"] == pytest.approx(0.03)


def test_action_rejects_non_positive_cost() -> None:
    with pytest.raises(ValueError, match="positive"):
        ResearchAction(
            action_id="bad",
            model_family="linear",
            operator="fit",
            estimated_cost=0,
        )


def test_tacit_rule_requires_testable_support() -> None:
    with pytest.raises(ValueError, match="support_experiments"):
        TacitRule(
            rule_id="rule-001",
            context_predicate={"factor_group": "fundamental"},
            preferred_action="linear-model",
            avoided_action="deep-model",
            expected_advantage=0.1,
            confidence=0.8,
            support_experiments=(),
            invalidation_condition="No advantage on the next two temporal folds.",
        )


def test_tacit_rule_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        TacitRule(
            rule_id="rule-002",
            context_predicate={"horizon": "5d"},
            preferred_action="temporal-cnn",
            avoided_action=None,
            expected_advantage=0.2,
            confidence=1.1,
            support_experiments=("exp-001",),
            invalidation_condition="Observed advantage is non-positive.",
        )
