from tacit_agent.policies import (
    ContextualUCBPolicy,
    DirectEvidencePriorUCBPolicy,
    GlobalUCBPolicy,
    GraphTacitPriorUCBPolicy,
    HierarchicalGraphTacitUCBPolicy,
)


def test_contextual_policy_can_recommend_different_actions() -> None:
    policy = ContextualUCBPolicy(seed=3)
    contexts = ("linear", "periodic")
    actions = ("raw", "sine")
    policy.reset(contexts, actions)

    for _ in range(5):
        policy.update("linear", "raw", 0.4)
        policy.update("linear", "sine", 0.1)
        policy.update("periodic", "raw", 0.0)
        policy.update("periodic", "sine", 0.5)

    assert policy.recommend(contexts) == {"linear": "raw", "periodic": "sine"}


def test_global_policy_is_constrained_to_one_action() -> None:
    policy = GlobalUCBPolicy(seed=3)
    contexts = ("linear", "periodic")
    actions = ("raw", "sine")
    policy.reset(contexts, actions)
    for _ in range(5):
        policy.update("linear", "raw", 0.4)
        policy.update("periodic", "sine", 0.5)

    recommendations = policy.recommend(contexts)
    assert len(set(recommendations.values())) == 1


def test_graph_tacit_prior_uses_matching_descriptor_keys() -> None:
    policy = GraphTacitPriorUCBPolicy(prior_strength=5.0, exploration=0.0, seed=1)
    policy.configure(
        context_features={
            "periodic": {
                "representation::raw": 0.1,
                "representation::periodic": 0.8,
            }
        },
        action_features={
            "raw": {"representation::raw": 1.0},
            "periodic": {"representation::periodic": 1.0},
        },
    )
    policy.reset(("periodic",), ("raw", "periodic"))

    assert policy.recommend(("periodic",))["periodic"] == "periodic"


def test_direct_evidence_baseline_ignores_abstract_group_scores() -> None:
    policy = DirectEvidencePriorUCBPolicy(
        prior_strength=5.0, exploration=0.0, seed=1
    )
    policy.configure(
        context_features={
            "regime": {
                "action_prior::raw": 0.2,
                "action_prior::tree": 0.1,
                "model_family::tree": 0.9,
            }
        },
        action_features={
            "raw": {"action_prior::raw": 1.0, "model_family::linear": 1.0},
            "tree": {"action_prior::tree": 1.0, "model_family::tree": 1.0},
        },
    )
    policy.reset(("regime",), ("raw", "tree"))

    assert policy.recommend(("regime",))["regime"] == "raw"


def test_graph_tacit_policy_can_return_sparse_normalized_ensemble() -> None:
    policy = GraphTacitPriorUCBPolicy(
        prior_strength=5.0,
        exploration=0.0,
        ensemble_size=2,
        ensemble_temperature=0.1,
        seed=1,
    )
    policy.configure(
        context_features={
            "regime": {
                "action_prior::a": 0.3,
                "action_prior::b": 0.2,
                "action_prior::c": -0.1,
            }
        },
        action_features={
            key: {f"action_prior::{key}": 1.0} for key in ("a", "b", "c")
        },
    )
    policy.reset(("regime",), ("a", "b", "c"))

    recommendation = policy.recommend(("regime",))["regime"]

    assert isinstance(recommendation, dict)
    assert set(recommendation) == {"a", "b"}
    assert abs(sum(recommendation.values()) - 1.0) < 1e-12


def test_hierarchical_policy_pools_evidence_across_contexts() -> None:
    policy = HierarchicalGraphTacitUCBPolicy(
        prior_strength=1.0,
        pooling_strength=10.0,
        exploration=0.0,
        seed=1,
    )
    policy.configure(
        context_features={
            context: {"action_prior::a": 0.0, "action_prior::b": 0.0}
            for context in ("calm", "stress")
        },
        action_features={
            "a": {"action_prior::a": 1.0},
            "b": {"action_prior::b": 1.0},
        },
    )
    policy.reset(("calm", "stress"), ("a", "b"))
    for _ in range(5):
        policy.update("calm", "a", 0.5)
        policy.update("calm", "b", -0.2)

    assert policy.recommend(("stress",))["stress"] == "a"
