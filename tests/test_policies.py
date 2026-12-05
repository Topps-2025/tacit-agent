from tacit_agent.policies import (
    ContextualUCBPolicy,
    DirectEvidencePriorUCBPolicy,
    GlobalUCBPolicy,
    GraphTacitPriorUCBPolicy,
    GraphResidualOverlayHedgePolicy,
    GraphConservativeBranchPolicy,
    GraphTypedPolicyRouter,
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


def test_residual_overlay_shifts_only_parent_mass_to_supported_child() -> None:
    policy = GraphResidualOverlayHedgePolicy(
        discount=0.0,
        prior_weight=0.0,
        overlay_cap=0.5,
        edge_temperature=0.01,
        ensemble_size=2,
        ensemble_temperature=0.1,
        seed=1,
    )
    policy.configure(
        context_features={
            "regime": {
                "action_prior::parent": 0.0,
                "action_prior::child": 0.0,
                "action_prior::other": 0.0,
            }
        },
        action_features={
            "parent": {"action_prior::parent": 1.0},
            "child": {
                "action_prior::child": 1.0,
                "parent_action::parent": 1.0,
            },
            "other": {"action_prior::other": 1.0},
        },
    )
    policy.reset(("regime",), ("parent", "child", "other"))
    policy.observe_full_information(
        "regime", {"parent": 0.1, "child": 0.2, "other": 0.0}
    )

    recommendation = policy.recommend(("regime",))["regime"]

    assert isinstance(recommendation, dict)
    assert recommendation["child"] > 0
    assert recommendation["parent"] > 0
    assert recommendation["child"] > recommendation["parent"]
    assert abs(sum(recommendation.values()) - 1.0) < 1e-12


def test_conservative_branch_freezes_global_parent_until_bound_clears() -> None:
    policy = GraphConservativeBranchPolicy(
        minimum_online_observations=3,
        confidence_z=1.0,
        seed=4,
    )
    contexts = ("calm", "stress")
    actions = ("stable", "branch")
    policy.reset(contexts, actions)
    for context_id in contexts:
        policy.observe_full_information(
            context_id, {"stable": 0.2, "branch": 0.1}
        )
    policy.freeze_research_state()

    assert policy.recommend(contexts) == {"calm": "stable", "stress": "stable"}

    for _ in range(3):
        policy.observe_full_information(
            "stress", {"stable": 0.0, "branch": 0.2}
        )

    assert policy.recommend(contexts) == {"calm": "stable", "stress": "branch"}


def test_typed_router_selects_global_contextual_and_adaptive_modes() -> None:
    contexts = ("calm", "stress")
    actions = ("linear", "rule", "tree")
    action_features = {
        "linear": {
            "model_family::linear": 1.0,
            "representation::characteristics": 1.0,
        },
        "rule": {"model_family::rule": 1.0, "representation::momentum": 1.0},
        "tree": {"model_family::tree": 1.0, "representation::full": 1.0},
    }

    def fitted(rewards: dict[str, dict[str, float]]) -> GraphTypedPolicyRouter:
        policy = GraphTypedPolicyRouter(
            discount=0.0,
            ensemble_size=1,
            global_routes=[
                {"model_family": "linear", "representation": "characteristics"}
            ],
            contextual_routes=[{"model_family": "rule"}],
            seed=2,
        )
        policy.configure(
            {context: {} for context in contexts}, action_features
        )
        policy.reset(contexts, actions)
        for context in contexts:
            policy.observe_full_information(context, rewards[context])
        policy.freeze_research_state()
        return policy

    global_policy = fitted(
        {
            "calm": {"linear": 0.4, "rule": 0.1, "tree": 0.0},
            "stress": {"linear": 0.3, "rule": 0.1, "tree": 0.0},
        }
    )
    assert global_policy.recommend(contexts) == {
        "calm": "linear",
        "stress": "linear",
    }
    assert global_policy.audit_state()["mode"] == "global"

    contextual_policy = fitted(
        {
            "calm": {"linear": 0.0, "rule": 0.4, "tree": 0.1},
            "stress": {"linear": 0.3, "rule": 0.1, "tree": 0.0},
        }
    )
    assert contextual_policy.recommend(contexts) == {
        "calm": "rule",
        "stress": "linear",
    }
    assert contextual_policy.audit_state()["mode"] == "contextual"

    adaptive_policy = fitted(
        {
            "calm": {"linear": 0.0, "rule": 0.1, "tree": 0.5},
            "stress": {"linear": 0.0, "rule": 0.1, "tree": 0.4},
        }
    )
    adaptive_policy.observe_full_information(
        "calm", {"linear": 0.0, "rule": 0.0, "tree": 0.2}
    )
    assert adaptive_policy.recommend(("calm",))["calm"] == "tree"
    assert adaptive_policy.audit_state()["mode"] == "adaptive"
