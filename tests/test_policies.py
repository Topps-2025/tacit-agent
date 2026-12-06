from tacit_agent.policies import (
    ContextualUCBPolicy,
    DirectEvidencePriorUCBPolicy,
    DiscountedContextualHedgePolicy,
    GlobalUCBPolicy,
    GraphTacitPriorUCBPolicy,
    GraphResidualOverlayHedgePolicy,
    GraphConservativeBranchPolicy,
    GraphPolicyMixtureHedge,
    GraphOptimisticUCBPolicy,
    GraphNeighborUCBPolicy,
    GeneratedBranchGuardHedge,
    GraphCatalogPolicyRouter,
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


def test_graph_policy_mixture_combines_granularities_and_updates_meta_weights() -> None:
    contexts = ("calm", "stress")
    actions = ("positive", "negative")
    policy = GraphPolicyMixtureHedge(
        discount=0.0,
        global_weight=0.5,
        group_weight=0.25,
        prior_weight=0.0,
        meta_discount=0.0,
        meta_temperature=0.05,
        minimum_expert_weight=0.05,
        complexity_penalty=0.0,
        ensemble_size=2,
        ensemble_temperature=0.05,
        seed=4,
    )
    policy.configure(
        {context: {} for context in contexts},
        {
            "positive": {
                "representation::characteristics": 1.0,
                "signal_direction::positive": 1.0,
            },
            "negative": {
                "representation::characteristics": 1.0,
                "signal_direction::negative": 1.0,
            },
        },
    )
    policy.reset(contexts, actions)
    policy.observe_full_information(
        "calm", {"positive": 0.2, "negative": -0.1}
    )
    policy.observe_full_information(
        "stress", {"positive": -0.1, "negative": 0.3}
    )
    policy.freeze_research_state()

    first = policy.recommend(contexts)
    assert all(isinstance(value, dict) for value in first.values())
    assert all(abs(sum(value.values()) - 1.0) < 1e-12 for value in first.values())

    before = policy.audit_state()["meta_weights"]["calm"]
    policy.observe_full_information(
        "calm", {"positive": 0.4, "negative": -0.2}
    )
    after = policy.audit_state()["meta_weights"]["calm"]

    assert after != before
    assert after["global"] > 0.0
    assert after["contextual"] > 0.0
    assert policy.audit_state()["mode"] == "online-policy-mixture"


def test_graph_optimistic_ucb_explores_every_action_then_decays_prior_bonus() -> None:
    policy = GraphOptimisticUCBPolicy(
        exploration=0.0,
        graph_bonus=1.0,
        direct_weight=1.0,
        abstraction_weight=0.0,
        ensemble_size=1,
        seed=1,
    )
    policy.configure(
        {"regime": {"action_prior::a": 0.4, "action_prior::b": 0.1}},
        {
            "a": {"action_prior::a": 1.0},
            "b": {"action_prior::b": 1.0},
        },
    )
    policy.reset(("regime",), ("a", "b"))

    first = policy.select("regime")
    assert first == "a"
    policy.update("regime", first, -0.2)
    second = policy.select("regime")
    assert second == "b"
    policy.update("regime", second, 0.3)

    assert policy.recommend(("regime",))["regime"] == "b"


def test_graph_neighbor_ucb_propagates_fractional_evidence_only_over_edges() -> None:
    policy = GraphNeighborUCBPolicy(
        exploration=0.0,
        transfer_rate=0.2,
        minimum_similarity=0.25,
        ensemble_size=1,
        seed=1,
    )
    policy.configure(
        {"regime": {}},
        {
            "source": {
                "representation::characteristics": 1.0,
                "signal_direction::positive": 1.0,
            },
            "neighbor": {
                "representation::characteristics": 1.0,
                "signal_direction::positive": 1.0,
            },
            "remote": {
                "representation::risk": 1.0,
                "signal_direction::negative": 1.0,
            },
        },
    )
    policy.reset(("regime",), ("source", "neighbor", "remote"))
    policy.update("regime", "source", 0.3)

    assert policy._counts["regime"]["source"] == 1.0
    assert policy._counts["regime"]["neighbor"] == 0.2
    assert policy._counts["regime"]["remote"] == 0
    assert policy.audit_state()["directed_transfer_edges"] == 2


def test_generated_branch_guard_can_open_and_close_after_delayed_feedback() -> None:
    policy = GeneratedBranchGuardHedge(
        discount=0.0,
        minimum_advantage=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        seed=1,
    )
    policy.reset(("regime",), ("base", "graph-branch"))
    policy.observe_full_information(
        "regime", {"base": 0.2, "graph-branch": 0.1}
    )
    policy.freeze_research_state()

    assert policy.recommend(("regime",))["regime"] == "base"
    assert policy.audit_state()["open_contexts"] == []

    policy.observe_full_information(
        "regime", {"base": 0.0, "graph-branch": 0.3}
    )
    assert policy.recommend(("regime",))["regime"] == "graph-branch"
    assert policy.audit_state()["open_contexts"] == ["regime"]

    policy.observe_full_information(
        "regime", {"base": 0.4, "graph-branch": -0.1}
    )
    assert policy.recommend(("regime",))["regime"] == "base"
    assert policy.audit_state()["open_contexts"] == []


def test_generated_branch_guard_can_freeze_validation_decision() -> None:
    policy = GeneratedBranchGuardHedge(
        discount=0.0,
        minimum_advantage=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        adapt_online=False,
        seed=1,
    )
    policy.reset(("regime",), ("base", "graph-branch"))
    policy.observe_full_information(
        "regime", {"base": 0.2, "graph-branch": 0.1}
    )
    policy.freeze_research_state()
    policy.observe_full_information(
        "regime", {"base": 0.0, "graph-branch": 0.3}
    )

    assert policy.recommend(("regime",))["regime"] == "base"
    assert policy.audit_state()["adapt_online"] is False
    assert policy.audit_state()["open_contexts"] == []


def test_generated_branch_guard_activates_once_from_paired_online_evidence() -> None:
    policy = GeneratedBranchGuardHedge(
        discount=0.0,
        minimum_advantage=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        adapt_online=True,
        open_from_validation=False,
        one_way_activation=True,
        minimum_online_observations=2,
        confidence_z=0.0,
        seed=1,
    )
    policy.reset(("regime",), ("base", "graph-branch"))
    policy.observe_full_information(
        "regime", {"base": 0.2, "graph-branch": 0.1}
    )
    policy.freeze_research_state()

    policy.observe_full_information(
        "regime", {"base": 0.0, "graph-branch": 0.2}
    )
    assert policy.audit_state()["open_contexts"] == []
    policy.observe_full_information(
        "regime", {"base": 0.0, "graph-branch": 0.4}
    )
    assert policy.audit_state()["open_contexts"] == ["regime"]


def test_catalog_policy_router_uses_paired_validation_meta_route() -> None:
    policy = GraphCatalogPolicyRouter(
        discount=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        minimum_validation_advantage=-1.0,
        seed=2,
    )
    policy.configure(
        {"calm": {}, "storm": {}},
        {
            "base": {"model_family::linear": 1.0},
            "graph-branch": {"model_family::rule": 1.0},
        },
    )
    policy.reset(("calm",), ("base", "graph-branch"))
    selected = policy.select("calm")
    policy.observe_full_information(
        "calm", {"base": 0.0, "graph-branch": 0.3}
    )
    policy.freeze_research_state()

    assert selected in {"base", "graph-branch"}
    assert policy.audit_state()["routes"] == {"calm": "generated"}
    assert policy.recommend(("calm",))["calm"] == "graph-branch"


def test_catalog_policy_router_abstains_when_validation_advantage_is_not_stable() -> None:
    policy = GraphCatalogPolicyRouter(
        discount=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        minimum_validation_advantage=0.0,
        minimum_validation_consistency=1.0,
        validation_block_size=2,
        seed=2,
    )
    policy.configure(
        {"calm": {}},
        {
            "base": {"model_family::linear": 1.0},
            "graph-branch": {"model_family::rule": 1.0},
        },
    )
    policy.reset(("calm",), ("base", "graph-branch"))
    policy.observe_validation_evidence("calm", "base", (0.4, 0.4, 0.0, 0.0))
    policy.observe_validation_evidence(
        "calm", "graph-branch", (0.2, 0.2, 0.2, 0.2)
    )
    policy.select("calm")
    policy.observe_full_information(
        "calm", {"base": 0.0, "graph-branch": 0.3}
    )
    policy.freeze_research_state()

    assert policy.audit_state()["routes"] == {"calm": "base"}
    assert policy.audit_state()["validation_consistency"] == {"calm": 1.0}


def test_catalog_policy_router_uses_frozen_route_during_online_selection() -> None:
    policy = GraphCatalogPolicyRouter(
        discount=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        minimum_validation_advantage=0.0,
        minimum_validation_consistency=1.0,
        validation_block_size=2,
        seed=2,
    )
    policy.configure(
        {"calm": {}},
        {
            "base": {"model_family::linear": 1.0},
            "graph-branch": {"model_family::rule": 1.0},
        },
    )
    policy.reset(("calm",), ("base", "graph-branch"))
    policy.observe_validation_evidence("calm", "base", (0.4, 0.4, 0.0, 0.0))
    policy.observe_validation_evidence(
        "calm", "graph-branch", (0.2, 0.2, 0.2, 0.2)
    )
    policy.select("calm")
    policy.observe_full_information(
        "calm", {"base": 0.0, "graph-branch": 0.3}
    )
    policy.freeze_research_state()

    assert policy.audit_state()["routes"] == {"calm": "base"}
    assert "graph-branch" in policy.audit_state()["base_recommendations"]["calm"]
    assert policy.select("calm") == "graph-branch"


def test_catalog_policy_router_base_branch_matches_shared_catalog_baseline() -> None:
    policy = GraphCatalogPolicyRouter(
        discount=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        minimum_validation_advantage=1.0,
        seed=5,
    )
    action_features = {
        "base": {"model_family::linear": 1.0},
        "graph-branch": {"model_family::rule": 1.0},
    }
    policy.configure({"calm": {}, "storm": {}}, action_features)
    policy.reset(("calm",), tuple(action_features))
    policy.select("calm")
    policy.observe_full_information(
        "calm", {"base": 0.0, "graph-branch": 0.3}
    )
    policy.freeze_research_state()

    baseline = DiscountedContextualHedgePolicy(
        discount=0.0,
        ensemble_size=1,
        seed=5,
    )
    baseline.reset(("calm",), tuple(action_features))
    baseline.observe_full_information(
        "calm", {"base": 0.0, "graph-branch": 0.3}
    )

    assert policy.audit_state()["routes"] == {"calm": "base"}
    assert policy.recommend(("calm",)) == baseline.recommend(("calm",))


def test_catalog_policy_router_adapts_branch_weights_from_lagged_feedback() -> None:
    policy = GraphCatalogPolicyRouter(
        discount=0.0,
        ensemble_size=1,
        generated_action_prefix="graph-",
        minimum_validation_advantage=-1.0,
        adapt_online=True,
        online_meta_discount=0.0,
        online_meta_temperature=0.1,
        minimum_base_weight=0.1,
        global_routes=[{"model_family": "rule"}],
        seed=7,
    )
    action_features = {
        "base": {"model_family::linear": 1.0},
        "graph-branch": {"model_family::rule": 1.0},
    }
    policy.configure({"calm": {}, "storm": {}}, action_features)
    policy.reset(("calm", "storm"), tuple(action_features))
    policy.select("calm")
    policy.observe_full_information(
        "calm", {"base": 0.3, "graph-branch": 0.0}
    )
    policy.select("storm")
    policy.observe_full_information(
        "storm", {"base": 0.0, "graph-branch": 0.6}
    )
    policy.freeze_research_state()

    policy.recommend(("calm",))
    before = policy.audit_state()["online_branch_weights"]["calm"]["generated"]
    policy.observe_full_information(
        "calm", {"base": 0.4, "graph-branch": 0.0}
    )
    policy.recommend(("calm",))
    after = policy.audit_state()["online_branch_weights"]["calm"]["generated"]

    assert after < before
    assert policy.audit_state()["online_meta_scores"]["calm"] == {
        "base": 0.4,
        "generated": 0.0,
    }
