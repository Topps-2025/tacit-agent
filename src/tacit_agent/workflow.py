"""End-to-end, configuration-driven research workflow."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd

from tacit_agent.config import deep_merge, load_json, require_keys
from tacit_agent.contracts import ActionDefinition, ActionEvaluation, PanelData, PolicyRun
from tacit_agent.evaluation import (
    QuantileLongShortBacktester,
    prediction_metrics,
    rank_ic_by_date,
    top_quantile_long_only_rewards,
)
from tacit_agent.graph import ResearchGraph
from tacit_agent.plugins import instantiate
from tacit_agent.rules import ContrastRuleExtractor


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_fingerprint() -> str:
    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for source_path in sorted(package_root.glob("*.py")):
        digest.update(source_path.name.encode("utf-8"))
        digest.update(source_path.read_bytes())
    return digest.hexdigest()


def _replace_seed(value: Any, seed: int) -> Any:
    if isinstance(value, dict):
        return {key: _replace_seed(item, seed) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_seed(item, seed) for item in value]
    if value == "${seed}":
        return seed
    return value


def _build_actions(payload: list[dict[str, Any]]) -> tuple[ActionDefinition, ...]:
    actions: list[ActionDefinition] = []
    seen: set[str] = set()
    for item in payload:
        require_keys(item, ("id", "operator", "model"), "action")
        action_id = str(item["id"])
        if action_id in seen:
            raise ValueError(f"duplicate action id: {action_id}")
        seen.add(action_id)
        actions.append(
            ActionDefinition(
                action_id=action_id,
                operator=item["operator"],
                model=item["model"],
                metadata=item.get("metadata", {}),
            )
        )
    if not actions:
        raise ValueError("at least one action is required")
    return tuple(actions)


def _purge_unobservable_labels(
    frame: pd.DataFrame,
    date_column: str,
    label_delay_periods: int,
) -> pd.DataFrame:
    """Remove tail dates whose forward labels are unavailable at a boundary."""

    if label_delay_periods < 0:
        raise ValueError("label_delay_periods must be non-negative")
    if label_delay_periods == 0:
        return frame.copy()
    dates = np.asarray(sorted(frame[date_column].unique()))
    if len(dates) <= label_delay_periods:
        raise ValueError(
            "label_delay_periods leaves no observable training or evaluation rows"
        )
    first_unobservable_date = dates[-label_delay_periods]
    return frame[frame[date_column] < first_unobservable_date].copy()


def _evaluate_action_catalog(
    panel: PanelData,
    split: Any,
    actions: tuple[ActionDefinition, ...],
    seed: int,
    fit_scope: str,
    refit_on_validation: bool,
    test_refit_frequency: int,
    label_delay_periods: int,
    selection_reward: dict[str, Any] | None,
) -> dict[tuple[str, str], ActionEvaluation]:
    if fit_scope not in {"global", "per_context"}:
        raise ValueError("fit_scope must be 'global' or 'per_context'")
    split_contexts = {
        "train": set(split.train[panel.context_column].astype(str).unique()),
        "validation": set(split.validation[panel.context_column].astype(str).unique()),
        "test": set(split.test[panel.context_column].astype(str).unique()),
    }
    if len({frozenset(values) for values in split_contexts.values()}) != 1:
        raise ValueError(f"contexts must appear in every temporal split: {split_contexts}")
    contexts = tuple(sorted(split_contexts["validation"]))
    evaluations: dict[tuple[str, str], ActionEvaluation] = {}
    observable_train = _purge_unobservable_labels(
        split.train, panel.date_column, label_delay_periods
    )
    observable_validation = _purge_unobservable_labels(
        split.validation, panel.date_column, label_delay_periods
    )
    observable_refit = _purge_unobservable_labels(
        pd.concat([split.train, split.validation], ignore_index=True),
        panel.date_column,
        label_delay_periods,
    )
    for context_id in contexts:
        context_train = observable_train[
            observable_train[panel.context_column].astype(str) == context_id
        ]
        validation = observable_validation[
            observable_validation[panel.context_column].astype(str) == context_id
        ]
        test = split.test[split.test[panel.context_column].astype(str) == context_id]
        if context_train.empty or validation.empty or test.empty:
            raise ValueError(f"context {context_id!r} is absent from a temporal split")
        train = observable_train if fit_scope == "global" else context_train
        refit_frame = (
            observable_refit
            if fit_scope == "global"
            else observable_refit[
                observable_refit[panel.context_column].astype(str) == context_id
            ]
        )

        for action in actions:
            operator_spec = _replace_seed(action.operator, seed)
            model_spec = _replace_seed(action.model, seed)
            operator = instantiate(operator_spec)
            model = instantiate(model_spec)
            operator.fit(train, panel.feature_columns)
            train_features = operator.transform(train, panel.feature_columns)
            validation_features = operator.transform(validation, panel.feature_columns)
            test_features = operator.transform(test, panel.feature_columns)
            model.fit(train_features, train[panel.target_column])
            validation_predictions = model.predict(validation_features)
            if test_refit_frequency > 0:
                test_predictions_series = pd.Series(index=test.index, dtype=float)
                test_dates = sorted(test[panel.date_column].unique())
                for start in range(0, len(test_dates), test_refit_frequency):
                    block_dates = test_dates[start : start + test_refit_frequency]
                    cutoff = min(block_dates)
                    prior_test = split.test[
                        split.test[panel.date_column] < cutoff
                    ]
                    history = _purge_unobservable_labels(
                        pd.concat(
                            [split.train, split.validation, prior_test],
                            ignore_index=True,
                        ),
                        panel.date_column,
                        label_delay_periods,
                    )
                    fit_history = (
                        history
                        if fit_scope == "global"
                        else history[
                            history[panel.context_column].astype(str) == context_id
                        ]
                    )
                    block = test[test[panel.date_column].isin(block_dates)]
                    walk_operator = instantiate(operator_spec)
                    walk_model = instantiate(model_spec)
                    walk_operator.fit(fit_history, panel.feature_columns)
                    history_features = walk_operator.transform(
                        fit_history, panel.feature_columns
                    )
                    block_features = walk_operator.transform(
                        block, panel.feature_columns
                    )
                    walk_model.fit(
                        history_features, fit_history[panel.target_column]
                    )
                    test_predictions_series.loc[block.index] = walk_model.predict(
                        block_features
                    )
                if test_predictions_series.isna().any():
                    raise ValueError("walk-forward prediction left missing test rows")
                test_predictions = test_predictions_series.loc[test.index].to_numpy()
            elif refit_on_validation:
                test_operator = instantiate(operator_spec)
                test_model = instantiate(model_spec)
                test_operator.fit(refit_frame, panel.feature_columns)
                refit_features = test_operator.transform(
                    refit_frame, panel.feature_columns
                )
                test_features = test_operator.transform(test, panel.feature_columns)
                test_model.fit(refit_features, refit_frame[panel.target_column])
                test_predictions = test_model.predict(test_features)
            else:
                test_predictions = model.predict(test_features)
            reward_spec = selection_reward or {"metric": "rank_ic"}
            metric = str(reward_spec.get("metric", "rank_ic"))
            if metric == "rank_ic":
                rewards = rank_ic_by_date(
                    validation,
                    validation_predictions,
                    panel.date_column,
                    panel.target_column,
                )
            elif metric == "top_quantile_long_only":
                rewards = top_quantile_long_only_rewards(
                    validation,
                    validation_predictions,
                    panel.date_column,
                    panel.target_column,
                    float(reward_spec.get("quantile", 0.1)),
                )
            else:
                raise ValueError(f"unsupported selection reward metric: {metric}")
            evaluations[(context_id, action.action_id)] = ActionEvaluation(
                context_id=context_id,
                action_id=action.action_id,
                validation_rewards=tuple(float(value) for value in rewards.to_numpy()),
                validation_mean=float(rewards.mean()),
                test_predictions=test_predictions,
                test_row_index=test.index.to_numpy(),
                metadata={"feature_count": int(train_features.shape[1])},
            )
    return evaluations


def _balanced_context_schedule(
    context_ids: tuple[str, ...], budget: int, seed: int
) -> tuple[str, ...]:
    rng = np.random.default_rng(seed)
    schedule: list[str] = []
    while len(schedule) < budget:
        block = list(context_ids)
        rng.shuffle(block)
        schedule.extend(block)
    return tuple(schedule[:budget])


def _fit_policy(
    policy_id: str,
    policy_spec: dict[str, Any],
    context_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    evaluations: dict[tuple[str, str], ActionEvaluation],
    descriptors: tuple[
        dict[str, dict[str, float]], dict[str, dict[str, float]]
    ] | None,
    reward_sampler_spec: dict[str, Any],
    budget: int,
    seed: int,
    feedback_mode: str = "selected",
) -> tuple[PolicyRun, Any]:
    policy = instantiate(_replace_seed(policy_spec, seed))
    configure = getattr(policy, "configure", None)
    if configure is not None:
        if descriptors is None:
            raise ValueError("configured policy requires context-action descriptors")
        configure(*descriptors)
    reward_sampler = instantiate(_replace_seed(reward_sampler_spec, seed))
    if feedback_mode not in {"selected", "full_information"}:
        raise ValueError("validation feedback_mode must be selected or full_information")
    policy.reset(context_ids, action_ids)
    schedule = _balanced_context_schedule(context_ids, budget, seed + 10_003)
    pull_counts: dict[tuple[str, str], int] = {
        (context_id, action_id): 0
        for context_id in context_ids
        for action_id in action_ids
    }
    history: list[dict[str, Any]] = []
    cumulative_reward = 0.0
    for step, context_id in enumerate(schedule):
        action_id = policy.select(context_id)
        if action_id not in action_ids:
            raise ValueError(f"policy selected unknown action: {action_id}")
        observed_action_ids = (
            action_ids if feedback_mode == "full_information" else (action_id,)
        )
        observed_rewards: dict[str, float] = {}
        for observed_action_id in observed_action_ids:
            evaluation = evaluations[(context_id, observed_action_id)]
            observe_validation_evidence = getattr(
                policy, "observe_validation_evidence", None
            )
            if observe_validation_evidence is not None:
                observe_validation_evidence(
                    context_id,
                    observed_action_id,
                    evaluation.validation_rewards,
                )
            pull_index = pull_counts[(context_id, observed_action_id)]
            observed_rewards[observed_action_id] = reward_sampler.sample(
                context_id,
                observed_action_id,
                evaluation.validation_rewards,
                pull_index,
            )
            pull_counts[(context_id, observed_action_id)] += 1
        observe_full_information = getattr(policy, "observe_full_information", None)
        if feedback_mode == "full_information" and observe_full_information:
            observe_full_information(context_id, observed_rewards)
        else:
            for observed_action_id, observed_reward in observed_rewards.items():
                policy.update(context_id, observed_action_id, observed_reward)
        reward = observed_rewards[action_id]
        cumulative_reward += reward
        history.append(
            {
                "step_id": f"{policy_id}::{step:04d}",
                "step": step,
                "context_id": context_id,
                "action_id": action_id,
                "reward": reward,
            }
        )
    freeze_research_state = getattr(policy, "freeze_research_state", None)
    if freeze_research_state is not None:
        freeze_research_state()
    selections = policy.recommend(context_ids)
    if set(selections) != set(context_ids):
        raise ValueError("policy recommendations do not cover every context")
    run = PolicyRun(
        policy_id=policy_id,
        selections=selections,
        cumulative_validation_reward=cumulative_reward,
        history=tuple(history),
        pull_counts={
            context_id: {
                action_id: pull_counts[(context_id, action_id)]
                for action_id in action_ids
            }
            for context_id in context_ids
        },
    )
    return run, policy


def _run_policy(
    policy_id: str,
    policy_spec: dict[str, Any],
    context_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    evaluations: dict[tuple[str, str], ActionEvaluation],
    descriptors: tuple[
        dict[str, dict[str, float]], dict[str, dict[str, float]]
    ] | None,
    reward_sampler_spec: dict[str, Any],
    budget: int,
    seed: int,
    feedback_mode: str = "selected",
) -> PolicyRun:
    """Compatibility wrapper returning only the validation research trace."""

    run, _ = _fit_policy(
        policy_id,
        policy_spec,
        context_ids,
        action_ids,
        evaluations,
        descriptors,
        reward_sampler_spec,
        budget,
        seed,
        feedback_mode,
    )
    return run


def _full_validation_selections(
    context_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    evaluations: dict[tuple[str, str], ActionEvaluation],
) -> tuple[dict[str, str], dict[str, str]]:
    contextual = {
        context_id: max(
            action_ids,
            key=lambda action_id: evaluations[(context_id, action_id)].validation_mean,
        )
        for context_id in context_ids
    }
    global_scores = {
        action_id: mean(
            evaluations[(context_id, action_id)].validation_mean
            for context_id in context_ids
        )
        for action_id in action_ids
    }
    global_action = max(action_ids, key=global_scores.get)
    global_selection = {context_id: global_action for context_id in context_ids}
    return contextual, global_selection


def _evaluate_selection(
    selections: dict[str, str | dict[str, float]],
    panel: PanelData,
    test: pd.DataFrame,
    evaluations: dict[tuple[str, str], ActionEvaluation],
    backtester: QuantileLongShortBacktester,
) -> dict[str, float]:
    predictions = pd.Series(index=test.index, dtype=float)
    for context_id, recommendation in selections.items():
        weights = (
            {recommendation: 1.0}
            if isinstance(recommendation, str)
            else {str(key): float(value) for key, value in recommendation.items()}
        )
        if not weights or any(value < 0 for value in weights.values()):
            raise ValueError("selection weights must be non-negative and non-empty")
        total_weight = sum(weights.values())
        if total_weight <= 0:
            raise ValueError("selection weights must have a positive sum")
        context_predictions: pd.Series | None = None
        for action_id, raw_weight in weights.items():
            evaluation = evaluations[(context_id, action_id)]
            weighted = pd.Series(
                evaluation.test_predictions * (raw_weight / total_weight),
                index=evaluation.test_row_index,
            )
            context_predictions = (
                weighted if context_predictions is None else context_predictions.add(
                    weighted, fill_value=0.0
                )
            )
        if context_predictions is None:
            raise ValueError("selection did not produce context predictions")
        predictions.loc[context_predictions.index] = context_predictions
    if predictions.isna().any():
        raise ValueError("selected actions did not produce predictions for all test rows")
    ordered = predictions.loc[test.index].to_numpy()
    return {
        **prediction_metrics(
            test,
            ordered,
            panel.date_column,
            panel.target_column,
            backtester.annualization,
        ),
        **backtester.evaluate(
            test,
            ordered,
            panel.date_column,
            panel.asset_column,
            panel.target_column,
            panel.benchmark_column,
        ),
    }


def _selection_weights(
    recommendation: str | dict[str, float],
) -> dict[str, float]:
    weights = (
        {recommendation: 1.0}
        if isinstance(recommendation, str)
        else {str(key): float(value) for key, value in recommendation.items()}
    )
    if not weights or any(value < 0 for value in weights.values()):
        raise ValueError("selection weights must be non-negative and non-empty")
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("selection weights must have a positive sum")
    return {key: value / total_weight for key, value in weights.items()}


def _realized_action_rewards(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    panel: PanelData,
    reward_spec: dict[str, Any] | None,
) -> pd.Series:
    """Compute rewards for one action without using any future date."""

    reward_spec = reward_spec or {"metric": "rank_ic"}
    metric = str(reward_spec.get("metric", "rank_ic"))
    if metric == "rank_ic":
        return rank_ic_by_date(
            frame,
            predictions,
            panel.date_column,
            panel.target_column,
        )
    if metric == "top_quantile_long_only":
        return top_quantile_long_only_rewards(
            frame,
            predictions,
            panel.date_column,
            panel.target_column,
            float(reward_spec.get("quantile", 0.1)),
        )
    raise ValueError(f"unsupported selection reward metric: {metric}")


def _precompute_online_rewards(
    context_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    panel: PanelData,
    test: pd.DataFrame,
    evaluations: dict[tuple[str, str], ActionEvaluation],
    reward_spec: dict[str, Any] | None,
) -> dict[tuple[object, str, str], float]:
    """Materialize one shared delayed-feedback table for every policy."""

    rewards: dict[tuple[object, str, str], float] = {}
    for date, date_frame in test.groupby(panel.date_column, sort=True):
        for context_id in context_ids:
            context_frame = date_frame[
                date_frame[panel.context_column].astype(str) == context_id
            ]
            if context_frame.empty:
                continue
            for action_id in action_ids:
                evaluation = evaluations[(context_id, action_id)]
                action_predictions = pd.Series(
                    evaluation.test_predictions,
                    index=evaluation.test_row_index,
                ).loc[context_frame.index]
                rewards[(date, context_id, action_id)] = float(
                    _realized_action_rewards(
                        context_frame,
                        action_predictions.to_numpy(),
                        panel,
                        reward_spec,
                    ).iloc[0]
                )
    return rewards


def _evaluate_online_policy(
    policy: Any,
    context_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    panel: PanelData,
    test: pd.DataFrame,
    evaluations: dict[tuple[str, str], ActionEvaluation],
    backtester: QuantileLongShortBacktester,
    reward_spec: dict[str, Any] | None,
    label_delay_periods: int,
    feedback_mode: str = "selected",
    realized_rewards: dict[tuple[object, str, str], float] | None = None,
    record_return_series: bool = False,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Evaluate a fitted policy with leakage-safe prequential deployment.

    At date t the policy sees only state accumulated through date t-1.  The
    realized reward from date t is queued until t + label_delay_periods.
    The feedback mode is shared by all policies.  ``full_information`` is valid
    when every configured action can be replayed after the realized outcome.
    """

    if label_delay_periods <= 0:
        raise ValueError("online deployment requires a positive label delay")
    if feedback_mode not in {"selected", "full_information"}:
        raise ValueError("online feedback_mode must be selected or full_information")
    dates = tuple(sorted(test[panel.date_column].unique()))
    predictions = pd.Series(index=test.index, dtype=float)
    pending: dict[int, list[tuple[str, dict[str, float]]]] = {}
    deployment_records: list[dict[str, Any]] = []

    for date_index, date in enumerate(dates):
        released_updates = pending.pop(date_index, [])
        for context_id, rewards in released_updates:
            observe_full_information = getattr(
                policy, "observe_full_information", None
            )
            if feedback_mode == "full_information" and observe_full_information:
                observe_full_information(context_id, rewards)
            else:
                for action_id, reward in rewards.items():
                    policy.update(context_id, action_id, reward)
        for context_id in context_ids:
            date_rows = test[
                (test[panel.date_column] == date)
                & (test[panel.context_column].astype(str) == context_id)
            ]
            if date_rows.empty:
                continue
            recommendation = policy.recommend((context_id,))[context_id]
            weights = _selection_weights(recommendation)
            context_predictions: pd.Series | None = None
            action_rewards: dict[str, float] = {}
            reward_actions = (
                action_ids if feedback_mode == "full_information" else tuple(weights)
            )
            for action_id in reward_actions:
                if realized_rewards is not None:
                    action_rewards[action_id] = realized_rewards[
                        (date, context_id, action_id)
                    ]
                else:
                    evaluation = evaluations[(context_id, action_id)]
                    action_predictions = pd.Series(
                        evaluation.test_predictions,
                        index=evaluation.test_row_index,
                    ).loc[date_rows.index]
                    action_rewards[action_id] = float(
                        _realized_action_rewards(
                            date_rows,
                            action_predictions.to_numpy(),
                            panel,
                            reward_spec,
                        ).iloc[0]
                    )
            for action_id, weight in weights.items():
                evaluation = evaluations[(context_id, action_id)]
                action_predictions = pd.Series(
                    evaluation.test_predictions,
                    index=evaluation.test_row_index,
                ).loc[date_rows.index]
                weighted = action_predictions * weight
                context_predictions = (
                    weighted
                    if context_predictions is None
                    else context_predictions.add(weighted, fill_value=0.0)
                )
            release_index = date_index + label_delay_periods
            if release_index < len(dates):
                pending.setdefault(release_index, []).append(
                    (context_id, action_rewards)
                )
            if context_predictions is None:
                raise ValueError("online selection did not produce predictions")
            predictions.loc[context_predictions.index] = context_predictions
            deployment_records.append(
                {
                    "date": str(date),
                    "context_id": context_id,
                    "recommendation": recommendation,
                    "released_updates_before_decision": len(released_updates),
                }
            )

    if predictions.isna().any():
        raise ValueError("online policy did not produce predictions for all test rows")
    ordered = predictions.loc[test.index].to_numpy()
    backtest_metrics, backtest_trace = backtester.evaluate_with_trace(
        test,
        ordered,
        panel.date_column,
        panel.asset_column,
        panel.target_column,
        panel.benchmark_column,
    )
    metrics = {
        **prediction_metrics(
            test,
            ordered,
            panel.date_column,
            panel.target_column,
            backtester.annualization,
        ),
        **backtest_metrics,
    }
    deployment = {
        "deployment_mode": "online",
        "label_delay_periods": label_delay_periods,
        "feedback_mode": feedback_mode,
        "decision_count": len(deployment_records),
        "decisions": deployment_records,
    }
    audit_state = getattr(policy, "audit_state", None)
    if audit_state is not None:
        deployment["policy_audit"] = audit_state()
    if record_return_series:
        deployment["backtest_trace"] = backtest_trace
    return metrics, deployment


def _run_seed(
    scenario: dict[str, Any],
    common: dict[str, Any],
    analysis: dict[str, Any],
    seed: int,
    graph_path: Path,
    prepared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = prepared or _prepare_scenario(scenario, common, seed)
    merged = deep_merge(common, scenario.get("override", {}))
    if prepared is not None:
        cached_data_spec = _replace_seed(state["merged"]["data_provider"], seed)
        current_data_spec = _replace_seed(merged["data_provider"], seed)
        if cached_data_spec != current_data_spec:
            raise ValueError("prepared evaluations do not match the current data provider")
        if state["base_action_ids"] != tuple(
            action.action_id for action in _build_actions(merged["actions"])
        ):
            raise ValueError("prepared evaluations do not match the base action catalog")
        if state.get("action_generator_spec") != merged.get("action_generator"):
            raise ValueError("prepared evaluations do not match the action generator")
    panel = state["panel"]
    split = state["split"]
    actions = state["actions"]
    evaluations = state["evaluations"]
    context_ids = state["context_ids"]
    action_ids = state["action_ids"]
    backtester = instantiate(merged["backtester"])
    budget = int(merged["research_budget"])
    descriptors = state["descriptors"]

    policy_states = [
        _fit_policy(
            str(policy_item["id"]),
            policy_item["plugin"],
            context_ids,
            action_ids,
            evaluations,
            descriptors,
            merged["reward_sampler"],
            budget,
            seed,
            str(merged.get("validation_feedback_mode", "selected")),
        )
        for policy_item in merged["policies"]
    ]
    policy_runs = [run for run, _ in policy_states]
    full_validation_contextual, full_validation_global = _full_validation_selections(
        context_ids, action_ids, evaluations
    )
    evaluated: dict[str, Any] = {}
    rule_extractor = instantiate(merged["rule_extractor"])
    graph = ResearchGraph()

    for context_id in context_ids:
        graph.add_node(f"context::{context_id}", "Context", name=context_id)
    for action in actions:
        graph.add_node(
            f"action::{action.action_id}",
            "ResearchAction",
            action_id=action.action_id,
            operator=action.operator,
            model=action.model,
            metadata=action.metadata,
        )
    discovery = state.get("expert_discovery")
    action_generation = state.get("action_generation")
    if discovery is not None:
        for record in discovery["records"]:
            action_id = str(record["action_id"])
            candidate_node = f"candidate::{action_id}"
            graph.add_node(
                candidate_node,
                "CandidateExpert",
                action_id=action_id,
                operator=record["operator"],
                model=record["model"],
                metadata=record["metadata"],
                status=record["status"],
                proposal_score=record["proposal_score"],
                proposal_reason=record["proposal_reason"],
                supporting_contexts=record["supporting_contexts"],
                tests=record["tests"],
            )
            for parent_action_id in record["parent_action_ids"]:
                parent_node = f"action::{parent_action_id}"
                if parent_node in graph.nodes:
                    graph.add_edge(parent_node, candidate_node, "PROPOSED_MUTATION")
            retained_node = f"action::{action_id}"
            if retained_node in graph.nodes:
                graph.add_edge(candidate_node, retained_node, "RETAINED_AS")

    all_runs = policy_runs + [
        PolicyRun(
            str(analysis["reference_contextual"]),
            full_validation_contextual,
            0.0,
            (),
            {},
        ),
        PolicyRun(
            str(analysis["reference_global"]),
            full_validation_global,
            0.0,
            (),
            {},
        ),
    ]
    deployment_mode = str(merged.get("deployment_mode", "static"))
    label_delay_periods = int(merged.get("label_delay_periods", 0))
    online_rewards = (
        _precompute_online_rewards(
            context_ids,
            action_ids,
            panel,
            split.test,
            evaluations,
            merged.get("selection_reward"),
        )
        if deployment_mode == "online"
        else None
    )
    policy_state_by_id = {
        candidate_run.policy_id: policy for candidate_run, policy in policy_states
    }
    for run in all_runs:
        rules = rule_extractor.extract(run.history) if run.history else []
        deployment = {"deployment_mode": "static"}
        if deployment_mode == "online" and run.policy_id in policy_state_by_id:
            metrics, deployment = _evaluate_online_policy(
                policy_state_by_id[run.policy_id],
                context_ids,
                action_ids,
                panel,
                split.test,
                evaluations,
                backtester,
                merged.get("selection_reward"),
                label_delay_periods,
                str(merged.get("online_feedback_mode", "selected")),
                online_rewards,
                bool(merged.get("record_return_series", False)),
            )
        elif deployment_mode not in {"static", "online"}:
            raise ValueError("deployment_mode must be 'static' or 'online'")
        else:
            metrics = _evaluate_selection(
                run.selections, panel, split.test, evaluations, backtester
            )
        context_utilities = []
        for context_id, recommendation in run.selections.items():
            weights = (
                {recommendation: 1.0}
                if isinstance(recommendation, str)
                else recommendation
            )
            total_weight = sum(float(value) for value in weights.values())
            context_utilities.append(
                sum(
                    float(weight)
                    * evaluations[(context_id, action_id)].validation_mean
                    / total_weight
                    for action_id, weight in weights.items()
                )
            )
        selection_validation_utility = mean(context_utilities)
        evaluated[run.policy_id] = {
            "selections": run.selections,
            "cumulative_validation_reward": run.cumulative_validation_reward,
            "pull_counts": run.pull_counts,
            "history_hash": _canonical_hash({"history": list(run.history)}),
            "selection_validation_utility": selection_validation_utility,
            "deployment": deployment,
            "metrics": metrics,
            "rules": [rule.to_dict() for rule in rules],
        }
        policy_node = f"policy::{run.policy_id}"
        graph.add_node(policy_node, "Policy", policy_id=run.policy_id)
        outcome_node = f"outcome::{run.policy_id}::{seed}"
        graph.add_node(outcome_node, "Outcome", seed=seed, metrics=metrics)
        graph.add_edge(policy_node, outcome_node, "PRODUCED")
        for context_id, action_counts in run.pull_counts.items():
            for action_id, count in action_counts.items():
                if count == 0:
                    continue
                evidence_node = (
                    f"evidence::{run.policy_id}::{context_id}::{action_id}::{seed}"
                )
                graph.add_node(
                    evidence_node,
                    "EvidenceAggregate",
                    context_id=context_id,
                    action_id=action_id,
                    pulls=count,
                )
                graph.add_edge(policy_node, evidence_node, "OBSERVED")
                graph.add_edge(evidence_node, f"action::{action_id}", "EVALUATED")
        for context_id, recommendation in run.selections.items():
            selected_weights = (
                {recommendation: 1.0}
                if isinstance(recommendation, str)
                else recommendation
            )
            for action_id, weight in selected_weights.items():
                graph.add_edge(
                    policy_node,
                    f"action::{action_id}",
                    "SELECTED_UNDER",
                    context_id=context_id,
                    weight=float(weight),
                )
        for rule in rules:
            rule_node = f"tacit::{rule.rule_id}::{run.policy_id}"
            graph.add_node(rule_node, "TacitRule", **rule.to_dict())
            graph.add_edge(policy_node, rule_node, "EXTRACTED")

    graph.save(graph_path)
    return {
        "seed": seed,
        "contexts": list(context_ids),
        "actions": list(action_ids),
        "train_dates": int(split.train[panel.date_column].nunique()),
        "validation_dates": int(split.validation[panel.date_column].nunique()),
        "test_dates": int(split.test[panel.date_column].nunique()),
        "validation_action_matrix": {
            context_id: {
                action_id: evaluations[(context_id, action_id)].validation_mean
                for action_id in action_ids
            }
            for context_id in context_ids
        },
        "expert_discovery": discovery,
        "action_generation": action_generation,
        "policies": evaluated,
    }


def _prepare_scenario(
    scenario: dict[str, Any],
    common: dict[str, Any],
    evaluation_seed: int,
) -> dict[str, Any]:
    merged = deep_merge(common, scenario.get("override", {}))
    provider = instantiate(_replace_seed(merged["data_provider"], evaluation_seed))
    panel = provider.load()
    splitter = instantiate(merged["splitter"])
    split = splitter.split(panel)
    base_actions = _build_actions(merged["actions"])
    generated_actions: tuple[ActionDefinition, ...] = ()
    action_generation_payload = None
    if "action_generator" in merged:
        generator = instantiate(merged["action_generator"])
        generated_actions = tuple(generator.generate(panel, base_actions))
        generated_ids = [action.action_id for action in generated_actions]
        if len(generated_ids) != len(set(generated_ids)):
            raise ValueError("action generator returned duplicate action ids")
        overlap = set(generated_ids) & {action.action_id for action in base_actions}
        if overlap:
            raise ValueError(
                f"generated action ids overlap the base catalog: {sorted(overlap)}"
            )
        action_generation_payload = {
            "generator": merged["action_generator"],
            "generated_action_ids": generated_ids,
        }
    catalog_actions = base_actions + generated_actions
    actions = catalog_actions
    discovery_payload = None
    if "expert_discovery" in merged:
        discovery_train = _purge_unobservable_labels(
            split.train,
            panel.date_column,
            int(merged.get("label_delay_periods", 0)),
        )
        discovery_engine = instantiate(
            _replace_seed(merged["expert_discovery"], evaluation_seed)
        )
        discovery_result = discovery_engine.discover(
            panel,
            discovery_train,
            catalog_actions,
            fit_scope=str(merged.get("fit_scope", "per_context")),
        )
        actions = base_actions + discovery_result.retained_actions
        discovery_payload = discovery_result.to_dict()
    evaluations = _evaluate_action_catalog(
        panel,
        split,
        actions,
        evaluation_seed,
        fit_scope=str(merged.get("fit_scope", "per_context")),
        refit_on_validation=bool(merged.get("refit_on_validation", False)),
        test_refit_frequency=int(merged.get("test_refit_frequency", 0)),
        label_delay_periods=int(merged.get("label_delay_periods", 0)),
        selection_reward=merged.get("selection_reward"),
    )
    context_ids = tuple(
        sorted(split.validation[panel.context_column].astype(str).unique())
    )
    action_ids = tuple(action.action_id for action in actions)
    descriptors = None
    if "descriptor_encoder" in merged:
        encoder = instantiate(merged["descriptor_encoder"])
        descriptor_train = _purge_unobservable_labels(
            split.train,
            panel.date_column,
            int(merged.get("label_delay_periods", 0)),
        )
        descriptors = encoder.encode(panel, descriptor_train, actions)
    return {
        "merged": merged,
        "panel": panel,
        "split": split,
        "base_action_ids": tuple(action.action_id for action in base_actions),
        "action_generator_spec": merged.get("action_generator"),
        "actions": actions,
        "evaluations": evaluations,
        "context_ids": context_ids,
        "action_ids": action_ids,
        "backtester": instantiate(merged["backtester"]),
        "budget": int(merged["research_budget"]),
        "descriptors": descriptors,
        "expert_discovery": discovery_payload,
        "action_generation": action_generation_payload,
    }


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    policy_ids = sorted(runs[0]["policies"])
    aggregate: dict[str, Any] = {}
    for policy_id in policy_ids:
        metric_names = sorted(runs[0]["policies"][policy_id]["metrics"])
        metrics: dict[str, Any] = {}
        for metric_name in metric_names:
            values = [
                float(run["policies"][policy_id]["metrics"][metric_name])
                for run in runs
            ]
            deviation = stdev(values) if len(values) > 1 else 0.0
            metrics[metric_name] = {
                "mean": mean(values),
                "std": deviation,
                "ci95_half_width": 1.96 * deviation / np.sqrt(len(values)),
                "values": values,
            }
        aggregate[policy_id] = {"metrics": metrics}
    return aggregate


def _paired_comparison(
    runs: list[dict[str, Any]],
    candidate: str,
    baseline: str,
    metric_names: tuple[str, ...],
) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    for metric_name in metric_names:
        candidate_values = np.asarray(
            [run["policies"][candidate]["metrics"][metric_name] for run in runs],
            dtype=float,
        )
        baseline_values = np.asarray(
            [run["policies"][baseline]["metrics"][metric_name] for run in runs],
            dtype=float,
        )
        differences = candidate_values - baseline_values
        deviation = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
        comparisons[metric_name] = {
            "paired_difference_mean": float(differences.mean()),
            "paired_difference_std": deviation,
            "paired_ci95_half_width": 1.96 * deviation / np.sqrt(len(differences)),
            "win_rate": float(np.mean(differences > 0)),
            "paired_differences": differences.tolist(),
        }
    return {
        "candidate": candidate,
        "baseline": baseline,
        "metrics": comparisons,
    }


def _selection_quality(
    runs: list[dict[str, Any]],
    candidate: str,
    baseline: str,
    reference_contextual: str,
    reference_global: str,
) -> dict[str, Any]:
    records: list[dict[str, float | None]] = []
    for run in runs:
        policies = run["policies"]
        candidate_value = float(policies[candidate]["selection_validation_utility"])
        baseline_value = float(policies[baseline]["selection_validation_utility"])
        contextual_value = float(
            policies[reference_contextual]["selection_validation_utility"]
        )
        global_value = float(policies[reference_global]["selection_validation_utility"])
        opportunity = contextual_value - global_value
        relative_opportunity = opportunity / max(abs(global_value), 1e-12)
        capture = (
            (candidate_value - global_value) / opportunity
            if opportunity > 1e-12 and relative_opportunity > 0.01
            else None
        )
        records.append(
            {
                "candidate": candidate_value,
                "baseline": baseline_value,
                "full_validation_contextual": contextual_value,
                "full_validation_global": global_value,
                "opportunity": opportunity,
                "capture": capture,
            }
        )
    captures = [float(item["capture"]) for item in records if item["capture"] is not None]
    return {
        "candidate_mean": mean(float(item["candidate"]) for item in records),
        "baseline_mean": mean(float(item["baseline"]) for item in records),
        "full_validation_contextual_mean": mean(
            float(item["full_validation_contextual"]) for item in records
        ),
        "full_validation_global_mean": mean(
            float(item["full_validation_global"]) for item in records
        ),
        "opportunity_mean": mean(float(item["opportunity"]) for item in records),
        "capture_mean": mean(captures) if captures else None,
        "per_seed": records,
    }


def _beta_comparison(runs: list[dict[str, Any]], candidate: str) -> dict[str, Any]:
    active_cumulative = np.asarray(
        [
            run["policies"][candidate]["metrics"]["long_only_cumulative_return"]
            - run["policies"][candidate]["metrics"]["benchmark_cumulative_return"]
            for run in runs
        ],
        dtype=float,
    )
    deviation = (
        float(active_cumulative.std(ddof=1)) if len(active_cumulative) > 1 else 0.0
    )
    return {
        "candidate": candidate,
        "active_cumulative_difference_mean": float(active_cumulative.mean()),
        "active_cumulative_ci95_half_width": (
            1.96 * deviation / np.sqrt(len(active_cumulative))
        ),
        "active_cumulative_win_rate": float(np.mean(active_cumulative > 0)),
        "annualized_alpha_mean": mean(
            run["policies"][candidate]["metrics"]["annualized_alpha"]
            for run in runs
        ),
        "information_ratio_mean": mean(
            run["policies"][candidate]["metrics"]["information_ratio"]
            for run in runs
        ),
        "market_beta_mean": mean(
            run["policies"][candidate]["metrics"]["market_beta"]
            for run in runs
        ),
        "active_cumulative_differences": active_cumulative.tolist(),
    }


def _aggregate_action_matrix(runs: list[dict[str, Any]]) -> dict[str, Any]:
    contexts = runs[0]["contexts"]
    actions = runs[0]["actions"]
    return {
        context_id: {
            action_id: {
                "mean": mean(
                    run["validation_action_matrix"][context_id][action_id]
                    for run in runs
                ),
                "values": [
                    run["validation_action_matrix"][context_id][action_id]
                    for run in runs
                ],
            }
            for action_id in actions
        }
        for context_id in contexts
    }


def _write_report(result: dict[str, Any], path: Path) -> None:
    report_metrics = result["analysis"]["report_metrics"]
    lines = [
        "# Tacit-Agent Pre-Experiment Report",
        "",
        "All reported policy results use the same data, temporal split, action catalog,",
        "research budget, transaction costs, and untouched test period.",
        "",
    ]
    for scenario_id, scenario in result["scenarios"].items():
        lines.extend([f"## Scenario: {scenario_id}", ""])
        action_matrix = scenario["action_matrix"]
        action_ids = list(next(iter(action_matrix.values())).keys())
        lines.extend(
            [
                "### Mean validation RankIC by context and joint action",
                "",
                "| Context | " + " | ".join(action_ids) + " |",
                "|---|" + "---:|" * len(action_ids),
            ]
        )
        for context_id, action_values in action_matrix.items():
            best_action = max(action_ids, key=lambda key: action_values[key]["mean"])
            formatted = []
            for action_id in action_ids:
                value = f"{action_values[action_id]['mean']:.4f}"
                formatted.append(f"**{value}**" if action_id == best_action else value)
            lines.append(f"| {context_id} | " + " | ".join(formatted) + " |")
        lines.append("")
        rows = []
        for policy_id, payload in scenario["aggregate"].items():
            metrics = payload["metrics"]
            rows.append(
                [policy_id]
                + [metrics[item["key"]]["mean"] for item in report_metrics]
            )
        headers = ["Policy"] + [str(item["label"]) for item in report_metrics]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|---|" + "---:|" * len(report_metrics))
        for row in sorted(rows):
            formatted = [str(row[0])] + [f"{float(value):.4f}" for value in row[1:]]
            lines.append("| " + " | ".join(formatted) + " |")
        comparison = scenario["comparison"]["metrics"]
        selection_quality = scenario["selection_quality"]
        beta_comparison = scenario["beta_comparison"]
        capture = selection_quality["capture_mean"]
        capture_text = "n/a" if capture is None else f"{capture:.3f}"
        lines.extend(
            [
                "",
                "### Candidate long-only versus equal-weight beta benchmark",
                "",
                "| Active cumulative difference | 95% CI half-width | Win rate | "
                "Annualized alpha | Information ratio | Market beta |",
                "|---:|---:|---:|---:|---:|---:|",
                "| "
                f"{beta_comparison['active_cumulative_difference_mean']:.4f} | "
                f"{beta_comparison['active_cumulative_ci95_half_width']:.4f} | "
                f"{beta_comparison['active_cumulative_win_rate']:.1%} | "
                f"{beta_comparison['annualized_alpha_mean']:.4f} | "
                f"{beta_comparison['information_ratio_mean']:.4f} | "
                f"{beta_comparison['market_beta_mean']:.4f} |",
                "",
                "### Validation action-selection quality",
                "",
                "| Candidate utility | Baseline utility | Full contextual | "
                "Full global | Opportunity | Capture |",
                "|---:|---:|---:|---:|---:|---:|",
                "| "
                f"{selection_quality['candidate_mean']:.4f} | "
                f"{selection_quality['baseline_mean']:.4f} | "
                f"{selection_quality['full_validation_contextual_mean']:.4f} | "
                f"{selection_quality['full_validation_global_mean']:.4f} | "
                f"{selection_quality['opportunity_mean']:.4f} | {capture_text} |",
                "",
                "### Paired contextual-versus-global comparison",
                "",
                "| Metric | Mean difference | 95% CI half-width | Win rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for metric_item in report_metrics:
            metric_name = str(metric_item["key"])
            item = comparison[metric_name]
            lines.append(
                "| "
                f"{metric_name} | {item['paired_difference_mean']:.4f} | "
                f"{item['paired_ci95_half_width']:.4f} | {item['win_rate']:.1%} |"
            )
        lines.extend(
            [
                "",
                "The synthetic Sharpe ratio is a mechanism diagnostic, not a live-trading",
                "expectation. Signal strength, capacity, and market impact are intentionally",
                "simplified in this stage.",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_preexperiment(config_path: str | Path) -> dict[str, Any]:
    config = load_json(config_path)
    require_keys(
        config,
        ("project", "output_dir", "seeds", "common", "scenarios", "analysis"),
        "config",
    )
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = Path(config_path).resolve().parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_catalogs = [
        {
            "actions": deep_merge(config["common"], scenario.get("override", {}))[
                "actions"
            ],
            "action_generator": deep_merge(
                config["common"], scenario.get("override", {})
            ).get("action_generator"),
            "expert_discovery": deep_merge(
                config["common"], scenario.get("override", {})
            ).get("expert_discovery"),
        }
        for scenario in config["scenarios"]
    ]
    base_catalog_hashes = {
        _canonical_hash(
            {
                "actions": item["actions"],
                "action_generator": item["action_generator"],
            }
        )
        for item in scenario_catalogs
    }
    full_catalog_contract_hashes = {
        _canonical_hash(item) for item in scenario_catalogs
    }
    result: dict[str, Any] = {
        "project": config["project"],
        "config_hash": _canonical_hash(config),
        "source_hash": _source_fingerprint(),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "fairness_contract": {
            "same_temporal_split": True,
            "same_action_catalog": True,
            "same_action_catalog_scope": "within each scenario",
            "same_base_action_catalog_across_scenarios": len(base_catalog_hashes) == 1,
            "same_catalog_construction_across_scenarios": (
                len(full_catalog_contract_hashes) == 1
            ),
            "same_research_budget": True,
            "same_transaction_costs": True,
            "test_hidden_from_policy": True,
            "test_outcomes_available_before_decision": False,
            "online_feedback_is_delayed": str(
                config["common"].get("deployment_mode", "static")
            )
            == "online",
        },
        "analysis": config["analysis"],
        "scenarios": {},
    }
    for scenario in config["scenarios"]:
        scenario_id = str(scenario["id"])
        runs = []
        reuse_evaluations = bool(
            config["common"].get("reuse_evaluations_across_seeds", False)
        )
        prepared = (
            _prepare_scenario(
                scenario,
                config["common"],
                int(config["common"].get("evaluation_seed", 0)),
            )
            if reuse_evaluations
            else None
        )
        for seed in config["seeds"]:
            graph_path = output_dir / "graphs" / f"{scenario_id}__seed-{seed}.json"
            runs.append(
                _run_seed(
                    scenario,
                    config["common"],
                    config["analysis"],
                    int(seed),
                    graph_path,
                    prepared=prepared,
                )
            )
        aggregate = _aggregate_runs(runs)
        analysis = config["analysis"]
        comparison = _paired_comparison(
            runs,
            candidate=str(analysis["candidate"]),
            baseline=str(analysis["baseline"]),
            metric_names=tuple(item["key"] for item in analysis["report_metrics"]),
        )
        selection_quality = _selection_quality(
            runs,
            candidate=str(analysis["candidate"]),
            baseline=str(analysis["baseline"]),
            reference_contextual=str(analysis["reference_contextual"]),
            reference_global=str(analysis["reference_global"]),
        )
        beta_comparison = _beta_comparison(
            runs, candidate=str(analysis["candidate"])
        )
        result["scenarios"][scenario_id] = {
            "description": scenario.get("description", ""),
            "runs": runs,
            "aggregate": aggregate,
            "comparison": comparison,
            "selection_quality": selection_quality,
            "beta_comparison": beta_comparison,
            "action_matrix": _aggregate_action_matrix(runs),
        }

    result_path = output_dir / "summary.json"
    with result_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    _write_report(result, output_dir / "report.md")
    return result
