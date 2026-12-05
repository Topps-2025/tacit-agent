# Method Concept

## 1. Research decision problem

At research step `t`, the agent observes context `c_t`, selects an action `a_t`, pays cost `k(a_t)`, and receives an experimental observation `y_t` and utility `r_t`. The history is

```text
H_t = {(c_i, a_i, y_i, r_i, k_i)} for i < t.
```

The context may include the factor group, horizon, representation statistics, market regime descriptors, prior experiment summaries, and remaining budget. The action may select a representation operator, model family, training configuration, comparison design, or a bounded graph expansion.

The research policy is

```text
pi(a | c, H, B),
```

where `B` is the remaining budget. The policy objective is not merely to maximize the next backtest score. It should optimize a budgeted utility that combines discovery quality, robustness, novelty of evidence, and cost.

## 2. When contextual selection can help

Let `mu(c, a)` be the expected utility of action `a` in context `c`. A simple heterogeneity quantity is

```text
H = E_c[max_a mu(c, a)] - max_a E_c[mu(c, a)].
```

`H` is the oracle advantage of context-dependent action selection over the best single global action. If `H = 0`, contextual selection has no population-level advantage in this abstraction. If `H > 0`, a learnable contextual policy may capture part of that advantage.

For a contextual policy with expected utility `J_context`, a global baseline `J_global`, and an oracle `J_oracle`, define oracle-advantage capture as

```text
rho = (J_context - J_global) / (J_oracle - J_global).
```

This normalized quantity directly tests the intended "human-has-it, we-are-stronger" contribution: prior systems may already search and optimize, while Tacit-Agent aims to capture more of the context-dependent opportunity under the same budget.

## 3. Executable research graph

The graph is not merely a semantic memory. It is the state representation and provenance layer of the research process.

### Node types

- `Context`: observable pre-action descriptors;
- `FactorGroup`: a family of economic or statistical signals;
- `Representation`: time-domain, frequency-domain, cross-sectional, event-aligned, or learned views;
- `Operator`: an atomic transformation or experimental operation;
- `Model`: a model family and validated configuration;
- `Experiment`: an immutable execution record;
- `Outcome`: metrics, uncertainty, failures, and costs;
- `Decision`: the selector's choice and its logged rationale;
- `TacitRule`: a scoped, testable action preference.

### Edge examples

- `DERIVED_FROM`
- `TRANSFORMED_BY`
- `TRAINED_WITH`
- `EVALUATED_IN`
- `OUTPERFORMS_UNDER`
- `CONTRADICTS`
- `SUPPORTS_RULE`
- `INVALIDATES_RULE`
- `EXPANDS_TO`

Every executable edge points to a validated operator or immutable artifact. Free-form LLM text can propose graph edits but cannot execute them directly.

## 4. Policy hierarchy

The complete policy can be decomposed into three decisions:

1. **Branch selection:** choose which factor group or unresolved hypothesis deserves budget.
2. **Action selection:** choose a representation-model-experiment operation within the branch.
3. **Evidence consolidation:** decide whether an observation should update a local estimate, create a candidate tacit rule, invalidate a rule, or trigger a new branch.

Candidate selectors include contextual bandits, hierarchical Bayesian optimization, learned ranking policies, and planner-ranker hybrids. The final choice should be made after Stage 0 reveals the action-space size, feedback delay, and degree of non-stationarity.

## 5. Tacit knowledge as a testable object

A tacit rule is represented as

```text
R = (predicate, preferred_action, avoided_action,
     expected_advantage, confidence, support, invalidation_condition).
```

Example:

```text
When a price-volume factor has short-horizon local periodicity and high turnover,
prefer a frequency-aware representation plus a regularized tree model over a raw
sequence model; retire the rule if its advantage is non-positive on two new
temporal folds.
```

The LLM may summarize candidate rules, but the rule's support and confidence must come from structured contrasts. Retrieval is conditioned on predicate overlap and evidence quality, not textual similarity alone.

## 6. Evolution boundary

Tacit-Agent may eventually evolve the research harness, but only through typed patches:

- add a validated representation operator;
- add a model adapter that satisfies the training interface;
- add a metric with an explicit direction and aggregation rule;
- add a graph relation or context field with migration tests.

Changes to temporal split logic, target construction, or leakage controls require separate approval and full benchmark regeneration. This protects comparability without turning governance into the scientific contribution.
