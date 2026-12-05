# Research Vision

## Running scenario

Consider an autonomous quantitative researcher with a fixed budget of 500 backtests. It receives several factor groups: valuation ratios, price-volume patterns, analyst revisions, event signals, and alternative-data features. Each group may exhibit a different relation to future returns. Some relations are approximately additive, some are thresholded, some are local in time or frequency, and some appear only under specific regimes.

A global workflow applies roughly the same research policy everywhere: generate a candidate, fit one preferred model family, score it, and retain the best result. This policy can be competent on average and still be systematically wrong for identifiable subsets of the research space.

Tacit-Agent instead treats research as a contextual decision process. Before spending the next unit of budget, it asks which representation, model family, and experimental operator is most promising for the current factor group and accumulated evidence. Its decision is informed by an executable research graph and by explicit, testable rules extracted from earlier contrasts.

## Why the problem matters

The scarce resource is not only data or model capacity. It is the sequence of research decisions made under a limited experimental budget. If the appropriate inductive bias changes across factor groups, a context-free policy wastes budget by repeatedly applying the wrong search pattern. A better policy could improve both discovery efficiency and the quality of the final out-of-sample strategy.

The research value is therefore a measurable capability claim:

> Under matched data, information, compute, and backtest budgets, a contextual research policy should capture more of the attainable factor-model advantage than global or context-free policies.

## Core difficulties

### 1. Heterogeneity must be observable enough to exploit

Different best actions are not sufficient. The agent needs pre-action context that predicts which action is appropriate. If factor-model differences are entirely idiosyncratic or visible only after the test period, no contextual policy can reliably exploit them.

### 2. The action space is structured and expensive

The agent chooses combinations of factor representation, temporal or frequency operator, model family, hyperparameters, and evaluation operation. These decisions are conditional rather than independent, while each financial experiment is noisy and costly.

### 3. Experimental outcomes are not reusable by default

A backtest table records what happened but not necessarily why it should affect the next decision. Reuse requires typed provenance, comparable contrasts, scoped conditions, confidence, and an explicit invalidation rule.

### 4. The agent may change its own evaluation environment

An evolving research harness can increase capability, but it can also create leakage, metric drift, or incomparable evidence. Harness changes therefore require versioned interfaces and regression tests.

## Proposed solution

Tacit-Agent combines four layers:

1. **Research graph:** organizes factor groups, representations, operators, models, experiments, outcomes, and derived rules as typed nodes and edges.
2. **Contextual selector:** allocates research budget among structured actions using observable context and uncertainty.
3. **Tacit-rule learner:** converts repeated, controlled experimental contrasts into scoped action preferences that can be retrieved and falsified.
4. **Evolution controller:** proposes graph branches and bounded harness changes, then admits them only after validation on held-out contexts and regression tests.

The initial implementation should remain smaller than this complete vision. Stage 0 tests only whether contextual selection produces a real advantage in a controlled environment. Later stages add the graph, tacit rules, and harness evolution one at a time.

## Conditions under which the idea fails

The motivation is weakened or rejected if any of the following holds:

- the best research action is effectively invariant across relevant contexts;
- the heterogeneous optimum exists but cannot be predicted from information available before action selection;
- a sufficiently strong global policy matches the contextual policy under equal budgets;
- tacit rules do not transfer beyond the experiments that generated them;
- apparent gains disappear under temporal holdouts, repeated seeds, and multiple-testing controls.
