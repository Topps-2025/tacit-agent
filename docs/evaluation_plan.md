# Evaluation Plan

## Primary question

Under matched data, information, backtest count, and compute budgets, does Tacit-Agent discover stronger and more robust factor-model combinations than context-free search policies and existing autonomous research workflows?

## Evaluation levels

### Level 0: Identifiability in a synthetic environment

Construct contexts with known data-generating processes and known best model families. Compare random selection, a global bandit, a contextual bandit, and an oracle. This level tests whether the proposed advantage exists and whether the selector can learn it.

### Level 1: Controlled financial factor benchmark

Use fixed factor groups, representations, model adapters, temporal splits, and budgets. Disable free-form harness evolution. This isolates the value of contextual selection and graph-organized evidence.

### Level 2: Tacit-rule transfer

Train or extract rules on source factor groups, periods, or markets, then evaluate their effect on unseen contexts. Compare retrieval with no memory, raw episodic memory, textual summaries, and structured tacit rules.

### Level 3: Bounded system evolution

Allow the agent to propose new graph branches or validated operators. Evaluate whether the additional flexibility improves held-out discovery without increasing invalid runs, leakage, or cost disproportionately.

## Primary metrics

- **Discovery-curve area:** best validated utility found as a function of spent budget.
- **Budget to threshold:** experiments or compute needed to reach a predefined out-of-sample target.
- **Full-validation opportunity capture:** fraction of validation action-selection opportunity captured relative to full-validation contextual and global references; it is not computed from test metrics.
- **Out-of-sample quality:** RankIC, portfolio return, Sharpe ratio, drawdown, and turnover where appropriate.
- **Worst-context performance:** robustness across factor groups, horizons, periods, and regimes.
- **Transfer gain:** improvement on unseen contexts after retrieving tacit rules.
- **Operational cost:** wall-clock time, model calls, tokens, and failed experiments.

## Advantage-region analysis

The main paper should report where the method is stronger, not merely one aggregate win. Candidate axes include:

- estimated factor-model heterogeneity;
- context predictability;
- action budget;
- noise level and feedback delay;
- number of factor groups and model families;
- distribution shift between rule source and target.

An advantage region is scientific characterization, not a retreat to a risk-management scope. It establishes the measurable conditions under which the capability improvement exists.

## Baselines

At minimum, compare against:

- random and uniform allocation;
- best fixed global action in hindsight;
- global multi-armed bandit;
- contextual bandit without graph or tacit rules;
- Bayesian or evolutionary search with the same action space;
- an LLM planner with raw history;
- an LLM planner with episodic retrieval;
- the closest reproducible autonomous research-agent workflow.

All adaptive baselines must receive the same observable context and comparable compute.

## Ablations

- remove context features;
- replace the graph with a flat log;
- remove tacit-rule retrieval;
- use LLM-only rule confidence;
- remove invalidation conditions;
- freeze graph expansion;
- replace the selector with random, global, or oracle policies;
- vary the rule support threshold and retrieval scope.

## Validity controls

Use walk-forward or nested temporal evaluation, train-only preprocessing, point-in-time data, repeated seeds, uncertainty intervals, transaction-cost assumptions, and explicit multiple-testing accounting. These controls validate the capability claim; they are not positioned as the core contribution.

## Negative results that would reject the thesis

- `H` is negligible on realistic factor groups;
- a strong global policy matches contextual selection within uncertainty;
- context features fail to predict relative action value out of sample;
- structured tacit rules do not outperform raw history or simple retrieval;
- gains require unmatched compute or vanish after temporal and multiple-testing controls.
