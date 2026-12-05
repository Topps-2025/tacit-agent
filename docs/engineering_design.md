# Engineering Design

## Design objective

Tacit-Agent is implemented as a configuration-driven research runtime rather than a fixed factor-mining script. A workflow configuration supplies dotted Python entry points and constructor parameters for every replaceable component. The orchestration layer never branches on a specific factor name, model family, policy class, data vendor, or LLM provider.

The current executable slice validates one part of the full research thesis: context-dependent selection of factor-representation and model actions under a matched research budget.

## Runtime architecture

```text
JSON configuration
       |
       v
Plugin loader ----------------------------+
       |                                  |
       v                                  v
DataProvider -> TemporalSplitter -> Base action catalog
                                      |
                         training-only expert discovery
                         proposal window -> purged OOS retention
                                      |
                                      v
                         Expanded action catalog
                         FactorOperator + ModelAdapter
                                      |
                                      v
                         validation reward streams
                                      |
                    +-----------------+----------------+
                    |                 |                |
               RandomPolicy      GlobalUCB      ContextualUCB
                    |                 |                |
                    +-----------------+----------------+
                                      |
                                      v
                         frozen test predictions
                                      |
                          RankIC + costed backtest
                                      |
                 JSON summary + Markdown report + graph
```

## Core contracts

### Data provider

A provider implements `load() -> PanelData`. `PanelData` declares feature, date, asset, target, and observable-context columns. It validates missing columns, missing values, and duplicate date-asset rows.

An external point-in-time market dataset can be connected by adding a provider class and changing only the configuration entry point.

### Temporal splitter

A splitter returns disjoint and ordered train, validation, and test frames. The default splitter operates on complete dates, so assets from one date cannot be divided across temporal folds. The workflow rejects a context that is absent from any required fold instead of silently dropping it.

### Factor operator

A factor operator implements:

```python
fit(train_frame, feature_columns)
transform(frame, feature_columns) -> DataFrame
```

Only training data may be used in `fit`. Built-in examples include identity, pairwise interaction, hinge, and sine-cosine representations. A new symbolic factor DSL, frequency transform, neural encoder, or domain operator can be added without modifying the workflow.

### Model adapter

A model adapter implements `fit(features, target)` and `predict(features)`. Ridge and random-forest adapters demonstrate linear and nonlinear model families. XGBoost, LightGBM, PyTorch, or remote training services can implement the same contract.

### Research policy

A policy receives a context ID, valid action IDs, and rewards that are available
under the configured feedback protocol. It implements reset, select, update, and
recommend; full-information policies may additionally consume one delayed reward
map for all replayable actions. The current catalog includes random, UCB,
Thompson, graph-shared LinUCB, discounted contextual Hedge, and graph-tacit
adaptive Hedge policies.

The policy layer now also supports graph-structured policy-granularity control.
`GraphConservativeBranchPolicy` freezes a global validation parent and activates
context branches only after paired online evidence clears a confidence bound.
`GraphTypedPolicyRouter` uses typed action metadata to route an entire factor
family to global, contextual-static, or adaptive learning. Route definitions are
configuration data; no dataset names appear in policy code.

### Backtester

The backtester receives a prequential sequence of predictions. It constructs both
a dollar-neutral top-bottom quantile portfolio and a long-only top-quantile
portfolio, supports configurable holding periods, drifts holdings between
rebalance dates, charges turnover-based transaction costs, and reports cumulative
return, annualized return and volatility, Sharpe ratio, drawdown, turnover, beta,
alpha, and information ratio.

## End-to-end workflow

1. Load and hash the JSON configuration.
2. Instantiate the data provider and temporal splitter through entry points.
3. Validate point-in-time panel structure and split ordering.
4. Instantiate every representation-model action from the base catalog.
5. Optionally construct typed expert candidates on an early proposal window.
6. Evaluate candidates on later purged expanding folds, compare each candidate
   with the strongest incumbent per context, control the family of tests with
   BH-FDR, and add only retained experts to the executable action catalog.
7. Purge forward labels that are not observable at each outer fit boundary.
8. Fit every retained action on training history and create purged validation reward streams.
9. Refit action models on an expanding walk-forward schedule for test predictions.
10. Give each policy the same validation feedback mode, context schedule, and budget.
11. At each test date, request a context-specific action or sparse ensemble before
   the date's target is revealed.
12. Release the realized action-reward map only after the configured label delay;
    in full-information mode, all replayable actions receive the same delayed map.
13. Update the policy and continue prequentially without revising past decisions.
14. Compute prediction and portfolio metrics under identical costs and execution.
15. Extract evidence-backed candidate tacit rules and save graph provenance,
    pull counts, history hashes, per-run evidence, aggregates, and reports.

## Research graph

The graph records contexts, candidate experts, retained actions, policies,
evidence aggregates, outcomes, selected-under relations, and extracted tacit
rules. Candidate nodes retain their complete operator/model specifications,
proposal parents, OOS context contrasts, adjusted p-values, and retention status.
Training-only cross-validated
action and group evidence is encoded as graph-aligned descriptors and used by the
graph-tacit policies as a decaying prior. Graph JSON remains executable provenance
rather than an unrestricted LLM memory store.

## Tacit-rule boundary

The rule extractor never asks an LLM to invent confidence. It groups observed context-action rewards, requires minimum support, measures empirical advantage, and emits a rule with an invalidation condition. The current rule is local to an observed context. Cross-context rule transfer remains unproven and must be tested separately.

## LLM boundary

The LLM integration uses an OpenAI-compatible client configured by base URL, model name, environment-variable name, timeout, and generation parameters. `StructuredActionProposer` can only rank action IDs already present in the catalog. It cannot execute code, add an unvalidated action, access test outcomes, or modify evaluation metrics.

The local DeepSeek smoke test returned a valid schema-constrained ranking and is stored in `experiments/llm-smoke.json`. The API key is read from the ignored `.env` file and is never written to experiment artifacts.

## Failure handling and reproducibility

- The configuration hash is stored with every summary.
- Seeds are expanded into data generation, stochastic models, policies, and schedules.
- Deterministic or seeded feedback plugins provide matched evidence to every policy.
- Delayed online rewards are precomputed once and shared exactly across policies.
- Pull counts and history hashes make budget use auditable without storing secrets or prompts in graph nodes.
- Duplicate action IDs and unknown policy actions are rejected.
- Missing predictions, missing contexts, temporal overlap, and invalid graph edges fail loudly.
- Large or private datasets remain outside Git; lightweight manifests and results remain tracked.
- Dataset caches and regenerable runs are resolved through explicit
  `${env:TACIT_AGENT_DATA_ROOT}` and `${env:TACIT_AGENT_RUN_ROOT}` markers. Local
  `.env` and `.env.local` files are ignored by Git.
- Optional per-period backtest traces support dependence-aware block-bootstrap
  comparisons without treating repeated policy seeds as independent markets.

## Extension points

The following additions require a new plugin but no workflow changes:

- a real point-in-time equity or futures panel;
- a formula-based factor generator;
- an XGBoost or neural model adapter;
- a contextual best-arm identification policy;
- a Bayesian optimizer over structured actions;
- a learned context encoder;
- a production backtester;
- a different OpenAI-compatible or custom LLM client.

## Current limitations

The base action catalog remains deliberately small. The discovery layer can
compose identity, interaction, hinge, and periodic representations with configured
model templates. After the frozen Investment failure, branch construction was
changed from standalone transforms to parent-preserving feature unions. A parent
model produces proposal-window residuals; atomic mutations are ranked against
those residuals and then accepted or rejected only on later purged folds. The
system does not yet mutate objectives, horizons, or execution rules and does not
yet accept LLM-generated typed candidates. Development results show
that graph priors and group transfer can improve over a strong online expert
baseline, but the improvement does not survive the frozen size-momentum holdout.
The system therefore does not establish live profitability, capacity,
market-impact robustness, or cross-family tacit-rule transfer. The next bottleneck
is adding graph/tacit transfer learned from prior tasks, then freezing the revised
residual-augmentation design for a new real-data holdout. Synthetic benchmarks
separate both evidence-guided from target-blind allocation and residual
augmentation from standalone mutation under matched budgets; they do not yet
show cross-task tacit transfer or renewed real-data superiority.
