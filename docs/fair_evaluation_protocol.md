# Fair Evaluation Protocol

## Comparison contract

Every adaptive policy must receive:

- the same point-in-time data and observable context;
- the same chronological train, validation, and test dates;
- the same factor-representation and model action catalog;
- the same number of validation feedback pulls;
- the same transaction-cost assumptions;
- the same stochastic seed set;
- the same validation and online feedback mode;
- no target from date t before the date-t decision;
- the same label delay before date-t outcomes may update a policy.

The complete action catalog is fitted and cached once per context and evaluation
seed. This shared cache is evaluation infrastructure rather than policy-specific
compute. In delayed full-information mode, every action may be replayed after the
outcome becomes observable, and every policy receives the identical reward map.
In selected-action mode, only chosen actions receive feedback. Research budget and
feedback mode must be reported together; wall-clock and model-training cost must
also be reported when actions have materially different real costs.

## Prequential test protocol

The real-data benchmark is not a static "select once, score once" test. At each
test date, the policy first emits an action or sparse ensemble using only prior
state. Predictions are recorded, the outcome is revealed later, and the resulting
reward becomes available after the configured label delay. This is online
evaluation, not post-hoc test tuning: past decisions are immutable and future
targets are never visible.

## Metrics

### Factor and model quality

- mean cross-sectional RankIC on untouched test dates;
- RankIC information ratio;
- context-action validation matrix;
- selected action by context;
- worst-context RankIC in later real-data experiments.

### Portfolio quality

- cumulative and annualized return;
- annualized volatility and Sharpe ratio;
- maximum drawdown;
- turnover and transaction costs.
- long-only return relative to the official market benchmark;
- beta, annualized alpha, active return, and information ratio;
- sensitivity to execution frequency.

### Research-policy quality

- paired contextual-minus-global metric difference by seed;
- win rate across paired seeds;
- 95% confidence interval for the paired difference;
- validation budget and cumulative validation reward;
- full-validation opportunity capture when the contextual opportunity is non-negligible.

## Full-validation references

The full-validation contextual and global selectors are diagnostic references. They use all validation rewards and are never presented as deployable policies. Test labels are not used to choose either mapping, and neither mapping is an oracle for test performance.

Opportunity capture is computed only from validation action-selection utility. It is reported when the full-validation contextual selector exceeds the full-validation global selector by more than one percent relative to the global validation utility. Otherwise the denominator is considered too small and the ratio is reported as not applicable. Test metrics never use this ratio.

## Negative control

The homogeneous scenario assigns the same data-generating process to every context. A valid contextual algorithm should have no stable advantage there. If it wins materially in this control, the likely causes are unfair budget allocation, leakage, overfitting, or an invalid comparison.

## Interpretation boundary

Synthetic Sharpe ratios can be extremely high because the generator omits capacity, slippage uncertainty, borrow constraints, delisting, stale prices, and many forms of market impact. The pre-experiment therefore supports only a mechanism claim: contextual factor-model selection can recover heterogeneous action advantage under a controlled information set.

The real benchmark now includes walk-forward refitting, costs, strong online
baselines, and external portfolio families. The current frozen holdout is a
falsification result: the graph candidate does not generalize beyond the strong
baseline and neither method beats market beta. A renewed claim requires a stronger
training-only expert-construction layer, explicit multiplicity control, and a new
untouched holdout.
