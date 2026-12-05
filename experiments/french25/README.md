# French 25 Benchmark Evidence

This directory is the output target for the real-data benchmark. Generated JSON,
graph, and sweep artifacts are ignored by Git because they are reproducible and
currently occupy about 20 MB. The experiment configuration and runner scripts are
versioned in `configs/` and `scripts/`.

## Protocol

- Official Kenneth French monthly 25-portfolio data and Fama--French factors.
- January 1970 through August 2026 after feature construction.
- Chronological 60/20/20 train/validation/test split: 408/136/136 months.
- Forward-label purge and 12-month walk-forward model refitting.
- Top-decile long-only evaluation, 20 bps trading cost, quarterly execution.
- One-period delayed, full-information online feedback: all configured actions
  may be replayed only after the realized outcome becomes observable.
- Strong baseline: discounted contextual Hedge over the same action catalog.
- Candidate: the same Hedge learner with decaying graph priors and group-level
  transfer across representation and model-family nodes.

## Recorded outcomes

The table reports cumulative long-only return over the 136-month test period.

| Dataset role | Portfolio family | Strong baseline | Graph candidate | Market | Interpretation |
|---|---|---:|---:|---:|---|
| Development | Size x Book-to-Market | 3.394 | 3.553 | 3.268 | Candidate and baseline exceed market; candidate adds 0.159 after tuning on this family. |
| Failed external test, later used for diagnosis | Size x Operating Profitability | 2.156 | 2.195 | 3.268 | Candidate remains better than baseline, but both fail the market threshold. |
| Frozen external holdout | Size x Prior 12-2 Momentum | 1.690 | 1.690 | 3.268 | No candidate-baseline separation and both fail the market threshold. |

The development result is not an independent claim because policy and execution
parameters were selected on that family. The operating-profitability result was
used to diagnose turnover and action-catalog reachability, so it is also no longer
an untouched holdout. The size-momentum result is the decisive frozen test.

## Current evidence boundary

The implementation supports the proposed graph-organized, delayed-feedback
research loop. On the development family, graph priors and group transfer improve
over a strong online expert baseline. However, the effect does not generalize to
the frozen size-momentum family, and the current action catalog does not robustly
beat market beta across portfolio families.

The next algorithmic milestone is therefore not another policy hyperparameter
sweep. It is a domain-neutral expert-construction layer that can propose, validate,
and retain stronger factor/model/holding-period specialists under a training-only
multiple-testing protocol. A new untouched dataset is required before any renewed
generalization claim.

## Frozen Size x Investment discovery holdout

The expert-discovery protocol was frozen and pushed at commit `8c8fbd6` before
the Size x Investment family was evaluated. The run used the same 408/136/136
monthly split, 20 bps quarterly execution protocol, and pre-registered
12-candidate discovery budget.

No generated expert survived the training-only BH-FDR retention rule. On the
test period, graph-tacit adaptive Hedge improved long-only cumulative return over
discounted contextual Hedge by 0.0833 (3.0487 versus 2.9654), but remained below
the market benchmark at 3.2676. Candidate-minus-market was -0.2189. The result is
therefore a selector-level improvement but a failed end-to-end capability claim.

The complete frozen output is tracked in
`final-holdout-size-investment-discovery.json`. This family is now consumed and
must not be reused for tuning or another headline holdout.

The failure identifies a structural limitation: the first discovery grammar
asked standalone unary transforms to beat strong multi-feature incumbents. The
next algorithmic iteration must construct residual augmentations of parent
experts, preserve parent features, and test the incremental branch contribution
on later folds. That revised method must be evaluated on a different untouched
family.

## Reproduction

```bash
tacit-agent preexperiment --config configs/french25_benchmark.json

python scripts/evaluate_independent_holdout.py \
  --config configs/french25_benchmark.json \
  --output experiments/french25/final-holdout-size-momentum.json \
  --portfolio-url https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_ME_Prior_12_2_CSV.zip \
  --secondary-rank-feature prior_momentum_rank
```

Downloaded source files are cached under `data/`, which is ignored by Git.
