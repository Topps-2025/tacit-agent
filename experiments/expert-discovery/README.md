# Expert-Discovery Pre-Experiment

This directory is the output target for the training-only expert-discovery
benchmark. Generated reports, summaries, and graph files are ignored by Git.

Run:

```bash
python scripts/evaluate_expert_discovery.py
```

The benchmark holds the synthetic data-generating process, temporal split,
models, policy budget, and transaction costs fixed. The only scenario-level
difference is whether the action catalog may be expanded from a finite operator
grammar using proposal-window diagnostics and later purged OOS retention.
