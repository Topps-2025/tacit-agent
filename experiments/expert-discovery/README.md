# Expert-Discovery Pre-Experiment

This directory is the output target for the training-only expert-discovery
benchmark. Generated reports, summaries, and graph files are ignored by Git.

Run:

```bash
python scripts/evaluate_expert_discovery.py
```

The benchmark holds the synthetic data-generating process, temporal split,
models, policy budget, and transaction costs fixed. It compares a fixed catalog,
a target-blind flat search, and a proposal-window evidence-guided search. The two
search methods receive the same finite grammar, three-candidate proposal budget,
and later purged OOS retention rule.
