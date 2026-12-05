# Experiments

This directory stores versioned experiment manifests and lightweight summaries. Large outputs should remain outside Git and be referenced through stable artifact identifiers.

Each completed experiment should record:

- configuration and random seeds;
- dataset provenance and temporal split;
- code revision and environment information;
- research-action and compute budgets;
- raw metrics, aggregate metrics, and uncertainty;
- failures, invalid runs, and exclusion decisions;
- artifact locations.

The executable synthetic experiment is defined by `configs/preexperiment.json`.
The real-data development benchmark is defined by
`configs/french25_benchmark.json`. Generated French 25 artifacts are intentionally
ignored by Git; the evidence boundary and frozen holdout summary are documented in
`experiments/french25/README.md`.
