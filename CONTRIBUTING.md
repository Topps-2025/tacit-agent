# Contributing

Tacit-Agent is an early-stage academic research project. Contributions should strengthen falsifiability, reproducibility, or implementation quality.

## Before proposing a change

Open an issue or discussion describing:

- the capability claim or failure mode affected;
- the expected measurable impact;
- the required data and compute;
- possible leakage, multiple-testing, or reproducibility risks.

## Development checks

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Experiment contributions

Every experiment contribution should include a configuration, dataset provenance, temporal split, seeds, matched baseline budget, metric definitions, and a short failure analysis. Results without sufficient provenance should remain labeled as exploratory.

## Documentation

Repository content must be written in English and encoded as UTF-8. Literature claims should cite a stable source and identify whether the source is a conference paper, workshop paper, preprint, or repository.
