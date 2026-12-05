# Tacit-Agent

**Contextual research-policy learning for factor-model co-evolution.**

Tacit-Agent is a research prototype for learning which factor representation, model family, and experimental operation should be tried under a given market and research context. The central hypothesis is that heterogeneous factor groups do not share one universal factor-to-return mechanism, so a single global search or modeling policy can leave systematic performance on the table.

The project studies whether an agent can:

1. organize factor definitions, representations, models, experiments, and outcomes in an executable research graph;
2. learn a context-dependent policy for selecting factor-model research actions;
3. extract reusable tacit rules from repeated experimental contrasts; and
4. use those rules to improve future discovery efficiency and out-of-sample performance.

## Research thesis

The intended contribution is a capability improvement rather than an audit or risk-management framework:

> Given the same research budget, can a contextual, graph-organized, tacit-knowledge-guided agent discover stronger and more robust factor-model combinations than global search policies and existing autonomous research agents?

The claim is deliberately comparative: the project aims for **better measurable capability where prior systems already operate**, not an unsupported first-of-kind claim.

## Repository status

The repository now contains an executable plugin-driven prototype, deterministic
unit tests, synthetic mechanism experiments, and a real-data French 25 benchmark.
It also includes a leakage-safe expert-discovery layer that composes typed factor
operators and model templates, then retains candidates using later purged OOS
folds, paired block-bootstrap tests, and Benjamini-Hochberg FDR control. The
current branch-expansion design preserves a strong parent representation and
ranks atomic augmentations against the parent's proposal-window residuals.
The real-data evidence now includes a positive four-family consumed-development
result for a typed graph policy router. It exceeds both a strong online expert
baseline and market beta in point performance, but it does not pass the
predeclared dual Holm-corrected statistical gate and is not independent evidence.
See [PROJECT_STATUS.md](PROJECT_STATUS.md),
[experiments/fair-baselines/README.md](experiments/fair-baselines/README.md), and
[experiments/french25/README.md](experiments/french25/README.md).

## Repository map

```text
.
|-- configs/                 # Reproducible experiment configurations
|-- docs/
|   |-- prompts/             # Four reusable research and review prompts
|   |-- deliverables/        # Reserved for the later teacher brief and RP
|   |-- research_vision.md
|   |-- method_concept.md
|   |-- engineering_design.md
|   |-- fair_evaluation_protocol.md
|   |-- evaluation_plan.md
|   |-- related_work.md
|   `-- roadmap.md
|-- experiments/             # Versioned lightweight evidence only
|-- references/              # Verified literature notes and bibliography inputs
|-- src/tacit_agent/         # Typed core research objects
|-- tests/                   # Unit tests
`-- pyproject.toml
```

## Quick start

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
ruff check .
```

Run the reproducible pre-experiment:

```bash
tacit-agent preexperiment --config configs/preexperiment.json
```

Run the fixed-catalog, flat-search, and evidence-guided expert-discovery benchmark:

```bash
python scripts/evaluate_expert_discovery.py
```

Run the standalone-mutation versus residual-parent-augmentation benchmark:

```bash
python scripts/evaluate_residual_augmentation.py
```

Run the predeclared strong-baseline, market-beta, and discovery comparison on the
consumed real-data development family:

```bash
python scripts/evaluate_fair_baselines.py
```

Run the consumed-family typed-router development suite:

```bash
python scripts/evaluate_consumed_family_suite.py \
  --config configs/french_typed_router_family_suite.json
```

Run the real-data development benchmark:

```bash
tacit-agent preexperiment --config configs/french25_benchmark.json
```

Run the optional schema-constrained DeepSeek connectivity test after placing a local key in `.env`:

```bash
tacit-agent llm-smoke \
  --config configs/llm.deepseek.json \
  --output experiments/llm-smoke.json
```

The local `.env` and `.env.local` files are ignored by Git. Only `.env.example`
is intended for version control. Set `TACIT_AGENT_DATA_ROOT` and
`TACIT_AGENT_RUN_ROOT` there so downloaded datasets and regenerable runs remain
outside the source checkout. Configuration files use explicit `${env:NAME}`
markers and therefore do not hardcode a machine-specific drive.

The workflow supports temporal label purging, walk-forward model refitting,
delayed online feedback, sparse model ensembles, training-only cross-validated
graph priors, typed expert construction, multiple-testing-controlled retention,
transaction costs, configurable execution frequency, provenance graphs, and
external holdout scripts. The implemented workflow and current
evidence are described in [docs/engineering_design.md](docs/engineering_design.md),
[docs/fair_evaluation_protocol.md](docs/fair_evaluation_protocol.md),
[experiments/preexperiment/report.md](experiments/preexperiment/report.md), and
[experiments/french25/README.md](experiments/french25/README.md).

## Planned deliverables

Two teacher-facing documents will be developed after the algorithmic design is stabilized:

- a complete scenario and significance-challenge-solution brief;
- a full research proposal with implementable algorithm and engineering details.

Their intended locations and readiness criteria are documented in [docs/deliverables/README.md](docs/deliverables/README.md).

## Responsible use

Tacit-Agent is an academic research project. Backtests are not evidence of live profitability, and no material in this repository constitutes investment advice.

## License

Copyright is retained by the project author. See [LICENSE](LICENSE).
