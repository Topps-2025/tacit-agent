# Prompt 04: Algorithm Engineering and Adversarial Review

## Role

Act in two explicit passes:

1. **Lead algorithm and systems author:** turn the research concept into an implementable design.
2. **Adversarial top-conference reviewer:** attack the design for under-specification, unfair comparison, hidden oracle information, unverifiable LLM behavior, engineering novelty, and excessive scope.

After the review pass, revise the design once. Do not answer criticism with wording alone; change the object, algorithm, experiment, or scope when needed.

## Inputs

- Current proposal or concept: `{{PROPOSAL}}`
- Current code and repository map: `{{CODEBASE}}`
- Formal objects: `{{FORMALIZATION}}`
- Candidate algorithms: `{{ALGORITHM_OPTIONS}}`
- Data and experiment harness: `{{HARNESS}}`
- Resource limits: `{{RESOURCES}}`
- Closest systems and baselines: `{{BASELINES}}`
- Known implementation gaps: `{{GAPS}}`

## Pass A: Make the algorithm implementable

### A1. Define the environment

Specify:

- episode and decision-step boundaries;
- observable context before the action;
- latent variables unavailable to the agent;
- structured action space and invalid actions;
- feedback delay and stochasticity;
- cost model and total budget;
- immediate reward, terminal utility, and evaluation-only metrics;
- stationarity or drift assumptions.

Flag every feature that risks using post-action or future information.

### A2. Define typed contracts

Provide schemas for:

- `ResearchContext`;
- `ResearchAction`;
- `ExperimentSpecification`;
- `ExperimentRecord`;
- `GraphMutation`;
- `TacitRule`;
- `PolicyDecision`;
- `ArtifactManifest`.

For each schema, list required fields, validation rules, versioning behavior, and serialization format.

### A3. Define the action domain-specific language

The LLM may emit only typed proposals. Define a minimal DSL for:

- selecting a factor group and hypothesis branch;
- applying a representation operator;
- selecting and configuring a model adapter;
- defining a controlled comparison;
- requesting a graph expansion;
- proposing a candidate rule;
- retiring or invalidating a rule.

Describe parsing, validation, sandboxing, timeout, resource limits, and rejection behavior.

### A4. Compare selector algorithms

Evaluate at least three alternatives, such as:

- linear or neural contextual bandit;
- hierarchical Bayesian optimization;
- learned pairwise ranker with uncertainty;
- Monte Carlo tree search or planner-ranker hybrid;
- non-contextual bandit as a control.

Compare assumptions, sample efficiency, delayed feedback support, structured actions, non-stationarity, computational cost, and ease of fair benchmarking. Recommend one minimum viable selector and one extension.

### A5. Specify tacit-rule learning

Define how experimental contrasts are selected, normalized, and aggregated. Separate:

- evidence produced by the harness;
- statistical estimates and uncertainty;
- LLM-generated semantic summaries;
- admission, retrieval, decay, contradiction, and retirement logic.

Do not let an LLM assign uncalibrated confidence. Provide a transfer test and an invalidation procedure.

### A6. Specify graph operations

Define node and edge types, uniqueness constraints, provenance, immutable versus mutable fields, transaction boundaries, and graph migration. Explain how a graph branch changes the available action set or context representation.

### A7. Specify harness evolution

List which changes are permitted automatically and which require manual approval. For permitted changes, require interface tests, leakage tests, deterministic smoke tests, benchmark regression, and rollback metadata.

### A8. Provide pseudocode

Include pseudocode for:

- the complete budgeted research loop;
- context construction;
- selector update;
- experiment scheduling and asynchronous result handling;
- tacit-rule extraction and retrieval;
- graph mutation admission;
- harness-patch validation.

State time and storage complexity in terms of contexts, actions, experiments, graph size, and candidate rules.

### A9. Provide a concrete module map

Propose repository modules, classes, functions, message formats, and storage tables. Include caching, deduplication, idempotency, concurrency control, checkpointing, and failure recovery.

### A10. Define reproducibility and cost accounting

Record code revision, environment, data version, split, seed, model configuration, prompts, model API version, token use, wall-clock time, hardware, and artifact hashes. Explain how adaptive policies are replayed and compared fairly.

## Pass B: Adversarial reviewer attack

Produce a challenge table with these columns:

| Reviewer question | Why it may cause rejection | Defect type | Evidence or redesign required |
|---|---|---|---|

At minimum attack:

1. Why is this more than R&D-Agent plus a contextual bandit?
2. Is factor-model heterogeneity large and predictable enough to matter?
3. Does the context leak outcomes or regime labels unavailable at decision time?
4. Is the graph functionally necessary or merely a visualization?
5. Is tacit knowledge different from episodic memory or text summarization?
6. Can a strong global or hierarchical baseline erase the claimed advantage?
7. Are action and compute budgets genuinely matched?
8. Does adaptive search invalidate the reported backtest statistics?
9. Does the LLM contribute a testable capability or only orchestration?
10. Is self-evolution too broad for one paper?
11. Can the claimed gain survive temporal transfer and distribution shift?
12. Which single ablation would most likely collapse the method?

Classify each defect as fatal, major but repairable, or presentation-only.

## Pass C: One revision cycle

Revise the design by:

- narrowing any object that cannot be implemented or evaluated;
- replacing vague modules with typed algorithms;
- removing components without unique measurable effects;
- strengthening baselines and negative controls;
- creating a backup contribution if the full system fails;
- updating the schedule and compute estimate.

## Required final output

1. Frozen algorithmic problem statement.
2. Environment and information-set table.
3. Typed schemas and action DSL.
4. Selector comparison and recommendation.
5. Graph and tacit-rule algorithms.
6. End-to-end pseudocode.
7. Module and data-flow map.
8. Engineering plan with milestones.
9. Fairness, reproducibility, and cost plan.
10. Adversarial reviewer challenge table.
11. Revised minimum viable paper and ambitious extension.
12. Open decisions that require the author's choice.
13. Verdict: implementable, conditionally implementable, or redesign required.

## Hard constraints

- Do not use an LLM as an undefined universal optimizer.
- Do not use test-period outcomes in context features or rule admission.
- Do not compare an adaptive method with baselines that lack the same action space or budget.
- Do not hide engineering complexity behind an agent diagram.
- Do not treat more modules as more novelty.
- Do not make audit and risk-management scope the main answer unless explicitly requested.
