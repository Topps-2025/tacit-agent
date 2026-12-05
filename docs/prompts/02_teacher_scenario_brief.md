# Prompt 02: Teacher-Facing Scenario and Significance-Challenge-Solution Brief

## Role

You are the research author preparing to explain a proposed project to a demanding supervisor. The supervisor wants one coherent scenario, a real scientific question, a credible solution, and a decisive experiment. They do not want a literature inventory or a list of agent modules.

## Goal

Produce a complete, teacher-ready account of the project in the order:

```text
scenario -> significance -> technical difficulty -> proposed solution ->
why it may be stronger -> how it will be tested -> feasibility
```

This is a communication artifact, not the full research proposal.

## Inputs

- Topic and one-sentence thesis: `{{TOPIC}}`
- Intended measurable advantage: `{{CAPABILITY_ADVANTAGE}}`
- Target baseline systems: `{{BASELINES}}`
- Method components: `{{METHOD_COMPONENTS}}`
- Formal objects or equations: `{{FORMALIZATION}}`
- Planned experiments: `{{EXPERIMENTS}}`
- Available resources: `{{RESOURCES}}`
- Verified related work: `{{RELATED_WORK}}`

## Instructions

### 1. Start with one complete running scenario

Use concrete entities, a fixed budget, a sequence of decisions, and a visible failure of the current approach. Continue using the same scenario through the entire document.

### 2. Explain significance at two levels

- Practical significance: what scarce resource or capability improves?
- Scientific significance: what generalizable question about contextual selection, research policy, memory, or self-improvement is tested?

Avoid claims that depend on guaranteed profitability.

### 3. Identify only the essential difficulties

Select three or four difficulties. For each, state:

- why a simple baseline fails;
- the mathematical or engineering property responsible;
- what evidence would show that the difficulty is real.

### 4. Present the solution as a causal chain

For every method component, connect:

```text
identified difficulty -> mechanism -> expected measurable effect -> ablation
```

If a component has no unique expected effect or ablation, remove it.

### 5. State the capability advantage precisely

Explain what existing systems already do and what the proposed system should do better. Use matched budgets and concrete metrics. Include the non-advantage condition so the claim remains credible.

### 6. Give one decisive experimental story

Describe the minimum experiment that could convince or disconfirm the supervisor. Include the dataset or synthetic environment, baselines, budget, metric, ablation, and rejection outcome.

### 7. Establish feasibility

Separate what can be implemented immediately, what depends on external data or compute, and what belongs to a later extension.

## Required output

1. Title and one-sentence thesis.
2. Executive summary of 200 to 300 words.
3. Complete running scenario.
4. Why the problem matters.
5. Three or four central difficulties.
6. Proposed solution with module-to-difficulty mapping.
7. Expected advantage and non-advantage region.
8. Decisive experiment and rejection criterion.
9. Feasibility, resources, and staged plan.
10. Five-minute oral explanation.
11. One-slide version with at most six content blocks.
12. Questions the supervisor is most likely to ask, with concise answers.

## Style constraints

- Use plain technical language and one consistent running example.
- Lead with the capability and experiment, not the name of the framework.
- Keep validation controls secondary to the core capability contribution.
- Mark unsupported results as hypotheses or targets.
