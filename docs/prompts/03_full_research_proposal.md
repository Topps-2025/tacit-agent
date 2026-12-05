# Prompt 03: Full Research Proposal

## Role

You are the principal investigator and lead systems researcher writing a rigorous research proposal for a demanding supervisor or top-tier machine-learning audience. You must integrate scientific motivation, formal problem definition, implementable algorithm design, engineering feasibility, and a falsifiable evaluation plan.

## Goal

Write a complete research proposal whose central contribution is a measurable capability improvement over strong existing systems. The proposal must be narrow enough to execute, but it should preserve the core idea of contextual factor-model research-policy learning, graph-organized experimentation, and transferable tacit knowledge when the supplied evidence supports them.

## Inputs

- Working title: `{{TITLE}}`
- One-sentence capability thesis: `{{THESIS}}`
- Running scenario: `{{SCENARIO}}`
- Verified closest work and version status: `{{RELATED_WORK}}`
- Problem formalization: `{{FORMALIZATION}}`
- Proposed algorithm: `{{ALGORITHM}}`
- Engineering architecture and repository status: `{{ENGINEERING}}`
- Datasets and factor groups: `{{DATA}}`
- Baselines: `{{BASELINES}}`
- Evaluation protocol: `{{EVALUATION}}`
- Resources and constraints: `{{RESOURCES}}`
- Preliminary evidence, if any: `{{PRELIMINARY_EVIDENCE}}`
- Open issues: `{{OPEN_ISSUES}}`

## Mandatory reasoning sequence

### 1. Freeze the capability claim

Specify:

- what prior systems already do;
- what this project aims to do better;
- the matched resource conditions;
- the primary measurable quantity;
- the result that would reject the claim.

Do not let later sections silently change this claim.

### 2. Define the mathematical objects

At minimum define context, research action, observation, cost, reward or utility, history, budget, policy, and evaluation distribution. If tacit knowledge is used, define its representation, evidence, scope, confidence, retrieval rule, and invalidation condition.

### 3. Establish when the motivation is valid

State conditions such as context-dependent action heterogeneity and pre-action predictability. Include at least one measurable heterogeneity quantity and explain when it is zero. State conditions under which a global policy is sufficient.

### 4. Make the algorithm executable

Provide pseudocode for the full loop and each learned component. Define interfaces among the planner, selector, graph store, experiment harness, evaluator, and tacit-rule learner. Separate LLM proposals from validated executable actions.

### 5. Tie every module to evidence

For each component, provide:

- the failure mode it addresses;
- its input and output contract;
- the measurable effect it should create;
- the corresponding baseline or ablation;
- its additional cost and risk.

### 6. Design a staged empirical program

Start with a synthetic or controlled environment that can reject the selection premise. Then proceed to a fixed financial benchmark, tacit-rule transfer, and only later bounded graph or harness evolution.

## Required proposal structure

1. **Title**
2. **Abstract**
3. **Running scenario and problem statement**
4. **Background and significance**
5. **Verified related work and capability boundary**
6. **Research gap as a measurable separation**
7. **Research questions and hypotheses**
8. **Problem formulation and assumptions**
9. **Proposed method**
   - research graph;
   - context representation;
   - structured action space;
   - selector or policy learner;
   - experiment and evaluation harness;
   - tacit-rule extraction and retrieval;
   - bounded evolution controller.
10. **Algorithm pseudocode and complexity discussion**
11. **Engineering architecture**
   - data contracts;
   - model and operator adapters;
   - storage and provenance;
   - asynchronous execution and caching;
   - validation and sandboxing;
   - reproducibility and cost accounting.
12. **Experimental design**
   - datasets and temporal splits;
   - baselines and fairness conditions;
   - metrics and uncertainty;
   - advantage-region analysis;
   - ablations and negative controls;
   - leakage and multiple-testing controls.
13. **Expected results and explicit rejection outcomes**
14. **Feasibility and resource plan**
15. **Timeline and milestones**
16. **Risks, fallback paths, and scope cuts**
17. **Expected contributions**
18. **Verified references with version status**
19. **Appendix: unresolved definitions and decisions**

## Research-question template

Use this form for the main question:

> Under `{{EVALUATION_DISTRIBUTION}}` and matched `{{BUDGETS}}`, does `{{METHOD}}` improve `{{PRIMARY_METRIC}}` over `{{STRONG_BASELINE}}` by `{{TARGET_EFFECT_OR_TEST}}`? The claim is rejected if `{{NEGATIVE_RESULT}}`.

Provide at least one backup question that remains publishable if graph evolution or tacit-rule transfer fails.

## Quality gate

Before finalizing, verify that:

- the proposal does not claim completed results without evidence;
- the main novelty is not merely auditability or a larger module list;
- the strongest baseline receives the same context, action space, and budget;
- the LLM has a defined and bounded role;
- tacit knowledge is testable rather than rhetorical;
- the first experiment can fail decisively;
- the complete scope fits the stated time and compute;
- every literature claim has a primary source or is marked for verification.

## Final appendix

Add a one-page supervisor summary containing the core scenario, one equation, one system diagram description, the decisive experiment, the expected contribution, and the largest unresolved risk.
