# Related-Work Capability Map

This document is a working comparison map, not a finalized literature review. Publication status, version date, and exact mechanism must be verified from primary sources before proposal or paper submission.

## Autonomous research and development agents

Systems such as R&D-Agent motivate closed-loop workflows in which an agent proposes ideas, implements experiments, evaluates outcomes, and iterates. Their key boundary for Tacit-Agent is not whether they can run a financial experiment; it is whether they learn a persistent, context-dependent policy over factor representations, model families, and research operators from cross-experiment contrasts.

**Delta:** Tacit-Agent treats research-action selection itself as the learned object and measures the fraction of heterogeneous action advantage captured under a fixed budget.

## Automated factor discovery and alpha mining

Factor-mining systems, including evolutionary search, formula generation, reinforcement learning, and LLM-based alpha discovery, search large expression spaces and often optimize predictive or portfolio metrics. They demonstrate that automated search is already a strong baseline.

**Delta:** the proposed system does not rely on a new factor-expression generator as its main novelty. It conditions the research policy on factor-group and representation context, jointly chooses model and experimental operations, and turns repeated comparative outcomes into transferable rules.

## Automated model selection and algorithm selection

AutoML, contextual algorithm selection, Bayesian optimization, and bandit methods provide formal tools for choosing models or configurations under uncertainty and cost.

**Delta:** Tacit-Agent extends the selected object from a model configuration to a typed research action over representations, models, graph branches, and evidence consolidation. The research question is whether this larger structured policy remains learnable and useful in noisy temporal experiments.

## Scientific discovery agents and experiment-memory systems

Recent scientific agents use LLMs to generate hypotheses, operate tools, read results, and maintain memory. Some systems summarize trajectories or refine future plans based on earlier attempts.

**Delta:** free-form memory is not assumed to be tacit knowledge. Tacit-Agent requires a rule to specify its context predicate, action preference, empirical support, expected advantage, confidence, and invalidation condition. Its value is tested through held-out transfer and policy improvement.

## Knowledge graphs and workflow graphs

Knowledge graphs can organize entities and provenance, while workflow graphs make operations executable and inspectable.

**Delta:** the graph is used as a policy state and action scaffold. New research branches are graph edits tied to executable operators and immutable experimental evidence, rather than only semantic retrieval.

## Self-improving agents and prompt or harness evolution

Agent-improvement methods optimize prompts, memories, policies, or tools using feedback. They establish that iterative self-improvement is an active capability direction.

**Delta:** Tacit-Agent studies bounded co-evolution of a financial research graph and its selector. Harness changes are treated as typed, versioned actions whose benefit must survive held-out regression tests.

## Works to verify before the proposal

The TacitFin notes identify the following names or families as potentially close and requiring primary-source verification:

- R&D-Agent;
- AutoScientist and related autonomous science agents;
- AlphaMemo;
- FactorMiner, X-Alpha, and Hubble;
- STAR and HASE;
- GEPA;
- EverMine;
- CETRA;
- contextual bandit and algorithm-selection literature.

For each item, the final review must record the official title, authors, date, venue or preprint status, code availability, exact action space, memory mechanism, evaluation budget, and the strongest overlapping capability claim.
