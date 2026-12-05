# Implementation Roadmap

## Stage 0: Prove or reject the selection premise

Build a synthetic environment with observable contexts and controlled factor-model heterogeneity. Implement random, global-bandit, contextual-bandit, and oracle policies. Measure cumulative utility, discovery curves, and oracle-advantage capture.

**Exit criterion:** the contextual policy captures a stable, statistically distinguishable portion of the full-validation contextual opportunity under repeated seeds. If it does not, revise the context representation or reject the current premise.

**Status:** completed as a synthetic mechanism test. The final implementation uses full-validation references rather than test-oracle claims and includes a homogeneous negative control. See `experiments/preexperiment/report.md`.

## Stage 1: Fixed financial research environment

Implement a small, fixed action space with several factor groups, representation operators, and model adapters. Add immutable experiment records, temporal evaluation, cost accounting, and a graph view derived from those records.

**Exit criterion:** all policies run through the same harness under matched data, information, and budget, with reproducible artifacts.

**Status:** implemented for the current synthetic and French 25 environments.

## Stage 2: Tacit-rule learning

Add controlled pairwise contrasts, candidate-rule extraction, evidence-based confidence, scoped retrieval, and explicit invalidation. Compare structured rules with raw history and textual memory.

**Exit criterion:** rules improve held-out decisions or discovery efficiency beyond simple retrieval without increasing invalid selections materially.

## Stage 3: Graph branch expansion

Allow the planner to propose new branches using a typed operator library. Introduce branch-value estimation and budget allocation across hypotheses.

**Exit criterion:** graph expansion improves the discovery curve on held-out tasks and remains reproducible from logged operators and evidence.

**Status:** first executable slice completed. A finite typed grammar proposes
representation-model experts on a proposal window, and later purged OOS evidence
with BH-FDR determines retention. Under an identical three-candidate budget,
proposal-window evidence guidance outperforms target-blind flat allocation on the
synthetic benchmark. A frozen real holdout then rejected every standalone
mutation, motivating parent-preserving residual augmentation. The revised method
retains the intended nonlinear branches in every seed of a mixed-signal synthetic
benchmark. The remaining steps are cross-task graph/tacit transfer and a new
untouched real holdout.

## Stage 4: Bounded harness evolution

Permit validated additions to representations, model adapters, metrics, and context fields. Require interface tests, leakage tests, migration rules, and benchmark regression before admission.

**Exit criterion:** accepted changes improve held-out performance after accounting for development and inference cost.

## Stage 5: Proposal and paper artifacts

Once Stages 0 and 1 settle the algorithmic object and engineering contracts, produce:

- the teacher-facing scenario and significance-challenge-solution brief;
- the full research proposal;
- the verified literature matrix;
- the experimental protocol and compute plan.

This ordering prevents the proposal from promising an architecture whose key interfaces and comparison objects are still undefined.
