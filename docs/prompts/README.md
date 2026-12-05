# Prompt Library

These four prompts preserve the four research workflows identified in the neighboring TacitFin project:

1. topic selection and opening-gate evaluation;
2. teacher-facing scenario and significance-challenge-solution communication;
3. a complete paper-style research proposal;
4. algorithm engineering plus adversarial author-reviewer refinement.

They were reconstructed from the TacitFin proposal workflows and outputs dated November 29 to December 1, 2026. They are stored here as repository prompts instead of global Codex skills because the research object and algorithm are still changing. Once the workflows stabilize across several uses, they can be promoted into a reusable skill package.

## Recommended order

```text
01 Topic gate
   -> 02 Teacher scenario brief
   -> 04 Algorithm engineering review
   -> 03 Full research proposal
   -> 04 Final adversarial review
```

Prompt 04 is intentionally used twice: first to make the algorithm implementable and later to attack the completed proposal.

## Evidence rule

These prompts must distinguish verified sources, repository observations, hypotheses, and proposed experiments. If live literature search is unavailable, mark literature claims as requiring verification rather than inventing citations.
