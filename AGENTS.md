# Repository Instructions

## Language and encoding

- Keep all repository-facing prose, code comments, configuration keys, and documentation in English.
- Store text as UTF-8 without corrupted characters.
- Do not silently replace undecodable content. Identify the source encoding before conversion.

## Research discipline

- Separate hypotheses, design choices, observations, and established results.
- Never present planned experiments as completed evidence.
- Record dataset versions, temporal splits, budgets, seeds, costs, and failure cases.
- Treat backtest validity controls as necessary evaluation infrastructure, not as the main novelty.

## Core contribution

The primary research question is capability-oriented: whether contextual research-policy learning over a graph of factor representations, model families, and experimental operations can outperform global or context-free research policies under matched budgets.

## Engineering

- Keep core objects typed and serializable.
- Validate LLM-generated actions before execution.
- Make experiment artifacts append-only and reproducible.
- Add tests for every schema or execution contract that changes.
