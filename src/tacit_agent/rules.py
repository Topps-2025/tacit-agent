"""Evidence-based extraction of scoped action preferences."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from tacit_agent.schemas import TacitRule


@dataclass(slots=True)
class ContrastRuleExtractor:
    minimum_support: int = 3
    minimum_advantage: float = 0.01

    def extract(self, history: tuple[dict[str, object], ...]) -> list[TacitRule]:
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        experiment_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
        for item in history:
            context_id = str(item["context_id"])
            action_id = str(item["action_id"])
            grouped[context_id][action_id].append(float(item["reward"]))
            experiment_ids[(context_id, action_id)].append(str(item["step_id"]))

        rules: list[TacitRule] = []
        for context_id, action_rewards in sorted(grouped.items()):
            eligible = {
                action_id: rewards
                for action_id, rewards in action_rewards.items()
                if len(rewards) >= self.minimum_support
            }
            if len(eligible) < 2:
                continue
            ranked = sorted(
                eligible,
                key=lambda action_id: float(np.mean(eligible[action_id])),
                reverse=True,
            )
            preferred, avoided = ranked[:2]
            advantage = float(np.mean(eligible[preferred]) - np.mean(eligible[avoided]))
            if advantage < self.minimum_advantage:
                continue
            support = tuple(experiment_ids[(context_id, preferred)])
            confidence = min(0.99, len(support) / (len(support) + self.minimum_support))
            rules.append(
                TacitRule(
                    rule_id=f"rule::{context_id}::{preferred}",
                    context_predicate={"context_id": context_id},
                    preferred_action=preferred,
                    avoided_action=avoided,
                    expected_advantage=advantage,
                    confidence=confidence,
                    support_experiments=support,
                    invalidation_condition=(
                        "Retire when the preferred action has non-positive held-out advantage."
                    ),
                )
            )
        return rules
