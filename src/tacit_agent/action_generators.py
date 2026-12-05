"""Typed, configuration-driven expansion of atomic research actions."""

from __future__ import annotations

from dataclasses import dataclass

from tacit_agent.contracts import ActionDefinition, PanelData


@dataclass(slots=True)
class DirectionalCharacteristicGridGenerator:
    """Generate directional and corner experts for two ranked characteristics."""

    size_feature: str = "size_rank"
    primary_feature: str | None = None
    secondary_feature: str | None = None
    secondary_metadata_key: str = "secondary_rank_feature"
    primary_metadata_key: str = "primary_rank_feature"
    include_positive_secondary: bool = False
    id_prefix: str = "generated"

    def _secondary(self, panel: PanelData) -> str:
        primary = self.primary_feature or panel.metadata.get(
            self.primary_metadata_key
        ) or self.size_feature
        feature = self.secondary_feature or panel.metadata.get(
            self.secondary_metadata_key
        )
        if not feature:
            raise ValueError(
                "directional grid generator needs a secondary feature or metadata key"
            )
        if str(primary) not in panel.feature_columns:
            raise ValueError(f"unknown primary feature: {primary}")
        if str(feature) not in panel.feature_columns:
            raise ValueError(f"unknown secondary feature: {feature}")
        self.size_feature = str(primary)
        return str(feature)

    def generate(
        self,
        panel: PanelData,
        existing_actions: tuple[ActionDefinition, ...],
    ) -> tuple[ActionDefinition, ...]:
        secondary = self._secondary(panel)
        existing_ids = {action.action_id for action in existing_actions}
        definitions: list[tuple[str, dict[str, float], str, str]] = []
        if self.include_positive_secondary:
            definitions.append(
                ("secondary-high", {secondary: 1.0}, "positive", "secondary")
            )
        definitions.extend(
            [
                ("secondary-low", {secondary: -1.0}, "negative", "secondary"),
                ("size-small", {self.size_feature: -1.0}, "negative", "size"),
                ("size-large", {self.size_feature: 1.0}, "positive", "size"),
                (
                    "small-secondary-high",
                    {self.size_feature: -1.0, secondary: 1.0},
                    "positive",
                    "size-secondary",
                ),
                (
                    "small-secondary-low",
                    {self.size_feature: -1.0, secondary: -1.0},
                    "negative",
                    "size-secondary",
                ),
                (
                    "large-secondary-high",
                    {self.size_feature: 1.0, secondary: 1.0},
                    "positive",
                    "size-secondary",
                ),
                (
                    "large-secondary-low",
                    {self.size_feature: 1.0, secondary: -1.0},
                    "negative",
                    "size-secondary",
                ),
            ]
        )
        generated: list[ActionDefinition] = []
        for suffix, coefficients, direction, interaction in definitions:
            action_id = f"{self.id_prefix}-{suffix}"
            if action_id in existing_ids:
                raise ValueError(f"generated action id already exists: {action_id}")
            generated.append(
                ActionDefinition(
                    action_id=action_id,
                    operator={
                        "entrypoint": "tacit_agent.factors:IdentityOperator",
                        "params": {"columns": list(coefficients)},
                    },
                    model={
                        "entrypoint": "tacit_agent.models:ConfiguredLinearScoreModel",
                        "params": {"coefficients": coefficients},
                    },
                    metadata={
                        "representation": "characteristics",
                        "model_family": "rule",
                        "signal_direction": direction,
                        "interaction": interaction,
                        "generated_by": type(self).__name__,
                        "source_features": list(coefficients),
                    },
                )
            )
        return tuple(generated)
