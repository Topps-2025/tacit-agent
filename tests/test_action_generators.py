from __future__ import annotations

import pandas as pd

from tacit_agent.action_generators import DirectionalCharacteristicGridGenerator
from tacit_agent.contracts import ActionDefinition, PanelData


def _panel() -> PanelData:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-01-31"]),
            "asset": ["a", "b"],
            "context": ["regime", "regime"],
            "size_rank": [0.2, 0.8],
            "quality_rank": [0.2, 0.8],
            "target": [0.01, 0.02],
        }
    )
    return PanelData(
        frame=frame,
        feature_columns=("size_rank", "quality_rank"),
        metadata={"secondary_rank_feature": "quality_rank"},
    )


def test_directional_grid_generator_uses_panel_contract_without_dataset_ids() -> None:
    base = (
        ActionDefinition(
            action_id="base",
            operator={"entrypoint": "operator", "params": {}},
            model={"entrypoint": "model", "params": {}},
        ),
    )
    generated = DirectionalCharacteristicGridGenerator().generate(_panel(), base)

    assert len(generated) == 7
    assert {action.action_id for action in generated} == {
        "generated-secondary-low",
        "generated-size-small",
        "generated-size-large",
        "generated-small-secondary-high",
        "generated-small-secondary-low",
        "generated-large-secondary-high",
        "generated-large-secondary-low",
    }
    low = next(
        action for action in generated if action.action_id == "generated-secondary-low"
    )
    assert low.model["params"]["coefficients"] == {"quality_rank": -1.0}
    assert low.metadata["generated_by"] == "DirectionalCharacteristicGridGenerator"
